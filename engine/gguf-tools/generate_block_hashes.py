#!/usr/bin/env python3
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SCRIPT_DIR = Path(__file__).resolve().parent
DS4_DIR = SCRIPT_DIR.parent
DEFAULT_SCRIPT = DS4_DIR / "download_model.sh"
DEFAULT_MANIFEST = DS4_DIR / "block_hashes.json"
DEFAULT_BLOCK_BYTES = 1073741824
DEFAULT_HF_BASE_URL = "https://huggingface.co"
DEFAULT_HTTP_TIMEOUT = 120
DEFAULT_MAX_RETRIES = 8
STREAM_CHUNK = 4 * 1024 * 1024
MAX_GGUF_HEADER_BYTES = 256 * 1024 * 1024
JOIN_MAX_DIMS = 8
GGUF_MAX_ARRAY_NESTING = 64
GGUF_MAX_STRING = 64 * 1024 * 1024
SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")

GGUF_SCALAR_LAYOUT = {
    0: (1, "<B", True),
    1: (1, "<b", True),
    2: (2, "<H", True),
    3: (2, "<h", True),
    4: (4, "<I", True),
    5: (4, "<i", True),
    6: (4, "<f", False),
    7: (1, "<B", False),
    10: (8, "<Q", True),
    11: (8, "<q", True),
    12: (8, "<d", False),
}

GGUF_TYPE_LAYOUT = {
    0: (1, 4),
    1: (1, 2),
    30: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    29: (256, 56),
    39: (32, 17),
    43: (1, 1),
}

PINNED_REVISIONS = {
    "jucee/DeepSeek-V4.1-Flash-GGUF": "0ea8a3cfbc8acfed36324f6271e328b95d574081",
    "jucee/GLM-5.3-Flash-GGUF": "56ba77a847eac1941dce28d7ddf6570ceb8a8968",
    "jucee/Qwen3.8-Flash-Next-GGUF": "6dffb980a4bd9e82fd3c6baa22b8af81cc41d301",
    "jucee/Hy4-flash-GGUF": "82e845b2f35e68c6e2b975c97584e7354a03ff22",
    "jucee/Muse-Spark-Open-GGUF": "a5b2e83201570b3cb05ca4696be497a41aec5210",
    "jucee/Amazon-Ergo-GGUF": "7e56ec4778a030c1200a89569342003e29bbab3c",
    "jucee/Mistral-5-Nano-95B-GGUF": "d0b15dbefdca7178b6d37d8f7674872a9aff0962",
}

SHARDED_SPECS = {
    "ds41f-mxfp4": ("DeepSeek-V4.1-Flash-1214-MXFP4-experts", 9),
    "hy4-flash-q4km": ("Hy4-flash-Q4_K_M", 2),
    "hy4-flash-q8": ("Hy4-flash-Q8_0", 2),
    "muse-spark-iq2xxs": ("UD-IQ2_XXS/Muse-Spark-Open-816B-A42B-UD-IQ2_XXS", 6),
    "muse-spark-mxfp4": ("MXFP4/Muse-Spark-Open-816B-A42B-MXFP4", 10),
    "ergo-q2": ("Ergo-IQ2_XXS-Q2_K-DenseQ8", 8),
    "ergo-iq2-mxfp4": ("Ergo-IQ2_XXS-MXFP4-DenseQ8", 10),
    "ergo-mxfp4": ("Ergo-MXFP4", 15),
    "mistral5-mxfp4": ("Mistral-5-Nano-95B-MXFP4", 2),
}


class IncompleteGGUFHeader(Exception):
    pass


class UnsafeRedirectError(urllib.error.URLError):
    pass


class _ProgressCallbackError(Exception):
    def __init__(self, original):
        super().__init__(str(original))
        self.original = original


def align_up(x, alignment):
    if alignment <= 0:
        raise ValueError(f"invalid alignment: {alignment}")
    return ((x + alignment - 1) // alignment) * alignment


def calc_tensor_bytes(ttype, dims, name):
    if ttype not in GGUF_TYPE_LAYOUT:
        raise ValueError(f"{name}: tensor type {ttype} has no known size")
    elems, bsize = GGUF_TYPE_LAYOUT[ttype]
    n = 1
    for d in dims:
        n *= d
    if n % elems != 0:
        raise ValueError(f"{name}: {n} values do not fill whole blocks of type {ttype}")
    return (n // elems) * bsize


class GGUFBufferReader:
    def __init__(self, data):
        self.view = memoryview(data)
        self.length = len(self.view)
        self.pos = 0

    def take(self, n):
        if n < 0 or self.pos + n > self.length:
            raise IncompleteGGUFHeader()
        start = self.pos
        self.pos += n
        return self.view[start:self.pos]

    def u32(self):
        return struct.unpack_from("<I", self.take(4), 0)[0]

    def u64(self):
        return struct.unpack_from("<Q", self.take(8), 0)[0]

    def read_str_bytes(self):
        slen = self.u64()
        if slen > GGUF_MAX_STRING:
            raise ValueError(f"string too long in GGUF header: {slen}")
        raw = bytes(self.take(slen))
        if b"\x00" in raw:
            raise ValueError("GGUF key or tensor name holds a NUL byte")
        return raw

    def skip_value(self, vtype, depth=0):
        if depth > GGUF_MAX_ARRAY_NESTING:
            raise ValueError("GGUF arrays nested too deeply")
        if vtype == 8:
            slen = self.u64()
            if slen > GGUF_MAX_STRING:
                raise ValueError(f"string value too long in GGUF header: {slen}")
            self.take(slen)
            return
        if vtype == 9:
            etype = self.u32()
            count = self.u64()
            if etype in GGUF_SCALAR_LAYOUT:
                size = GGUF_SCALAR_LAYOUT[etype][0]
                self.take(count * size)
                return
            if count > self.length - self.pos:
                raise IncompleteGGUFHeader()
            for _ in range(count):
                self.skip_value(etype, depth + 1)
            return
        if vtype not in GGUF_SCALAR_LAYOUT:
            raise ValueError(f"unknown GGUF value type: {vtype}")
        self.take(GGUF_SCALAR_LAYOUT[vtype][0])

    def read_int_or_skip(self, vtype):
        if vtype in GGUF_SCALAR_LAYOUT:
            size, fmt, is_int = GGUF_SCALAR_LAYOUT[vtype]
            raw = self.take(size)
            if is_int:
                return struct.unpack_from(fmt, raw, 0)[0], True
            return 0, False
        self.skip_value(vtype, 0)
        return 0, False


def parse_gguf_shard_header(data, file_size, capture_kept_kv=False, check_bounds=True):
    r = GGUFBufferReader(data)
    if bytes(r.take(4)) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    alignment = 32
    split_no = None
    split_count = None
    split_tensors = None
    kept_kv_count = 0
    kept_kv_bytes = 0
    for _ in range(n_kv):
        kv_start = r.pos
        key = r.read_str_bytes().decode("utf-8")
        vtype = r.u32()
        ival, is_int = r.read_int_or_skip(vtype)
        kv_end = r.pos
        if kv_end > file_size:
            raise ValueError("GGUF header ends past file size")
        if is_int:
            if key == "general.alignment" and ival > 0:
                alignment = int(ival)
            elif key == "split.no":
                split_no = int(ival)
            elif key == "split.count":
                split_count = int(ival)
            elif key == "split.tensors.count":
                split_tensors = int(ival)
        if capture_kept_kv and key not in SPLIT_KEYS:
            kept_kv_count += 1
            kept_kv_bytes += kv_end - kv_start
    tensors = []
    for _ in range(n_tensors):
        name_bytes = r.read_str_bytes()
        name = name_bytes.decode("utf-8")
        ndims = r.u32()
        if ndims > JOIN_MAX_DIMS:
            raise ValueError(f"tensor rank exceeds maximum: {ndims}")
        dims = [r.u64() for _ in range(ndims)]
        ttype = r.u32()
        offset = r.u64()
        tbytes = calc_tensor_bytes(ttype, dims, name)
        tensors.append({
            "name": name,
            "name_len": len(name_bytes),
            "ndims": ndims,
            "dims": dims,
            "type": ttype,
            "offset": offset,
            "bytes": tbytes,
        })
    info_end = r.pos
    ds = align_up(info_end, alignment)
    if file_size < ds:
        if n_tensors > 0 or file_size < info_end:
            raise ValueError("shard is shorter than its own header")
        ds = file_size
    block_bytes = file_size - ds
    if check_bounds:
        for t in tensors:
            if t["offset"] + t["bytes"] > block_bytes:
                raise ValueError(f"tensor {t['name']} runs past end of shard")
    return {
        "version": version,
        "alignment": alignment,
        "n_tensors": n_tensors,
        "split_no": split_no,
        "split_count": split_count,
        "split_tensors": split_tensors,
        "kept_kv_count": kept_kv_count,
        "kept_kv_bytes": kept_kv_bytes,
        "tensors": tensors,
        "info_end": info_end,
        "data_start": ds,
        "size": file_size,
        "block_bytes": block_bytes,
    }


def parse_gguf_shard_header_from_file(path, capture_kept_kv=False, check_bounds=True):
    p = Path(path)
    file_size = p.stat().st_size
    buf = bytearray()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(STREAM_CHUNK)
            if chunk:
                buf.extend(chunk)
            if len(buf) > MAX_GGUF_HEADER_BYTES:
                raise ValueError(f"{p}: GGUF header exceeds {MAX_GGUF_HEADER_BYTES} bytes")
            try:
                return parse_gguf_shard_header(
                    buf, file_size,
                    capture_kept_kv=capture_kept_kv,
                    check_bounds=check_bounds,
                )
            except IncompleteGGUFHeader:
                if not chunk:
                    raise ValueError(f"{p}: GGUF header ends early")


def compute_virtual_joined_layout(shard_headers):
    if not shard_headers:
        raise ValueError("no shard headers provided")
    count = len(shard_headers)
    first = shard_headers[0]
    alignment = int(first["alignment"])
    version = int(first["version"])
    total_tensors = 0
    for idx, sh in enumerate(shard_headers):
        no = sh.get("split_no")
        n = sh.get("split_count")
        if no is None or n is None:
            raise ValueError(f"shard {idx}: missing split.no / split.count")
        if int(no) != idx or int(n) != count:
            raise ValueError(f"shard {idx}: says shard {no} of {n}, expected {idx} of {count}")
        if int(sh["alignment"]) != alignment or int(sh["version"]) != version:
            raise ValueError(f"shard {idx}: alignment or version differs from first shard")
        total_tensors += int(sh["n_tensors"])
    declared = first.get("split_tensors")
    if declared is not None and int(declared) != total_tensors:
        raise ValueError(f"shards hold {total_tensors} tensors, first shard says {declared}")
    seen_names = set()
    tensor_table_bytes = 0
    base = 0
    blocks = []
    for sh in shard_headers:
        for t in sh["tensors"]:
            name = t["name"]
            if name in seen_names:
                raise ValueError(f"duplicate tensor name across shards: {name}")
            seen_names.add(name)
            tensor_table_bytes += 24 + int(t["name_len"]) + 8 * int(t["ndims"])
        blocks.append({
            "size": int(sh["size"]),
            "data_start": int(sh["data_start"]),
            "base": base,
            "block_bytes": int(sh["block_bytes"]),
        })
        base = align_up(base + int(sh["block_bytes"]), alignment)
    header_len = 24 + int(first["kept_kv_bytes"]) + tensor_table_bytes
    data_start = align_up(header_len, alignment)
    total = data_start + base
    return {
        "version": version,
        "alignment": alignment,
        "n_tensors": total_tensors,
        "header_len": header_len,
        "data_start": data_start,
        "total": total,
        "blocks": blocks,
    }


def parse_shell_vars(script_text):
    vars_map = {}
    assign_re = re.compile(r'^([A-Z0-9_]+)=("([^"]*)"|([0-9]+))$')
    for line in script_text.splitlines():
        m = assign_re.match(line.strip())
        if not m:
            continue
        name = m.group(1)
        raw = m.group(3) if m.group(3) is not None else m.group(4)
        expanded = re.sub(r"\$([A-Z0-9_]+)", lambda mm: vars_map.get(mm.group(1), mm.group(0)), raw)
        vars_map[name] = expanded
    return vars_map


def parse_artifact_identities(script_path):
    text = Path(script_path).read_text(encoding="utf-8")
    vars_map = parse_shell_vars(text)
    start = text.find("artifact_identity() {")
    if start < 0:
        raise ValueError(f"artifact_identity() not found in {script_path}")
    end = text.find("\n}", start)
    block = text[start:end]
    identities = {}
    cur_name = None
    cur_bytes = None
    cur_sha = None
    for raw_line in block.splitlines():
        line = raw_line.strip()
        m_case = re.match(r'^"([^"]+)"\)$', line)
        if m_case:
            cur_name = re.sub(r"\$([A-Z0-9_]+)", lambda mm: vars_map.get(mm.group(1), mm.group(0)), m_case.group(1))
            cur_bytes = None
            cur_sha = None
            continue
        if cur_name is None:
            continue
        m_bytes = re.match(r"^expected_bytes=([0-9]+)$", line)
        if m_bytes:
            cur_bytes = int(m_bytes.group(1))
            continue
        m_sha = re.match(r"^expected_sha=([0-9a-f]{64})$", line)
        if m_sha:
            cur_sha = m_sha.group(1)
            continue
        if line == ";;":
            if cur_bytes is not None and cur_sha is not None:
                identities[cur_name] = (cur_bytes, cur_sha)
            cur_name = None
    return identities


def list_runnable_targets(script_path):
    res = subprocess.run(
        ["sh", str(script_path), "--list-tsv"],
        capture_output=True, text=True, check=True,
    )
    out = []
    for line in res.stdout.splitlines():
        if not line:
            continue
        cols = line.split("\t")
        if len(cols) >= 7 and cols[-1] == "1":
            out.append({
                "id": cols[0],
                "label": cols[1],
                "size": cols[2],
                "repo": cols[3],
                "output": cols[4],
            })
    return out


def remote_files_for_target(target_id, output_name):
    if target_id in SHARDED_SPECS:
        prefix, count = SHARDED_SPECS[target_id]
        return [f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
    return [output_name]


def hash_file_blocks(path, block_bytes):
    whole = hashlib.sha256()
    blocks = []
    total = 0
    with open(path, "rb") as f:
        while True:
            blk = hashlib.sha256()
            blk_len = 0
            while blk_len < block_bytes:
                want = min(STREAM_CHUNK, block_bytes - blk_len)
                chunk = f.read(want)
                if not chunk:
                    break
                whole.update(chunk)
                blk.update(chunk)
                blk_len += len(chunk)
                total += len(chunk)
            if blk_len == 0:
                break
            blocks.append(blk.hexdigest())
    return total, whole.hexdigest(), blocks


def compute_joined_bytes(shard_paths):
    headers = [
        parse_gguf_shard_header_from_file(p, capture_kept_kv=(idx == 0), check_bounds=True)
        for idx, p in enumerate(shard_paths)
    ]
    return int(compute_virtual_joined_layout(headers)["total"])


def resolve_hf_token(explicit_token=None):
    if explicit_token:
        tok = explicit_token.strip()
        if tok:
            return tok
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    cache_path = Path.home() / ".cache" / "huggingface" / "token"
    if cache_path.is_file():
        try:
            tok = cache_path.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        except OSError:
            pass
    return None


def resolve_hf_base_url(explicit_base_url=None):
    base = explicit_base_url or os.environ.get("JUCEE_HF_BASE_URL") or DEFAULT_HF_BASE_URL
    return base.rstrip("/")


def hf_artifact_url(repo, revision, remote, base_url=None):
    if not isinstance(revision, str) or not HEX40_RE.match(revision):
        raise ValueError(f"revision must be a 40-hex commit SHA: {revision!r}")
    base = resolve_hf_base_url(base_url)
    quoted_remote = urllib.parse.quote(remote, safe="/")
    return f"{base}/{repo}/resolve/{revision}/{quoted_remote}"


class SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        orig = urllib.parse.urlsplit(req.full_url)
        dest = urllib.parse.urlsplit(resolved)
        if dest.scheme not in ("http", "https"):
            raise UnsafeRedirectError(f"refusing redirect to unsupported scheme: {resolved}")
        if orig.scheme == "https" and dest.scheme != "https":
            raise UnsafeRedirectError(f"refusing HTTPS downgrade redirect to {resolved}")
        new_req = super().redirect_request(req, fp, code, msg, headers, resolved)
        if new_req is None:
            return None
        if (orig.hostname or "").lower() != (dest.hostname or "").lower() or orig.port != dest.port:
            for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                for key in list(hdr_map.keys()):
                    if key.lower() == "authorization":
                        del hdr_map[key]
        return new_req


def make_http_opener():
    return urllib.request.build_opener(SafeAuthRedirectHandler())


def parse_content_range(value):
    if not value:
        return None
    m = CONTENT_RANGE_RE.match(value.strip())
    if not m:
        return None
    r_start = int(m.group(1))
    r_end = int(m.group(2))
    r_total = None if m.group(3) == "*" else int(m.group(3))
    return r_start, r_end, r_total


def _retry_sleep(attempt):
    time.sleep(min(30.0, 0.5 * (2 ** min(attempt, 6))))


def _open_range_response(opener, url, start, end, token, timeout):
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "jucee-block-hashes/1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    return opener.open(req, timeout=timeout)


def fetch_hf_range(url, start, end, expected_total=None, token=None,
                   timeout=DEFAULT_HTTP_TIMEOUT, max_retries=DEFAULT_MAX_RETRIES):
    if start < 0 or end < start:
        raise ValueError(f"invalid byte range {start}-{end}")
    want = end - start + 1
    opener = make_http_opener()
    attempt = 0
    while True:
        try:
            with _open_range_response(opener, url, start, end, token, timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status == 206:
                    cr = parse_content_range(resp.headers.get("Content-Range"))
                    if cr is None or cr[0] != start or cr[1] != end:
                        raise ValueError(f"{url}: unexpected Content-Range {resp.headers.get('Content-Range')!r}")
                    if expected_total is not None and cr[2] is not None and cr[2] != expected_total:
                        raise ValueError(f"{url}: remote size mismatch (got {cr[2]}, expected {expected_total})")
                elif status == 200:
                    if start != 0:
                        raise ValueError(f"{url}: server returned 200 instead of 206 for Range bytes={start}-{end}")
                    cl = resp.headers.get("Content-Length")
                    if cl is not None:
                        cl_int = int(cl)
                        if expected_total is not None and cl_int != expected_total:
                            raise ValueError(f"{url}: remote size mismatch (got {cl_int}, expected {expected_total})")
                        if cl_int < want:
                            raise ValueError(f"{url}: remote shorter than requested range ({cl_int} < {want})")
                else:
                    raise ValueError(f"{url}: unexpected HTTP status {status}")
                buf = bytearray()
                while len(buf) < want:
                    chunk = resp.read(min(STREAM_CHUNK, want - len(buf)))
                    if not chunk:
                        raise EOFError(f"{url}: range response truncated at {len(buf)}/{want}")
                    buf.extend(chunk)
                return bytes(buf)
        except UnsafeRedirectError:
            raise
        except urllib.error.HTTPError as exc:
            code = exc.code
            if code not in RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise
            exc.close()
            attempt += 1
            _retry_sleep(attempt)
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, EOFError):
            if attempt >= max_retries:
                raise
            attempt += 1
            _retry_sleep(attempt)


def fetch_hf_shard_header(url, expected_bytes, capture_kept_kv=False, token=None,
                          timeout=DEFAULT_HTTP_TIMEOUT, max_retries=DEFAULT_MAX_RETRIES):
    if expected_bytes <= 0:
        raise ValueError(f"{url}: expected_bytes must be positive")
    probe = 4 * 1024 * 1024
    for _ in range(6):
        end = min(probe, expected_bytes) - 1
        data = fetch_hf_range(
            url, 0, end, expected_total=expected_bytes,
            token=token, timeout=timeout, max_retries=max_retries,
        )
        try:
            header = parse_gguf_shard_header(
                data, expected_bytes,
                capture_kept_kv=capture_kept_kv,
                check_bounds=True,
            )
            if len(data) >= header["data_start"]:
                return header, data[:header["data_start"]]
            if header["data_start"] > MAX_GGUF_HEADER_BYTES:
                raise ValueError(f"{url}: GGUF header data_start {header['data_start']} exceeds limit")
            probe = max(probe * 4, header["data_start"])
            continue
        except IncompleteGGUFHeader:
            pass
        if end + 1 >= expected_bytes or probe >= MAX_GGUF_HEADER_BYTES:
            break
        probe = min(probe * 4, MAX_GGUF_HEADER_BYTES)
    raise ValueError(f"{url}: could not read complete GGUF header within {probe} bytes")


def stream_hf_artifact_blocks(url, expected_bytes, expected_sha, block_bytes,
                              capture_header=False, capture_kept_kv=False,
                              token=None, timeout=DEFAULT_HTTP_TIMEOUT,
                              max_retries=DEFAULT_MAX_RETRIES, progress=None):
    if expected_bytes <= 0:
        raise ValueError(f"{url}: expected_bytes must be positive")
    if block_bytes <= 0:
        raise ValueError(f"block_bytes must be positive: {block_bytes}")
    opener = make_http_opener()
    whole = hashlib.sha256()
    blocks = []
    committed_offset = 0
    header_info = None
    header_buf = bytearray()
    attempt = 0

    while committed_offset < expected_bytes:
        whole_checkpoint = whole.copy()
        header_info_checkpoint = header_info
        header_buf_len_checkpoint = len(header_buf)
        try:
            with _open_range_response(opener, url, committed_offset, expected_bytes - 1, token, timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status == 206:
                    cr = parse_content_range(resp.headers.get("Content-Range"))
                    if cr is None or cr[0] != committed_offset or cr[1] != expected_bytes - 1:
                        raise ValueError(f"{url}: unexpected Content-Range {resp.headers.get('Content-Range')!r}")
                    if cr[2] is not None and cr[2] != expected_bytes:
                        raise ValueError(f"{url}: size mismatch (got {cr[2]}, expected {expected_bytes})")
                    cl = resp.headers.get("Content-Length")
                    if cl is not None and int(cl) != expected_bytes - committed_offset:
                        raise ValueError(f"{url}: Content-Length mismatch (got {cl}, expected {expected_bytes - committed_offset})")
                elif status == 200:
                    if committed_offset != 0:
                        raise ValueError(f"{url}: server returned 200 instead of 206 resuming at {committed_offset}")
                    cl = resp.headers.get("Content-Length")
                    if cl is not None and int(cl) != expected_bytes:
                        raise ValueError(f"{url}: size mismatch (got {cl}, expected {expected_bytes})")
                else:
                    raise ValueError(f"{url}: unexpected HTTP status {status}")

                while committed_offset < expected_bytes:
                    whole_checkpoint = whole.copy()
                    header_info_checkpoint = header_info
                    header_buf_len_checkpoint = len(header_buf)
                    blk = hashlib.sha256()
                    blk_want = min(block_bytes, expected_bytes - committed_offset)
                    blk_got = 0
                    while blk_got < blk_want:
                        want = min(STREAM_CHUNK, blk_want - blk_got)
                        chunk = resp.read(want)
                        if not chunk:
                            raise EOFError(f"{url}: stream ended early at {committed_offset + blk_got}/{expected_bytes}")
                        whole.update(chunk)
                        blk.update(chunk)
                        blk_got += len(chunk)
                        if capture_header and header_info is None:
                            header_buf.extend(chunk)
                            if len(header_buf) > MAX_GGUF_HEADER_BYTES:
                                raise ValueError(f"{url}: GGUF header exceeds {MAX_GGUF_HEADER_BYTES} bytes")
                            try:
                                header_info = parse_gguf_shard_header(
                                    header_buf, expected_bytes,
                                    capture_kept_kv=capture_kept_kv,
                                    check_bounds=True,
                                )
                            except IncompleteGGUFHeader:
                                pass
                    if committed_offset + blk_got == expected_bytes:
                        extra = resp.read(1)
                        if extra:
                            raise ValueError(f"{url}: remote stream returned more than {expected_bytes} bytes")
                    blocks.append(blk.hexdigest())
                    committed_offset += blk_got
                    if header_info is not None and header_buf:
                        header_buf.clear()
                    attempt = 0
                    if progress is not None:
                        try:
                            progress(committed_offset, expected_bytes, len(blocks))
                        except Exception as exc:
                            raise _ProgressCallbackError(exc) from exc
        except _ProgressCallbackError as exc:
            raise exc.original
        except UnsafeRedirectError:
            raise
        except urllib.error.HTTPError as exc:
            code = exc.code
            whole = whole_checkpoint
            header_info = header_info_checkpoint
            if header_info is None:
                del header_buf[header_buf_len_checkpoint:]
            if code not in RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise
            exc.close()
            attempt += 1
            _retry_sleep(attempt)
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, EOFError):
            whole = whole_checkpoint
            header_info = header_info_checkpoint
            if header_info is None:
                del header_buf[header_buf_len_checkpoint:]
            if attempt >= max_retries:
                raise
            attempt += 1
            _retry_sleep(attempt)

    if capture_header and header_info is None:
        raise ValueError(f"{url}: GGUF header incomplete at end of shard")
    actual_sha = whole.hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"{url}: SHA-256 mismatch (got {actual_sha}, expected {expected_sha})")
    need_blocks = math.ceil(expected_bytes / block_bytes)
    if len(blocks) != need_blocks:
        raise ValueError(f"{url}: block count mismatch (got {len(blocks)}, expected {need_blocks})")
    return expected_bytes, actual_sha, blocks, header_info


def hash_virtual_shard_from_joined(prefix_bytes, joined_path, file_offset, payload_bytes, block_bytes):
    whole = hashlib.sha256()
    blocks = []
    total = 0
    blk = hashlib.sha256()
    blk_len = 0

    def feed(data):
        nonlocal total, blk, blk_len
        mv = memoryview(data)
        pos = 0
        n = len(mv)
        while pos < n:
            take = min(block_bytes - blk_len, n - pos)
            part = mv[pos:pos + take]
            whole.update(part)
            blk.update(part)
            blk_len += take
            total += take
            pos += take
            if blk_len == block_bytes:
                blocks.append(blk.hexdigest())
                blk = hashlib.sha256()
                blk_len = 0

    if prefix_bytes:
        feed(prefix_bytes)
    if payload_bytes > 0:
        with open(joined_path, "rb") as f:
            f.seek(file_offset)
            rem = payload_bytes
            while rem > 0:
                chunk = f.read(min(STREAM_CHUNK, rem))
                if not chunk:
                    raise ValueError(f"{joined_path}: ended early reading {payload_bytes} payload bytes at {file_offset}")
                feed(chunk)
                rem -= len(chunk)
    if blk_len > 0:
        blocks.append(blk.hexdigest())
    return total, whole.hexdigest(), blocks


def build_base_manifest(script_path, existing_manifest=None, block_bytes=DEFAULT_BLOCK_BYTES, reset=False):
    identities = parse_artifact_identities(script_path)
    targets_list = list_runnable_targets(script_path)
    old_targets = {}
    if not reset and isinstance(existing_manifest, dict) and existing_manifest.get("blockBytes") == block_bytes:
        ot = existing_manifest.get("targets")
        if isinstance(ot, dict):
            old_targets = ot
    targets = {}
    for row in targets_list:
        tid = row["id"]
        repo = row["repo"]
        rev = PINNED_REVISIONS.get(repo)
        if not rev:
            raise ValueError(f"missing pinned revision for repo {repo} (target {tid})")
        old_entry = old_targets.get(tid) if isinstance(old_targets.get(tid), dict) else None
        old_arts = {}
        if (old_entry and old_entry.get("repo") == repo and old_entry.get("revision") == rev and
                old_entry.get("output") == row["output"] and isinstance(old_entry.get("artifacts"), list)):
            for oa in old_entry["artifacts"]:
                if isinstance(oa, dict) and isinstance(oa.get("remote"), str):
                    old_arts[oa["remote"]] = oa
        artifacts = []
        all_preserved = bool(old_arts)
        for remote in remote_files_for_target(tid, row["output"]):
            if remote not in identities:
                raise ValueError(f"artifact {remote} for {tid} missing from artifact_identity()")
            exp_bytes, exp_sha = identities[remote]
            need_blocks = (exp_bytes + block_bytes - 1) // block_bytes
            oa = old_arts.get(remote)
            prev_blocks = []
            if (oa and oa.get("bytes") == exp_bytes and oa.get("sha256") == exp_sha and
                    isinstance(oa.get("blocks"), list) and len(oa["blocks"]) == need_blocks and
                    all(isinstance(h, str) and HEX64_RE.match(h) for h in oa["blocks"])):
                prev_blocks = list(oa["blocks"])
            else:
                all_preserved = False
            artifacts.append({
                "remote": remote,
                "bytes": exp_bytes,
                "sha256": exp_sha,
                "blocks": prev_blocks,
            })
        entry = {
            "repo": repo,
            "revision": rev,
            "output": row["output"],
            "artifacts": artifacts,
        }
        if len(artifacts) > 1:
            jb = old_entry.get("joinedBytes") if old_entry else None
            if all_preserved and isinstance(jb, int) and not isinstance(jb, bool) and jb > 0:
                entry["joinedBytes"] = jb
            else:
                for a in artifacts:
                    a["blocks"] = []
        elif not all_preserved:
            for a in artifacts:
                a["blocks"] = []
        targets[tid] = entry
    return {
        "version": 1,
        "blockBytes": block_bytes,
        "targets": targets,
    }


def locate_artifact(directory, remote):
    d = Path(directory)
    cand1 = d / remote
    if cand1.is_file():
        return cand1
    cand2 = d / os.path.basename(remote)
    if cand2.is_file():
        return cand2
    raise FileNotFoundError(f"artifact {remote} not found under {directory}")


def populate_target(manifest, target_id, directory, script_path):
    identities = parse_artifact_identities(script_path)
    targets = manifest.get("targets", {})
    if target_id not in targets:
        raise ValueError(f"unknown target {target_id}")
    block_bytes = int(manifest["blockBytes"])
    entry = targets[target_id]
    found_paths = []
    new_arts = []
    for art in entry["artifacts"]:
        remote = art["remote"]
        if remote not in identities:
            raise ValueError(f"artifact {remote} missing from {script_path}")
        exp_bytes, exp_sha = identities[remote]
        path = locate_artifact(directory, remote)
        actual_bytes, actual_sha, blocks = hash_file_blocks(path, block_bytes)
        if actual_bytes != exp_bytes:
            raise ValueError(f"{path}: size mismatch (got {actual_bytes}, expected {exp_bytes})")
        if actual_sha != exp_sha:
            raise ValueError(f"{path}: SHA-256 mismatch (got {actual_sha}, expected {exp_sha})")
        new_arts.append({
            "remote": remote,
            "bytes": exp_bytes,
            "sha256": exp_sha,
            "blocks": blocks,
        })
        found_paths.append(path)
    joined_bytes = compute_joined_bytes(found_paths) if len(found_paths) > 1 else None
    entry["artifacts"] = new_arts
    if joined_bytes is not None:
        entry["joinedBytes"] = joined_bytes
    return entry


def _load_stream_state(state_file, target_id, repo, revision, block_bytes):
    if not state_file:
        return {}
    p = Path(state_file)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if (doc.get("version") != 1 or doc.get("target") != target_id or
            doc.get("repo") != repo or doc.get("revision") != revision or
            doc.get("blockBytes") != block_bytes or not isinstance(doc.get("shards"), dict)):
        return {}
    return dict(doc["shards"])


def _save_stream_state(state_file, target_id, repo, revision, block_bytes, shards):
    if not state_file:
        return
    p = Path(state_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(p, {
        "version": 1,
        "target": target_id,
        "repo": repo,
        "revision": revision,
        "blockBytes": block_bytes,
        "shards": shards,
    })


def _state_shard_valid(rec, exp_bytes, exp_sha, block_bytes, need_header):
    if not isinstance(rec, dict):
        return False
    if rec.get("bytes") != exp_bytes or rec.get("sha256") != exp_sha:
        return False
    blocks = rec.get("blocks")
    need_blocks = math.ceil(exp_bytes / block_bytes)
    if (not isinstance(blocks, list) or len(blocks) != need_blocks or
            not all(isinstance(h, str) and HEX64_RE.match(h) for h in blocks)):
        return False
    if len(blocks) == 1 and blocks[0] != exp_sha:
        return False
    if need_header:
        hdr = rec.get("header")
        if (not isinstance(hdr, dict) or not isinstance(hdr.get("tensors"), list) or
                not isinstance(hdr.get("kept_kv_bytes"), int) or
                not isinstance(hdr.get("data_start"), int) or
                not isinstance(hdr.get("block_bytes"), int) or
                hdr.get("size") != exp_bytes):
            return False
    return True


def populate_target_from_hf(manifest, target_id, script_path, hf_base_url=None,
                            token=None, state_file=None,
                            timeout=DEFAULT_HTTP_TIMEOUT,
                            max_retries=DEFAULT_MAX_RETRIES, progress=None):
    identities = parse_artifact_identities(script_path)
    targets = manifest.get("targets", {})
    if target_id not in targets:
        raise ValueError(f"unknown target {target_id}")
    block_bytes = int(manifest["blockBytes"])
    entry = targets[target_id]
    repo = entry.get("repo", "")
    revision = entry.get("revision", "")
    if not repo or not HEX40_RE.match(revision):
        raise ValueError(f"target {target_id}: invalid repo/revision ({repo!r} @ {revision!r})")
    arts = entry["artifacts"]
    is_sharded = len(arts) > 1
    saved = _load_stream_state(state_file, target_id, repo, revision, block_bytes)
    new_arts = []
    shard_headers = []

    for idx, art in enumerate(arts):
        remote = art["remote"]
        if remote not in identities:
            raise ValueError(f"artifact {remote} missing from {script_path}")
        exp_bytes, exp_sha = identities[remote]
        cached = saved.get(remote)
        if _state_shard_valid(cached, exp_bytes, exp_sha, block_bytes, is_sharded):
            blocks = list(cached["blocks"])
            header_info = cached.get("header")
        else:
            url = hf_artifact_url(repo, revision, remote, base_url=hf_base_url)
            shard_cb = None
            if progress is not None:
                def shard_cb(done_b, total_b, n_blks, _idx=idx, _cnt=len(arts), _rem=remote):
                    progress(_idx + 1, _cnt, _rem, done_b, total_b, n_blks)
            _, _, blocks, header_info = stream_hf_artifact_blocks(
                url, exp_bytes, exp_sha, block_bytes,
                capture_header=is_sharded,
                capture_kept_kv=(is_sharded and idx == 0),
                token=token,
                timeout=timeout,
                max_retries=max_retries,
                progress=shard_cb,
            )
            saved[remote] = {
                "bytes": exp_bytes,
                "sha256": exp_sha,
                "blocks": blocks,
                "header": header_info,
            }
            _save_stream_state(state_file, target_id, repo, revision, block_bytes, saved)
        new_arts.append({
            "remote": remote,
            "bytes": exp_bytes,
            "sha256": exp_sha,
            "blocks": blocks,
        })
        if is_sharded:
            shard_headers.append(header_info)

    joined_bytes = int(compute_virtual_joined_layout(shard_headers)["total"]) if is_sharded else None
    entry["artifacts"] = new_arts
    if joined_bytes is not None:
        entry["joinedBytes"] = joined_bytes
    return entry


def populate_target_from_joined(manifest, target_id, joined_path, script_path,
                                hf_base_url=None, token=None,
                                timeout=DEFAULT_HTTP_TIMEOUT,
                                max_retries=DEFAULT_MAX_RETRIES, progress=None):
    identities = parse_artifact_identities(script_path)
    targets = manifest.get("targets", {})
    if target_id not in targets:
        raise ValueError(f"unknown target {target_id}")
    block_bytes = int(manifest["blockBytes"])
    entry = targets[target_id]
    repo = entry.get("repo", "")
    revision = entry.get("revision", "")
    if not repo or not HEX40_RE.match(revision):
        raise ValueError(f"target {target_id}: invalid repo/revision ({repo!r} @ {revision!r})")
    arts = entry["artifacts"]
    if len(arts) <= 1:
        raise ValueError(f"target {target_id} is not sharded; use --dir for single-file local hashing")
    jp = Path(joined_path)
    if not jp.is_file():
        raise FileNotFoundError(f"joined GGUF not found: {jp}")
    joined_size = jp.stat().st_size

    shard_headers = []
    shard_prefixes = []
    exp_list = []
    for idx, art in enumerate(arts):
        remote = art["remote"]
        if remote not in identities:
            raise ValueError(f"artifact {remote} missing from {script_path}")
        exp_bytes, exp_sha = identities[remote]
        url = hf_artifact_url(repo, revision, remote, base_url=hf_base_url)
        header, prefix = fetch_hf_shard_header(
            url, exp_bytes,
            capture_kept_kv=(idx == 0),
            token=token,
            timeout=timeout,
            max_retries=max_retries,
        )
        shard_headers.append(header)
        shard_prefixes.append(prefix)
        exp_list.append((remote, exp_bytes, exp_sha))

    layout = compute_virtual_joined_layout(shard_headers)
    if joined_size != layout["total"]:
        raise ValueError(f"{jp}: joined size mismatch (got {joined_size}, virtual layout {layout['total']})")

    new_arts = []
    for idx, ((remote, exp_bytes, exp_sha), prefix, blk_plan) in enumerate(
        zip(exp_list, shard_prefixes, layout["blocks"])
    ):
        file_offset = layout["data_start"] + blk_plan["base"]
        actual_bytes, actual_sha, blocks = hash_virtual_shard_from_joined(
            prefix, jp, file_offset, blk_plan["block_bytes"], block_bytes,
        )
        if actual_bytes != exp_bytes:
            raise ValueError(f"{remote}: reconstructed size mismatch (got {actual_bytes}, expected {exp_bytes})")
        if actual_sha != exp_sha:
            raise ValueError(f"{remote}: reconstructed SHA-256 mismatch (got {actual_sha}, expected {exp_sha})")
        if progress is not None:
            progress(idx + 1, len(exp_list), remote, actual_bytes, exp_bytes, len(blocks))
        new_arts.append({
            "remote": remote,
            "bytes": exp_bytes,
            "sha256": exp_sha,
            "blocks": blocks,
        })

    entry["artifacts"] = new_arts
    entry["joinedBytes"] = int(layout["total"])
    return entry


def verify_manifest(manifest_path, script_path):
    errors = []
    p = Path(manifest_path)
    if not p.is_file():
        return [f"missing manifest: {p}"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{p}: invalid JSON: {exc}"]
    if data.get("version") != 1:
        errors.append(f"{p}: unsupported version {data.get('version')!r}")
    block_bytes = data.get("blockBytes")
    if not isinstance(block_bytes, int) or block_bytes <= 0:
        errors.append(f"{p}: invalid blockBytes {block_bytes!r}")
        return errors
    targets = data.get("targets")
    if not isinstance(targets, dict):
        errors.append(f"{p}: missing targets object")
        return errors
    identities = parse_artifact_identities(script_path)
    runnable = list_runnable_targets(script_path)
    runnable_ids = {r["id"] for r in runnable}
    for row in runnable:
        tid = row["id"]
        if tid not in targets:
            errors.append(f"{p}: missing runnable catalog target `{tid}`")
            continue
        t = targets[tid]
        if t.get("repo") != row["repo"]:
            errors.append(f"{p}: target `{tid}` repo mismatch ({t.get('repo')!r} != {row['repo']!r})")
        if t.get("output") != row["output"]:
            errors.append(f"{p}: target `{tid}` output mismatch ({t.get('output')!r} != {row['output']!r})")
        rev = t.get("revision", "")
        if not isinstance(rev, str) or not HEX40_RE.match(rev):
            errors.append(f"{p}: target `{tid}` revision must be a 40-hex commit SHA (got {rev!r})")
        expected_remotes = remote_files_for_target(tid, row["output"])
        arts = t.get("artifacts")
        if not isinstance(arts, list) or len(arts) != len(expected_remotes):
            errors.append(f"{p}: target `{tid}` artifacts count mismatch")
            continue
        populated = 0
        for art, exp_remote in zip(arts, expected_remotes):
            if art.get("remote") != exp_remote:
                errors.append(f"{p}: target `{tid}` remote mismatch ({art.get('remote')!r} != {exp_remote!r})")
                continue
            if exp_remote not in identities:
                errors.append(f"{p}: artifact `{exp_remote}` missing from artifact_identity()")
                continue
            exp_bytes, exp_sha = identities[exp_remote]
            if art.get("bytes") != exp_bytes:
                errors.append(f"{p}: `{exp_remote}` bytes mismatch ({art.get('bytes')} != {exp_bytes})")
            if art.get("sha256") != exp_sha:
                errors.append(f"{p}: `{exp_remote}` sha256 mismatch")
            blocks = art.get("blocks")
            if not isinstance(blocks, list):
                errors.append(f"{p}: `{exp_remote}` blocks must be a list")
                continue
            if blocks:
                populated += 1
                need = math.ceil(exp_bytes / block_bytes)
                if len(blocks) != need:
                    errors.append(f"{p}: `{exp_remote}` has {len(blocks)} block hashes, expected {need}")
                for idx, h in enumerate(blocks):
                    if not isinstance(h, str) or not HEX64_RE.match(h):
                        errors.append(f"{p}: `{exp_remote}` block {idx} is not a 64-hex SHA-256")
                        break
                if len(blocks) == 1 and blocks[0] != exp_sha:
                    errors.append(f"{p}: single-block `{exp_remote}` block hash does not match whole-file sha256")
        if 0 < populated < len(arts):
            errors.append(f"{p}: target `{tid}` is partially populated ({populated}/{len(arts)} artifacts have blocks)")
        if populated == len(arts) and len(arts) > 1:
            jb = t.get("joinedBytes")
            if not isinstance(jb, int) or jb <= 0:
                errors.append(f"{p}: sharded target `{tid}` has blocks populated but is missing joinedBytes")
    extra_ids = sorted(set(targets.keys()) - runnable_ids)
    if extra_ids:
        errors.append(f"{p}: unexpected targets not in --list-tsv runnable list: {', '.join(extra_ids)}")
    return errors


def build_fixture_manifest(target_id, repo, revision, output_name, block_bytes, files, remotes):
    if not HEX40_RE.match(revision):
        raise ValueError(f"revision must be 40-hex commit SHA: {revision}")
    if remotes and len(remotes) != len(files):
        raise ValueError("--remotes count must match --files count")
    artifacts = []
    paths = [Path(f) for f in files]
    for idx, p in enumerate(paths):
        sz, sha, blocks = hash_file_blocks(p, block_bytes)
        remote = remotes[idx] if remotes else p.name
        artifacts.append({
            "remote": remote,
            "bytes": sz,
            "sha256": sha,
            "blocks": blocks,
        })
    entry = {
        "repo": repo,
        "revision": revision,
        "output": output_name,
        "artifacts": artifacts,
    }
    if len(paths) > 1:
        entry["joinedBytes"] = compute_joined_bytes(paths)
    return {
        "version": 1,
        "blockBytes": block_bytes,
        "targets": {target_id: entry},
    }


def write_json_atomic(path, data):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _stderr_progress(idx, count, remote, done_bytes, total_bytes, n_blocks):
    pct = 100.0 * done_bytes / total_bytes if total_bytes else 100.0
    print(
        f"[{idx}/{count}] {remote}: {done_bytes / (1 << 30):.2f}/{total_bytes / (1 << 30):.2f} GiB "
        f"({pct:.1f}%, {n_blocks} blocks)",
        file=sys.stderr,
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default=str(DEFAULT_SCRIPT))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--block-bytes", type=int, default=DEFAULT_BLOCK_BYTES)
    ap.add_argument("--init-manifest", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--verify-manifest", action="store_true")
    ap.add_argument("--target")
    ap.add_argument("--dir")
    ap.add_argument("--from-hf", action="store_true")
    ap.add_argument("--from-joined")
    ap.add_argument("--hf-base-url")
    ap.add_argument("--token")
    ap.add_argument("--state-file")
    ap.add_argument("--timeout", type=int, default=DEFAULT_HTTP_TIMEOUT)
    ap.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--repo")
    ap.add_argument("--revision")
    ap.add_argument("--output")
    ap.add_argument("--files", nargs="+")
    ap.add_argument("--remotes", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.fixture:
        if not (args.target and args.repo and args.revision and args.output and args.files and args.out):
            ap.error("--fixture requires --target --repo --revision --output --files --out")
        if Path(args.out).resolve() == DEFAULT_MANIFEST.resolve():
            ap.error("--fixture cannot overwrite engine/block_hashes.json")
        data = build_fixture_manifest(
            args.target, args.repo, args.revision, args.output,
            args.block_bytes, args.files, args.remotes,
        )
        write_json_atomic(args.out, data)
        return 0

    if args.init_manifest:
        existing = None
        mp = Path(args.manifest)
        if mp.is_file():
            existing = json.loads(mp.read_text(encoding="utf-8"))
        data = build_base_manifest(args.script, existing, args.block_bytes, reset=args.reset)
        write_json_atomic(mp, data)
        return 0

    if args.verify_manifest:
        errs = verify_manifest(args.manifest, args.script)
        if errs:
            for e in errs:
                print(e, file=sys.stderr)
            return 1
        print("block-hashes: ok")
        return 0

    if args.target:
        modes = sum(bool(x) for x in (args.dir, args.from_hf, args.from_joined))
        if modes != 1:
            ap.error("--target requires exactly one of --dir, --from-hf, or --from-joined")
        mp = Path(args.manifest)
        if mp.is_file():
            manifest = json.loads(mp.read_text(encoding="utf-8"))
        else:
            manifest = build_base_manifest(args.script, None, args.block_bytes)
        progress = None if args.quiet else _stderr_progress
        if args.dir:
            entry = populate_target(manifest, args.target, args.dir, args.script)
        elif args.from_hf:
            token = resolve_hf_token(args.token)
            entry = populate_target_from_hf(
                manifest, args.target, args.script,
                hf_base_url=args.hf_base_url,
                token=token,
                state_file=args.state_file,
                timeout=args.timeout,
                max_retries=args.max_retries,
                progress=progress,
            )
        else:
            token = resolve_hf_token(args.token)
            entry = populate_target_from_joined(
                manifest, args.target, args.from_joined, args.script,
                hf_base_url=args.hf_base_url,
                token=token,
                timeout=args.timeout,
                max_retries=args.max_retries,
                progress=progress,
            )
        if args.write:
            write_json_atomic(mp, manifest)
        else:
            print(json.dumps(entry, indent=2))
        return 0

    ap.error("choose one of --init-manifest, --verify-manifest, --target, or --fixture")


if __name__ == "__main__":
    raise SystemExit(main())
