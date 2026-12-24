#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))
import gguf_header

ALIGNMENT = 16384
DEFAULT_PREFIX = "Ergo-IQ2_XXS-MXFP4-DenseQ8"
DEFAULT_BASE_FILENAME = "Ergo-IQ2_XXS-Q2_K-DenseQ8.gguf"
DEFAULT_DONOR_REPO = "jucee/Amazon-Ergo-GGUF"
DEFAULT_DONOR_REVISION = "7e56ec4778a030c1200a89569342003e29bbab3c"
DEFAULT_DONOR_PREFIX = "Ergo-MXFP4"
DEFAULT_DONOR_SHARD_START = 3
DEFAULT_DONOR_SHARD_END = 15
DEFAULT_DONOR_SHARD_COUNT = 15
DEFAULT_EXPERTS_PER_SHARD = 7
DEFAULT_BLOCK_BYTES = 1073741824
DEFAULT_HF_BASE_URL = "https://huggingface.co"
DEFAULT_HEADER_PROBE_BYTES = 2 * 1024 * 1024
MAX_GGUF_HEADER_BYTES = 256 * 1024 * 1024
DEFAULT_HTTP_TIMEOUT = 120
DEFAULT_MAX_RETRIES = 8
DEFAULT_CHECKPOINT_MIB = 256
STREAM_CHUNK = 4 * 1024 * 1024
COPY_CHUNK = 16 * 1024 * 1024

QTYPE_F32 = 0
QTYPE_Q8_0 = 8
QTYPE_Q2_K = 10
QTYPE_IQ2_XXS = 16
QTYPE_BF16 = 30
QTYPE_MXFP4 = 39

GGUF_UINT32 = 4
GGUF_STRING = 8
GGUF_ARRAY = 9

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

SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
MOE_UP_RE = re.compile(r"^blk\.(\d+)\.ffn_up_exps\.weight$")
MOE_DOWN_RE = re.compile(r"^blk\.(\d+)\.ffn_down_exps\.weight$")
GGUF_MAX_ARRAY_NESTING = 64
GGUF_MAX_STRING = 64 * 1024 * 1024
JOIN_MAX_DIMS = 8

_SLEEP_FN = time.sleep


class IncompleteGGUFHeader(Exception):
    pass


class UnsafeRedirectError(urllib.error.URLError):
    pass


class StreamingBlockHasher:
    def __init__(self, block_bytes: int):
        if block_bytes <= 0:
            raise ValueError(f"block_bytes must be positive: {block_bytes}")
        self.block_bytes = block_bytes
        self.whole = hashlib.sha256()
        self.blocks: list[str] = []
        self._cur = hashlib.sha256()
        self._cur_len = 0
        self.total = 0

    def update(self, data: bytes | bytearray | memoryview) -> None:
        mv = memoryview(data)
        pos = 0
        n = len(mv)
        while pos < n:
            take = min(self.block_bytes - self._cur_len, n - pos)
            chunk = mv[pos : pos + take]
            self.whole.update(chunk)
            self._cur.update(chunk)
            self._cur_len += take
            self.total += take
            pos += take
            if self._cur_len == self.block_bytes:
                self.blocks.append(self._cur.hexdigest())
                self._cur = hashlib.sha256()
                self._cur_len = 0

    def finish(self) -> tuple[int, str, list[str]]:
        if self._cur_len > 0:
            self.blocks.append(self._cur.hexdigest())
            self._cur = hashlib.sha256()
            self._cur_len = 0
        return self.total, self.whole.hexdigest(), list(self.blocks)


def align_up(x: int, a: int = ALIGNMENT) -> int:
    if a <= 0:
        raise ValueError(f"invalid alignment: {a}")
    return ((x + a - 1) // a) * a


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(k: str, v: int) -> bytes:
    return gguf_str(k) + struct.pack("<II", GGUF_UINT32, int(v))


def tensor_header_bytes(name: str, dims: list[int] | tuple[int, ...], qtype: int, offset: int) -> bytes:
    return (
        gguf_str(name)
        + struct.pack("<I", len(dims))
        + b"".join(struct.pack("<Q", int(d)) for d in dims)
        + struct.pack("<IQ", int(qtype), int(offset))
    )


def build_gguf_header(version: int, raw_kvs: list[bytes], tensors: list[dict], offset_key: str = "offset") -> bytes:
    return (
        struct.pack("<4sIQQ", b"GGUF", int(version), len(tensors), len(raw_kvs))
        + b"".join(raw_kvs)
        + b"".join(
            tensor_header_bytes(t["name"], t["dims"], t["type"], t[offset_key])
            for t in tensors
        )
    )


def calc_tensor_bytes(ttype: int, dims: list[int] | tuple[int, ...], name: str) -> int:
    if ttype not in gguf_header.TYPE_LAYOUT:
        raise ValueError(f"{name}: tensor type {ttype} has no known size")
    elems, bsize = gguf_header.TYPE_LAYOUT[ttype]
    n = 1
    for d in dims:
        n *= int(d)
    if n % elems != 0:
        raise ValueError(f"{name}: {n} values do not fill whole blocks of type {ttype}")
    return (n // elems) * bsize


def full_sync(fd: int) -> None:
    if hasattr(fcntl, "F_FULLFSYNC"):
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except OSError:
            pass
    os.fsync(fd)


def sync_folder_of(path: Path) -> None:
    folder = str(path.parent) or "."
    try:
        fd = os.open(folder, os.O_RDONLY)
        try:
            full_sync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
        fp.flush()
        full_sync(fp.fileno())
    os.replace(tmp, path)
    sync_folder_of(path)


def write_zeros(fp, count: int, hasher: StreamingBlockHasher | None = None) -> None:
    if count <= 0:
        return
    buf = b"\x00" * min(count, 1 << 20)
    rem = count
    while rem > 0:
        take = min(len(buf), rem)
        chunk = buf if take == len(buf) else buf[:take]
        fp.write(chunk)
        if hasher is not None:
            hasher.update(chunk)
        rem -= take


def hash_file_blocks(path: Path, block_bytes: int = DEFAULT_BLOCK_BYTES) -> tuple[int, str, list[str]]:
    hasher = StreamingBlockHasher(block_bytes)
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(STREAM_CHUNK)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.finish()


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    if explicit_token:
        tok = explicit_token.strip()
        if tok:
            return tok
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    for candidate in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".jucee" / "hf_token",
    ):
        if candidate.is_file():
            try:
                tok = candidate.read_text(encoding="utf-8").strip()
                if tok:
                    return tok
            except OSError:
                pass
    return None


def default_donor_base_url(
    repo: str = DEFAULT_DONOR_REPO,
    revision: str = DEFAULT_DONOR_REVISION,
    hf_base_url: str = DEFAULT_HF_BASE_URL,
) -> str:
    return f"{hf_base_url.rstrip('/')}/{repo}/resolve/{revision}"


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


def parse_content_range(value: str | None) -> tuple[int, int, int | None] | None:
    if not value:
        return None
    m = CONTENT_RANGE_RE.match(value.strip())
    if not m:
        return None
    r_start = int(m.group(1))
    r_end = int(m.group(2))
    r_total = None if m.group(3) == "*" else int(m.group(3))
    return r_start, r_end, r_total


def _parse_retry_after(headers) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    if val < 0:
        return None
    return min(val, 120.0)


def _retry_sleep(attempt: int, retry_after: float | None = None) -> None:
    base = min(60.0, 0.5 * (2 ** min(attempt, 7)))
    delay = max(base, retry_after) if retry_after is not None else base
    _SLEEP_FN(delay)


def _open_range_response(opener, url: str, start: int, end: int, token: str | None, timeout: int):
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "jucee-ergo-fresh-mux/1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    return opener.open(req, timeout=timeout)


def fetch_range_prefix(
    url: str,
    probe_bytes: int = DEFAULT_HEADER_PROBE_BYTES,
    token: str | None = None,
    timeout: int = DEFAULT_HTTP_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> tuple[bytes, int]:
    if probe_bytes <= 0:
        raise ValueError(f"probe_bytes must be positive: {probe_bytes}")
    opener = make_http_opener()
    attempt = 0
    while True:
        try:
            with _open_range_response(opener, url, 0, probe_bytes - 1, token, timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status == 206:
                    cr = parse_content_range(resp.headers.get("Content-Range"))
                    if cr is None or cr[0] != 0 or cr[2] is None:
                        raise ValueError(f"{url}: unexpected Content-Range {resp.headers.get('Content-Range')!r}")
                    r_start, r_end, r_total = cr
                    want = min(probe_bytes, r_total)
                    if r_end != want - 1:
                        raise ValueError(
                            f"{url}: unexpected Content-Range end {r_end} (expected {want - 1} of {r_total})"
                        )
                    total_size = r_total
                elif status == 200:
                    cl = resp.headers.get("Content-Length")
                    if cl is None:
                        raise ValueError(f"{url}: missing Content-Length on 200 response")
                    total_size = int(cl)
                    if total_size <= 0:
                        raise ValueError(f"{url}: invalid Content-Length {total_size}")
                    want = min(probe_bytes, total_size)
                else:
                    raise ValueError(f"{url}: unexpected HTTP status {status}")
                buf = bytearray()
                while len(buf) < want:
                    chunk = resp.read(min(STREAM_CHUNK, want - len(buf)))
                    if not chunk:
                        raise EOFError(f"{url}: range response truncated at {len(buf)}/{want}")
                    buf.extend(chunk)
                return bytes(buf), total_size
        except UnsafeRedirectError:
            raise
        except urllib.error.HTTPError as exc:
            code = exc.code
            retry_after = _parse_retry_after(exc.headers)
            exc.close()
            if code not in RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise
            attempt += 1
            _retry_sleep(attempt, retry_after)
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, EOFError):
            if attempt >= max_retries:
                raise
            attempt += 1
            _retry_sleep(attempt)


def stream_range_to_file(
    url: str,
    remote_start: int,
    nbytes: int,
    expected_remote_size: int,
    out_fp,
    out_file_offset: int,
    already_written: int = 0,
    token: str | None = None,
    timeout: int = DEFAULT_HTTP_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    checkpoint_bytes: int = DEFAULT_CHECKPOINT_MIB * 1024 * 1024,
    on_checkpoint=None,
) -> int:
    if remote_start < 0 or nbytes <= 0 or already_written < 0 or already_written > nbytes:
        raise ValueError(
            f"invalid stream parameters: start={remote_start}, nbytes={nbytes}, already={already_written}"
        )
    if remote_start + nbytes > expected_remote_size:
        raise ValueError(f"{url}: range exceeds remote size {expected_remote_size}")
    opener = make_http_opener()
    written = already_written
    since_checkpoint = 0
    attempt = 0
    while written < nbytes:
        req_start = remote_start + written
        req_end = remote_start + nbytes - 1
        received_this_attempt = 0
        try:
            with _open_range_response(opener, url, req_start, req_end, token, timeout) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status == 206:
                    cr = parse_content_range(resp.headers.get("Content-Range"))
                    if cr is None or cr[0] != req_start or cr[1] < req_start or cr[1] > req_end:
                        raise ValueError(f"{url}: unexpected Content-Range {resp.headers.get('Content-Range')!r}")
                    if cr[2] is not None and cr[2] != expected_remote_size:
                        raise ValueError(
                            f"{url}: remote size mismatch (got {cr[2]}, expected {expected_remote_size})"
                        )
                    span_want = cr[1] - cr[0] + 1
                elif status == 200:
                    if req_start != 0:
                        raise ValueError(f"{url}: server returned 200 instead of 206 for Range bytes={req_start}-{req_end}")
                    cl = resp.headers.get("Content-Length")
                    if cl is not None and int(cl) != expected_remote_size:
                        raise ValueError(
                            f"{url}: remote size mismatch (got {int(cl)}, expected {expected_remote_size})"
                        )
                    span_want = nbytes - written
                else:
                    raise ValueError(f"{url}: unexpected HTTP status {status}")

                out_fp.seek(out_file_offset + written)
                span_got = 0
                while span_got < span_want:
                    chunk = resp.read(min(STREAM_CHUNK, span_want - span_got))
                    if not chunk:
                        raise EOFError(
                            f"{url}: range response truncated at {written}/{nbytes}"
                        )
                    out_fp.write(chunk)
                    clen = len(chunk)
                    written += clen
                    span_got += clen
                    received_this_attempt += clen
                    since_checkpoint += clen
                    if checkpoint_bytes > 0 and since_checkpoint >= checkpoint_bytes and on_checkpoint is not None:
                        out_fp.flush()
                        full_sync(out_fp.fileno())
                        on_checkpoint(written)
                        since_checkpoint = 0
                if received_this_attempt > 0:
                    attempt = 0
        except UnsafeRedirectError:
            raise
        except urllib.error.HTTPError as exc:
            code = exc.code
            retry_after = _parse_retry_after(exc.headers)
            exc.close()
            if code not in RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise
            attempt += 1
            _retry_sleep(attempt, retry_after)
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, EOFError):
            if received_this_attempt > 0:
                attempt = 0
            if attempt >= max_retries:
                raise
            attempt += 1
            _retry_sleep(attempt)
    return written


class GGUFBufferReader:
    def __init__(self, data: bytes | bytearray | memoryview):
        self.view = memoryview(data)
        self.length = len(self.view)
        self.pos = 0

    def take(self, n: int) -> memoryview:
        if n < 0 or self.pos + n > self.length:
            raise IncompleteGGUFHeader()
        start = self.pos
        self.pos += n
        return self.view[start : self.pos]

    def u32(self) -> int:
        return struct.unpack_from("<I", self.take(4), 0)[0]

    def u64(self) -> int:
        return struct.unpack_from("<Q", self.take(8), 0)[0]

    def read_str(self) -> str:
        slen = self.u64()
        if slen > GGUF_MAX_STRING:
            raise ValueError(f"string too long in GGUF header: {slen}")
        raw = bytes(self.take(slen))
        if b"\x00" in raw:
            raise ValueError("GGUF key or tensor name holds a NUL byte")
        return raw.decode("utf-8")

    def skip_value(self, vtype: int, depth: int = 0) -> None:
        if depth > GGUF_MAX_ARRAY_NESTING:
            raise ValueError("GGUF arrays nested too deeply")
        if vtype == GGUF_STRING:
            slen = self.u64()
            if slen > GGUF_MAX_STRING:
                raise ValueError(f"string value too long in GGUF header: {slen}")
            self.take(slen)
            return
        if vtype == GGUF_ARRAY:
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

    def read_int_or_skip(self, vtype: int) -> tuple[int, bool]:
        if vtype in GGUF_SCALAR_LAYOUT:
            size, fmt, is_int = GGUF_SCALAR_LAYOUT[vtype]
            raw = self.take(size)
            if is_int:
                return int(struct.unpack_from(fmt, raw, 0)[0]), True
            return 0, False
        self.skip_value(vtype, 0)
        return 0, False


def parse_gguf_buffer_header(data: bytes | bytearray | memoryview, file_size: int) -> dict:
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
    for _ in range(n_kv):
        key = r.read_str()
        vtype = r.u32()
        ival, is_int = r.read_int_or_skip(vtype)
        if r.pos > file_size:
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
    tensors = []
    for _ in range(n_tensors):
        name = r.read_str()
        ndims = r.u32()
        if ndims > JOIN_MAX_DIMS:
            raise ValueError(f"tensor rank exceeds maximum: {ndims}")
        dims = [r.u64() for _ in range(ndims)]
        ttype = r.u32()
        offset = r.u64()
        tbytes = calc_tensor_bytes(ttype, dims, name)
        tensors.append({
            "name": name,
            "dims": dims,
            "type": ttype,
            "offset": offset,
            "bytes": tbytes,
        })
    info_end = r.pos
    data_start = align_up(info_end, alignment)
    if file_size < data_start:
        if n_tensors > 0 or file_size < info_end:
            raise ValueError("shard is shorter than its own header")
        data_start = file_size
    block_bytes = file_size - data_start
    for t in tensors:
        if t["offset"] % alignment != 0:
            raise ValueError(f"tensor {t['name']} offset {t['offset']} is not aligned to {alignment}")
        if t["offset"] + t["bytes"] > block_bytes:
            raise ValueError(f"tensor {t['name']} runs past end of shard")
    return {
        "version": version,
        "alignment": alignment,
        "split_no": split_no,
        "split_count": split_count,
        "split_tensors": split_tensors,
        "tensors": tensors,
        "info_end": info_end,
        "data_start": data_start,
        "size": file_size,
        "block_bytes": block_bytes,
    }


def fetch_donor_shard_header(
    url: str,
    probe_bytes: int = DEFAULT_HEADER_PROBE_BYTES,
    token: str | None = None,
    timeout: int = DEFAULT_HTTP_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict:
    cur_probe = probe_bytes
    for _ in range(6):
        data, total_size = fetch_range_prefix(
            url,
            probe_bytes=cur_probe,
            token=token,
            timeout=timeout,
            max_retries=max_retries,
        )
        try:
            return parse_gguf_buffer_header(data, total_size)
        except IncompleteGGUFHeader:
            if len(data) >= total_size or cur_probe >= MAX_GGUF_HEADER_BYTES:
                break
            cur_probe = min(cur_probe * 4, MAX_GGUF_HEADER_BYTES)
    raise ValueError(f"{url}: could not read complete GGUF header within {cur_probe} bytes")


def read_gguf_file(path: Path) -> dict:
    p = Path(path)
    size = p.stat().st_size
    with open(p, "rb") as f:
        r = gguf_header.Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{p}: not a GGUF file")
        version = r.u("I")
        n_tensors = r.u("Q")
        n_kv = r.u("Q")
        alignment = 32
        kvs = []
        kv_meta: dict[str, object] = {}
        for _ in range(n_kv):
            start = f.tell()
            key = r.string()
            vtype = r.u("I")
            if vtype == GGUF_STRING:
                val = r.string()
                kv_meta[key] = val
            elif vtype == GGUF_ARRAY:
                etype = r.u("I")
                count = r.u("Q")
                if etype in gguf_header.GGUF_TYPE_SIZE:
                    f.seek(count * gguf_header.GGUF_TYPE_SIZE[etype], 1)
                else:
                    for _ in range(count):
                        r.skip_value(etype)
                val = None
                kv_meta[key] = {"array_type": etype, "len": count}
            else:
                val = r.value(vtype)
                kv_meta[key] = val
            end = f.tell()
            f.seek(start)
            raw = f.read(end - start)
            kvs.append((key, vtype, val, raw))
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = int(val)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            ndims = r.u("I")
            dims = [r.u("Q") for _ in range(ndims)]
            ttype = r.u("I")
            off = r.u("Q")
            tbytes = calc_tensor_bytes(ttype, dims, name)
            tensors.append({
                "name": name,
                "dims": dims,
                "type": ttype,
                "offset": off,
                "bytes": tbytes,
            })
        info_end = f.tell()
    data_start = align_up(info_end, alignment)
    if size < data_start:
        if tensors or size < info_end:
            raise ValueError(f"{p}: shorter than its own header")
        data_start = size
    block_bytes = size - data_start
    for t in tensors:
        if t["offset"] % alignment != 0:
            raise ValueError(f"{p}: tensor {t['name']} offset {t['offset']} off alignment {alignment}")
        if t["offset"] + t["bytes"] > block_bytes:
            raise ValueError(f"{p}: tensor {t['name']} runs past end of file")
    return {
        "path": str(p),
        "version": version,
        "alignment": alignment,
        "kvs": kvs,
        "kv_meta": kv_meta,
        "tensors": tensors,
        "info_end": info_end,
        "data_start": data_start,
        "size": size,
        "block_bytes": block_bytes,
    }


def _require_int_kv(kv_meta: dict, key: str) -> int:
    val = kv_meta.get(key)
    if not isinstance(val, int) or isinstance(val, bool) or val < 0:
        raise ValueError(f"missing or invalid integer KV {key!r}: {val!r}")
    return int(val)


def validate_ergo_base(base: dict, require_q8_dense: bool = True) -> dict:
    kv_meta = base["kv_meta"]
    arch = kv_meta.get("general.architecture")
    if arch != "ergo":
        raise ValueError(f"base GGUF architecture is {arch!r}, expected 'ergo'")

    calib = kv_meta.get("ergo.calibration.sha256")
    if not isinstance(calib, str) or not HEX64_RE.match(calib):
        raise ValueError(f"base GGUF missing valid 64-hex ergo.calibration.sha256: {calib!r}")
    preload = kv_meta.get("ergo.expert_preload_order")
    if not isinstance(preload, dict) or preload.get("len", 0) <= 0:
        raise ValueError("base GGUF missing non-empty array KV ergo.expert_preload_order")

    n_layers = _require_int_kv(kv_meta, "ergo.block_count")
    n_dense = _require_int_kv(kv_meta, "ergo.leading_dense_block_count")
    dim = _require_int_kv(kv_meta, "ergo.embedding_length")
    n_ff_dense = _require_int_kv(kv_meta, "ergo.feed_forward_length")
    n_ff_shared = _require_int_kv(kv_meta, "ergo.expert_shared_feed_forward_length")
    n_exp = _require_int_kv(kv_meta, "ergo.expert_count")
    n_ff_exp = _require_int_kv(kv_meta, "ergo.expert_feed_forward_length")
    n_head = _require_int_kv(kv_meta, "ergo.attention.head_count")
    n_head_kv = _require_int_kv(kv_meta, "ergo.attention.head_count_kv")
    head_dim = _require_int_kv(kv_meta, "ergo.attention.key_length")
    tokens_meta = kv_meta.get("tokenizer.ggml.tokens")
    if not isinstance(tokens_meta, dict) or tokens_meta.get("len", 0) <= 0:
        raise ValueError("base GGUF missing tokenizer.ggml.tokens array")
    vocab = int(tokens_meta["len"])

    if n_layers <= n_dense:
        raise ValueError(f"invalid layer counts: block_count={n_layers}, leading_dense={n_dense}")

    qkv_dim = (n_head + 2 * n_head_kv) * head_dim
    qd = n_head * head_dim
    dense_allowed = (QTYPE_Q8_0,) if require_q8_dense else (QTYPE_Q8_0, QTYPE_BF16)

    expected: dict[str, tuple[list[int], tuple[int, ...]]] = {
        "token_embd.weight": ([dim, vocab], (QTYPE_F32,)),
        "output_norm.weight": ([dim], (QTYPE_F32,)),
        "output.weight": ([dim, vocab], (QTYPE_BF16,)),
    }
    for il in range(n_layers):
        p = f"blk.{il}."
        for norm_name in (
            "attn_norm.weight",
            "post_attn_norm.weight",
            "attn_residual.weight",
            "ffn_norm.weight",
            "post_ffn_norm.weight",
            "ffn_residual.weight",
        ):
            expected[p + norm_name] = ([dim], (QTYPE_F32,))
        expected[p + "attn_q_norm.weight"] = ([head_dim], (QTYPE_F32,))
        expected[p + "attn_k_norm.weight"] = ([head_dim], (QTYPE_F32,))
        expected[p + "attn_qkv.weight"] = ([dim, qkv_dim], dense_allowed)
        expected[p + "attn_output.weight"] = ([qd, dim], dense_allowed)
        if il < n_dense:
            expected[p + "ffn_up.weight"] = ([dim, n_ff_dense], dense_allowed)
            expected[p + "ffn_down.weight"] = ([n_ff_dense, dim], dense_allowed)
        else:
            expected[p + "ffn_gate_inp.weight"] = ([dim, n_exp], (QTYPE_BF16,))
            expected[p + "exp_probs_b.weight"] = ([n_exp], (QTYPE_F32,))
            expected[p + "ffn_exp_norm.weight"] = ([dim, n_exp], (QTYPE_F32,))
            expected[p + "ffn_shexp_norm.weight"] = ([dim], (QTYPE_F32,))
            expected[p + "ffn_up_shexp.weight"] = ([dim, n_ff_shared], dense_allowed)
            expected[p + "ffn_down_shexp.weight"] = ([n_ff_shared, dim], dense_allowed)
            expected[p + "ffn_up_exps.weight"] = ([dim, n_ff_exp, n_exp], (QTYPE_IQ2_XXS,))
            expected[p + "ffn_down_exps.weight"] = ([n_ff_exp, dim, n_exp], (QTYPE_Q2_K, QTYPE_MXFP4))

    by_name = {}
    for t in base["tensors"]:
        if t["name"] in by_name:
            raise ValueError(f"base GGUF has duplicate tensor {t['name']}")
        by_name[t["name"]] = t

    missing = sorted(set(expected) - set(by_name))
    extra = sorted(set(by_name) - set(expected))
    if missing or extra:
        raise ValueError(
            f"base GGUF tensor inventory mismatch: missing={len(missing)} ({missing[:5]}), "
            f"extra={len(extra)} ({extra[:5]})"
        )

    for name, (want_dims, allowed_types) in expected.items():
        t = by_name[name]
        if t["dims"] != want_dims:
            raise ValueError(f"base tensor {name}: dims {t['dims']} != expected {want_dims}")
        if t["type"] not in allowed_types:
            raise ValueError(
                f"base tensor {name}: qtype {t['type']} not in allowed {allowed_types} "
                "(base must be Q8_0 dense + IQ2_XXS up experts)"
            )

    return {
        "n_layers": n_layers,
        "n_dense": n_dense,
        "dim": dim,
        "n_ff_dense": n_ff_dense,
        "n_ff_shared": n_ff_shared,
        "n_exp": n_exp,
        "n_ff_exp": n_ff_exp,
        "n_head": n_head,
        "n_head_kv": n_head_kv,
        "head_dim": head_dim,
        "vocab": vocab,
        "calibration_sha256": calib,
        "preload_order_len": int(preload["len"]),
    }


def normalize_base_kvs(kvs: list[tuple[str, int, object, bytes]], alignment: int) -> list[bytes]:
    out: list[bytes] = []
    saw_alignment = False
    for key, _vtype, val, raw in kvs:
        if key in SPLIT_KEYS:
            continue
        if key == "general.alignment":
            saw_alignment = True
            if isinstance(val, int) and int(val) == alignment:
                out.append(raw)
            else:
                out.append(kv_u32("general.alignment", alignment))
        else:
            out.append(raw)
    if not saw_alignment:
        out.append(kv_u32("general.alignment", alignment))
    return out


def shard_kv_records(
    base_kv_raws: list[bytes],
    split_no: int,
    split_count: int,
    total_tensors: int,
    alignment: int,
) -> list[bytes]:
    if split_no == 0:
        return [
            *base_kv_raws,
            kv_u32("split.no", 0),
            kv_u32("split.count", split_count),
            kv_u32("split.tensors.count", total_tensors),
        ]
    return [
        kv_u32("general.alignment", alignment),
        kv_u32("split.no", split_no),
        kv_u32("split.count", split_count),
    ]


def partition_ergo_tensors(
    tensors: list[dict],
    n_layers: int,
    n_dense: int,
    experts_per_shard: int,
) -> tuple[list[dict], list[tuple[list[int], list[dict]]]]:
    if experts_per_shard <= 0:
        raise ValueError(f"experts_per_shard must be positive: {experts_per_shard}")
    non_expert: list[dict] = []
    up_by_layer: dict[int, dict] = {}
    down_by_layer: dict[int, dict] = {}
    for t in tensors:
        m_up = MOE_UP_RE.match(t["name"])
        if m_up:
            il = int(m_up.group(1))
            if il in up_by_layer:
                raise ValueError(f"duplicate up expert tensor for layer {il}")
            up_by_layer[il] = t
            continue
        m_down = MOE_DOWN_RE.match(t["name"])
        if m_down:
            il = int(m_down.group(1))
            if il in down_by_layer:
                raise ValueError(f"duplicate down expert tensor for layer {il}")
            down_by_layer[il] = t
            continue
        non_expert.append(t)

    moe_layers = list(range(n_dense, n_layers))
    if sorted(up_by_layer) != moe_layers:
        raise ValueError(f"up expert layers {sorted(up_by_layer)} != expected {moe_layers}")
    if sorted(down_by_layer) != moe_layers:
        raise ValueError(f"down expert layers {sorted(down_by_layer)} != expected {moe_layers}")

    expert_shards: list[tuple[list[int], list[dict]]] = []
    for start in range(0, len(moe_layers), experts_per_shard):
        group_layers = moe_layers[start : start + experts_per_shard]
        group_tensors: list[dict] = []
        for il in group_layers:
            group_tensors.append(up_by_layer[il])
            group_tensors.append(down_by_layer[il])
        expert_shards.append((group_layers, group_tensors))
    return non_expert, expert_shards


def inspect_donor_shards(
    donor_base_url: str,
    donor_prefix: str,
    shard_start: int,
    shard_end: int,
    shard_count: int,
    meta: dict,
    probe_bytes: int = DEFAULT_HEADER_PROBE_BYTES,
    token: str | None = None,
    timeout: int = DEFAULT_HTTP_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> tuple[dict[int, dict], list[dict]]:
    if shard_start < 1 or shard_end < shard_start or shard_end > shard_count:
        raise ValueError(f"invalid donor shard range {shard_start}..{shard_end} of {shard_count}")
    n_dense = meta["n_dense"]
    n_layers = meta["n_layers"]
    want_dims = [meta["n_ff_exp"], meta["dim"], meta["n_exp"]]
    want_nbytes = calc_tensor_bytes(QTYPE_MXFP4, want_dims, "ffn_down_exps.weight")
    base_url = donor_base_url.rstrip("/")
    donor_downs: dict[int, dict] = {}
    shard_summaries: list[dict] = []

    for shard_no in range(shard_start, shard_end + 1):
        remote = f"{donor_prefix}-{shard_no:05d}-of-{shard_count:05d}.gguf"
        url = f"{base_url}/{urllib.parse.quote(remote, safe='/')}"
        hdr = fetch_donor_shard_header(
            url,
            probe_bytes=probe_bytes,
            token=token,
            timeout=timeout,
            max_retries=max_retries,
        )
        if hdr["split_no"] != shard_no - 1 or hdr["split_count"] != shard_count:
            raise ValueError(
                f"{remote}: split metadata says {hdr['split_no']} of {hdr['split_count']}, "
                f"expected {shard_no - 1} of {shard_count}"
            )
        found_layers: list[int] = []
        for t in hdr["tensors"]:
            m = MOE_DOWN_RE.match(t["name"])
            if not m:
                continue
            il = int(m.group(1))
            if not (n_dense <= il < n_layers):
                raise ValueError(f"{remote}: unexpected layer {il} in {t['name']}")
            if t["dims"] != want_dims:
                raise ValueError(f"{remote}: {t['name']} dims {t['dims']} != expected {want_dims}")
            if t["type"] != QTYPE_MXFP4:
                raise ValueError(f"{remote}: {t['name']} qtype {t['type']} != expected MXFP4 ({QTYPE_MXFP4})")
            if t["bytes"] != want_nbytes:
                raise ValueError(f"{remote}: {t['name']} bytes {t['bytes']} != expected {want_nbytes}")
            abs_off = hdr["data_start"] + t["offset"]
            if abs_off + t["bytes"] > hdr["size"]:
                raise ValueError(f"{remote}: {t['name']} exceeds shard size {hdr['size']}")
            if il in donor_downs:
                raise ValueError(f"duplicate donor {t['name']} in {remote} and {donor_downs[il]['remote']}")
            donor_downs[il] = {
                "layer": il,
                "name": t["name"],
                "remote": remote,
                "url": url,
                "remote_size": hdr["size"],
                "abs_offset": abs_off,
                "dims": list(t["dims"]),
                "type": QTYPE_MXFP4,
                "bytes": t["bytes"],
            }
            found_layers.append(il)
        shard_summaries.append({
            "shardNo": shard_no,
            "remote": remote,
            "size": hdr["size"],
            "dataStart": hdr["data_start"],
            "downLayers": found_layers,
        })

    want_layers = list(range(n_dense, n_layers))
    if sorted(donor_downs) != want_layers:
        missing = sorted(set(want_layers) - set(donor_downs))
        extra = sorted(set(donor_downs) - set(want_layers))
        raise ValueError(f"donor ffn_down_exps layer coverage mismatch: missing={missing}, extra={extra}")
    return donor_downs, shard_summaries


def build_mux_plan(
    base: dict,
    meta: dict,
    donor_downs: dict[int, dict],
    prefix: str = DEFAULT_PREFIX,
    experts_per_shard: int = DEFAULT_EXPERTS_PER_SHARD,
    alignment: int = ALIGNMENT,
) -> dict:
    base_kv_raws = normalize_base_kvs(base["kvs"], alignment)
    non_expert_base, expert_groups = partition_ergo_tensors(
        base["tensors"],
        meta["n_layers"],
        meta["n_dense"],
        experts_per_shard,
    )
    split_count = 1 + len(expert_groups)
    total_tensors = len(base["tensors"])

    shard_specs_raw: list[tuple[list[int], list[dict]]] = [([], [])]
    for t in non_expert_base:
        shard_specs_raw[0][1].append({
            "name": t["name"],
            "dims": list(t["dims"]),
            "type": int(t["type"]),
            "bytes": int(t["bytes"]),
            "source": "base",
            "base_offset": int(t["offset"]),
        })

    for group_layers, group_tensors in expert_groups:
        items: list[dict] = []
        for t in group_tensors:
            m_down = MOE_DOWN_RE.match(t["name"])
            if m_down:
                il = int(m_down.group(1))
                d = donor_downs[il]
                items.append({
                    "name": d["name"],
                    "dims": list(d["dims"]),
                    "type": QTYPE_MXFP4,
                    "bytes": int(d["bytes"]),
                    "source": "donor",
                    "donor_remote": d["remote"],
                    "donor_url": d["url"],
                    "donor_remote_size": int(d["remote_size"]),
                    "donor_abs_offset": int(d["abs_offset"]),
                })
            else:
                items.append({
                    "name": t["name"],
                    "dims": list(t["dims"]),
                    "type": int(t["type"]),
                    "bytes": int(t["bytes"]),
                    "source": "base",
                    "base_offset": int(t["offset"]),
                })
        shard_specs_raw.append((list(group_layers), items))

    shards = []
    joined_tensors = []
    joined_base = 0
    token_embd_bytes = 0
    donor_download_bytes = 0

    for split_no, (layers, items) in enumerate(shard_specs_raw):
        local_off = 0
        for item in items:
            item["local_offset"] = local_off
            local_off += align_up(item["bytes"], alignment)
            if item["name"] == "token_embd.weight":
                token_embd_bytes = item["bytes"]
            if item["source"] == "donor":
                donor_download_bytes += item["bytes"]
            joined_tensors.append({
                "name": item["name"],
                "dims": item["dims"],
                "type": item["type"],
                "offset": joined_base + item["local_offset"],
                "bytes": item["bytes"],
            })
        block_bytes = local_off
        kvs = shard_kv_records(base_kv_raws, split_no, split_count, total_tensors, alignment)
        hdr = build_gguf_header(base["version"], kvs, items, offset_key="local_offset")
        data_start = align_up(len(hdr), alignment)
        shard_size = data_start + block_bytes
        shards.append({
            "shard_no": split_no + 1,
            "split_no": split_no,
            "remote": f"{prefix}-{split_no + 1:05d}-of-{split_count:05d}.gguf",
            "layers": layers,
            "tensors": items,
            "tensor_count": len(items),
            "header": hdr,
            "header_len": len(hdr),
            "data_start": data_start,
            "block_bytes": block_bytes,
            "size": shard_size,
            "joined_base": joined_base,
        })
        joined_base = align_up(joined_base + block_bytes, alignment)

    joined_header = build_gguf_header(base["version"], base_kv_raws, joined_tensors, offset_key="offset")
    joined_data_start = align_up(len(joined_header), alignment)
    joined_bytes = joined_data_start + joined_base
    resident_bytes = joined_bytes - token_embd_bytes
    total_shards_bytes = sum(s["size"] for s in shards)
    max_shard_bytes = max(s["size"] for s in shards)
    join_gib = math.ceil(max_shard_bytes / (1024 ** 3))

    peak_delete_shards = 0
    prefix_blocks = 0
    for k, s in enumerate(shards):
        prefix_blocks += s["block_bytes"]
        remaining_shards = sum(x["size"] for x in shards[k:])
        peak_delete_shards = max(peak_delete_shards, joined_data_start + prefix_blocks + remaining_shards)

    return {
        "version": base["version"],
        "alignment": alignment,
        "prefix": prefix,
        "split_count": split_count,
        "experts_per_shard": experts_per_shard,
        "total_tensors": total_tensors,
        "base_kv_raws": base_kv_raws,
        "shards": shards,
        "total_shards_bytes": total_shards_bytes,
        "max_shard_bytes": max_shard_bytes,
        "donor_download_bytes": donor_download_bytes,
        "joined_header_len": len(joined_header),
        "joined_data_start": joined_data_start,
        "joined_bytes": joined_bytes,
        "token_embd_bytes": token_embd_bytes,
        "resident_bytes": resident_bytes,
        "resident_gib": resident_bytes / (1024 ** 3),
        "file_gib": joined_bytes / (1024 ** 3),
        "join_gib": join_gib,
        "peak_disk_delete_shards_bytes": peak_delete_shards,
    }


def verify_shard_file_header(
    path: Path,
    expected_version: int,
    expected_alignment: int,
    split_no: int,
    split_count: int,
    total_tensors: int,
    expected_tensors: list[dict],
    expected_data_start: int,
    expected_size: int,
) -> None:
    got = read_gguf_file(path)
    if got["size"] != expected_size:
        raise ValueError(f"{path}: size {got['size']} != expected {expected_size}")
    if got["version"] != expected_version or got["alignment"] != expected_alignment:
        raise ValueError(
            f"{path}: version/alignment ({got['version']}, {got['alignment']}) "
            f"!= expected ({expected_version}, {expected_alignment})"
        )
    if got["data_start"] != expected_data_start:
        raise ValueError(f"{path}: data_start {got['data_start']} != expected {expected_data_start}")
    if got["kv_meta"].get("split.no") != split_no or got["kv_meta"].get("split.count") != split_count:
        raise ValueError(
            f"{path}: split metadata ({got['kv_meta'].get('split.no')}, {got['kv_meta'].get('split.count')}) "
            f"!= expected ({split_no}, {split_count})"
        )
    if split_no == 0 and got["kv_meta"].get("split.tensors.count") != total_tensors:
        raise ValueError(
            f"{path}: split.tensors.count {got['kv_meta'].get('split.tensors.count')} != expected {total_tensors}"
        )
    if len(got["tensors"]) != len(expected_tensors):
        raise ValueError(f"{path}: {len(got['tensors'])} tensors != expected {len(expected_tensors)}")
    for a, b in zip(got["tensors"], expected_tensors):
        want_off = b.get("local_offset", b.get("offset"))
        if (a["name"], a["dims"], a["type"], a["offset"], a["bytes"]) != (
            b["name"], b["dims"], b["type"], want_off, b["bytes"]
        ):
            raise ValueError(f"{path}: tensor mismatch on {a['name']} vs {b['name']}")


def _shard_plan_signature(shard: dict, split_count: int) -> dict:
    return {
        "shardNo": shard["shard_no"],
        "splitNo": shard["split_no"],
        "splitCount": split_count,
        "remote": shard["remote"],
        "expectedSize": shard["size"],
        "dataStart": shard["data_start"],
        "blockBytes": shard["block_bytes"],
        "tensors": [
            [t["name"], t["dims"], t["type"], t["local_offset"], t["bytes"], t["source"]]
            for t in shard["tensors"]
        ],
    }


def _init_manifest_doc(
    plan: dict,
    base: dict,
    meta: dict,
    donor_info: dict,
    block_bytes: int,
    existing: dict | None = None,
) -> dict:
    doc = {
        "version": 1,
        "prefix": plan["prefix"],
        "alignment": plan["alignment"],
        "blockBytes": block_bytes,
        "splitCount": plan["split_count"],
        "expertsPerShard": plan["experts_per_shard"],
        "totalTensors": plan["total_tensors"],
        "base": {
            "filename": Path(base["path"]).name,
            "size": base["size"],
            "calibrationSha256": meta["calibration_sha256"],
        },
        "donor": donor_info,
        "layout": {
            "joinedBytes": plan["joined_bytes"],
            "joinedDataStart": plan["joined_data_start"],
            "tokenEmbdBytes": plan["token_embd_bytes"],
            "residentBytes": plan["resident_bytes"],
            "residentGib": round(plan["resident_gib"], 6),
            "fileGib": round(plan["file_gib"], 6),
            "joinGib": plan["join_gib"],
            "peakDiskDeleteShardsBytes": plan["peak_disk_delete_shards_bytes"],
        },
        "joinedBytes": plan["joined_bytes"],
        "shards": [],
        "joined": None,
    }
    if existing:
        if (
            existing.get("prefix") != doc["prefix"]
            or existing.get("alignment") != doc["alignment"]
            or existing.get("blockBytes") != doc["blockBytes"]
            or existing.get("splitCount") != doc["splitCount"]
            or existing.get("totalTensors") != doc["totalTensors"]
            or existing.get("joinedBytes") != doc["joinedBytes"]
        ):
            raise ValueError("existing shards-manifest.json does not match current mux plan")
        doc["shards"] = list(existing.get("shards") or [])
        doc["joined"] = existing.get("joined")
    return doc


def _upsert_manifest_shard(doc: dict, entry: dict) -> None:
    by_no = {int(s["shardNo"]): s for s in doc.get("shards") or []}
    by_no[int(entry["shardNo"])] = entry
    doc["shards"] = [by_no[k] for k in sorted(by_no)]


def _copy_base_tensor(base_fp, base_abs_offset: int, out_fp, out_abs_offset: int, nbytes: int) -> None:
    base_fp.seek(base_abs_offset)
    out_fp.seek(out_abs_offset)
    rem = nbytes
    while rem > 0:
        chunk = base_fp.read(min(COPY_CHUNK, rem))
        if not chunk:
            raise EOFError("base GGUF ended early while copying tensor")
        out_fp.write(chunk)
        rem -= len(chunk)


def print_dry_run_summary(plan: dict, meta: dict, donor_summaries: list[dict], as_json: bool = False) -> None:
    payload = {
        "prefix": plan["prefix"],
        "alignment": plan["alignment"],
        "splitCount": plan["split_count"],
        "expertsPerShard": plan["experts_per_shard"],
        "totalTensors": plan["total_tensors"],
        "calibrationSha256": meta["calibration_sha256"],
        "donorShardsInspected": len(donor_summaries),
        "donorDownloadBytes": plan["donor_download_bytes"],
        "donorDownloadGib": round(plan["donor_download_bytes"] / (1024 ** 3), 6),
        "totalShardsBytes": plan["total_shards_bytes"],
        "joinedHeaderLen": plan["joined_header_len"],
        "joinedDataStart": plan["joined_data_start"],
        "joinedBytes": plan["joined_bytes"],
        "tokenEmbdBytes": plan["token_embd_bytes"],
        "residentBytes": plan["resident_bytes"],
        "resident_gib": round(plan["resident_gib"], 2),
        "file_gib": round(plan["file_gib"], 2),
        "join_gib": plan["join_gib"],
        "residentGibExact": round(plan["resident_gib"], 6),
        "fileGibExact": round(plan["file_gib"], 6),
        "peakDiskDeleteShardsBytes": plan["peak_disk_delete_shards_bytes"],
        "peakDiskDeleteShardsGib": round(plan["peak_disk_delete_shards_bytes"] / (1024 ** 3), 6),
        "shards": [
            {
                "shardNo": s["shard_no"],
                "splitNo": s["split_no"],
                "remote": s["remote"],
                "tensorCount": s["tensor_count"],
                "layers": s["layers"],
                "headerLen": s["header_len"],
                "dataStart": s["data_start"],
                "blockBytes": s["block_bytes"],
                "size": s["size"],
                "sizeGib": round(s["size"] / (1024 ** 3), 6),
            }
            for s in plan["shards"]
        ],
    }
    if as_json:
        print(json.dumps(payload, indent=2), flush=True)
        return
    print(
        f"Dry-run OK: {plan['prefix']} ({plan['split_count']} shards, {plan['total_tensors']} tensors, "
        f"alignment={plan['alignment']})",
        flush=True,
    )
    print(f"  calibration.sha256: {meta['calibration_sha256']}", flush=True)
    print(
        f"  donor headers checked: {len(donor_summaries)} shards, "
        f"donor MXFP4 download: {plan['donor_download_bytes']} bytes ({plan['donor_download_bytes'] / 1024**3:.2f} GiB)",
        flush=True,
    )
    for s in plan["shards"]:
        layer_desc = "non-expert" if not s["layers"] else f"layers {s['layers'][0]}..{s['layers'][-1]}"
        print(
            f"  shard {s['shard_no']:2d}/{plan['split_count']:2d}  {s['remote']:46s}  "
            f"{s['size']:13d} B  ({s['size'] / 1024**3:6.2f} GiB, {s['tensor_count']:4d} tensors, {layer_desc})",
            flush=True,
        )
    print(
        f"  total shards bytes:  {plan['total_shards_bytes']} ({plan['total_shards_bytes'] / 1024**3:.2f} GiB)",
        flush=True,
    )
    print(
        f"  joinedBytes:         {plan['joined_bytes']} (data_start={plan['joined_data_start']})",
        flush=True,
    )
    print(
        f"  resident_gib={plan['resident_gib']:.2f}  file_gib={plan['file_gib']:.2f}  join_gib={plan['join_gib']}",
        flush=True,
    )
    print(
        f"  peak disk (--delete-shards): {plan['peak_disk_delete_shards_bytes']} B "
        f"({plan['peak_disk_delete_shards_bytes'] / 1024**3:.2f} GiB)",
        flush=True,
    )


def run_record_joined(joined_path: Path, manifest_path: Path, block_bytes: int | None = None) -> dict:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    eff_block_bytes = int(block_bytes if block_bytes is not None else doc["blockBytes"])
    got = read_gguf_file(joined_path)
    for key in SPLIT_KEYS:
        if key in got["kv_meta"]:
            raise ValueError(f"{joined_path}: unexpected split key {key}")
    expected_bytes = int(doc["joinedBytes"])
    if got["size"] != expected_bytes:
        raise ValueError(f"{joined_path}: size {got['size']} != manifest joinedBytes {expected_bytes}")
    if len(got["tensors"]) != int(doc["totalTensors"]):
        raise ValueError(f"{joined_path}: {len(got['tensors'])} tensors != manifest {doc['totalTensors']}")
    total, sha256, blocks = hash_file_blocks(joined_path, eff_block_bytes)
    if total != expected_bytes:
        raise ValueError(f"{joined_path}: hashed {total} bytes != expected {expected_bytes}")
    doc["joinedBytes"] = total
    doc["joined"] = {
        "filename": joined_path.name,
        "size": total,
        "sha256": sha256,
        "blocks": blocks,
    }
    atomic_write_json(manifest_path, doc)
    print(
        f"recorded joined {joined_path.name}: {total} bytes ({total / 1024**3:.2f} GiB), "
        f"sha256={sha256}, blocks={len(blocks)}",
        flush=True,
    )
    return doc


def run_mux(args: argparse.Namespace) -> dict:
    base_path = Path(args.base).expanduser().resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"base GGUF not found: {base_path}")
    base = read_gguf_file(base_path)
    meta = validate_ergo_base(base, require_q8_dense=True)

    donor_base_url = args.donor_base_url or default_donor_base_url(
        repo=args.donor_repo,
        revision=args.donor_revision,
        hf_base_url=args.hf_base_url,
    )
    token = resolve_hf_token(args.token)
    donor_downs, donor_summaries = inspect_donor_shards(
        donor_base_url=donor_base_url,
        donor_prefix=args.donor_prefix,
        shard_start=args.donor_shard_start,
        shard_end=args.donor_shard_end,
        shard_count=args.donor_shard_count,
        meta=meta,
        probe_bytes=args.header_probe_bytes,
        token=token,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )
    plan = build_mux_plan(
        base=base,
        meta=meta,
        donor_downs=donor_downs,
        prefix=args.prefix,
        experts_per_shard=args.experts_per_shard,
        alignment=args.alignment,
    )

    if args.dry_run:
        print_dry_run_summary(plan, meta, donor_summaries, as_json=args.json)
        return plan

    if not args.out_dir:
        raise ValueError("--out-dir is required unless --dry-run or --emit-shard is used")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else (out_dir / "shards-manifest.json")

    existing_manifest = None
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    donor_info = {
        "repo": args.donor_repo,
        "revision": args.donor_revision,
        "prefix": args.donor_prefix,
        "shardStart": args.donor_shard_start,
        "shardEnd": args.donor_shard_end,
        "shardCount": args.donor_shard_count,
        "downloadBytes": plan["donor_download_bytes"],
    }
    doc = _init_manifest_doc(plan, base, meta, donor_info, args.block_bytes, existing=existing_manifest)
    existing_by_no = {int(s["shardNo"]): s for s in doc.get("shards") or []}

    remaining_bytes = 0
    for s in plan["shards"]:
        final_path = out_dir / s["remote"]
        partial_path = out_dir / (s["remote"] + ".partial")
        if final_path.is_file():
            if final_path.stat().st_size != s["size"]:
                raise ValueError(
                    f"{final_path}: existing size {final_path.stat().st_size} != expected {s['size']}; move it aside"
                )
            continue
        written_so_far = partial_path.stat().st_size if partial_path.is_file() else 0
        remaining_bytes += max(0, s["size"] - written_so_far)

    extra_join_need = 0
    if args.join:
        join_path = Path(args.join).expanduser().resolve()
        if join_path.exists():
            raise ValueError(f"{join_path} already exists; move it aside first")
        extra_join_need = plan["max_shard_bytes"] if args.delete_shards else plan["joined_bytes"]

    headroom = 0 if args.skip_space_check else (1 << 30)
    if not args.skip_space_check:
        free_bytes = shutil.disk_usage(out_dir).free
        need_bytes = remaining_bytes + extra_join_need + headroom
        if free_bytes < need_bytes:
            raise OSError(
                f"not enough free space in {out_dir}: {free_bytes / 1024**3:.2f} GiB free, "
                f"need {need_bytes / 1024**3:.2f} GiB"
            )

    atomic_write_json(manifest_path, doc)
    checkpoint_bytes = args.checkpoint_mib * 1024 * 1024

    with open(base_path, "rb") as base_fp:
        for s in plan["shards"]:
            final_path = out_dir / s["remote"]
            partial_path = out_dir / (s["remote"] + ".partial")
            sidecar_path = out_dir / (s["remote"] + ".partial.json")
            sig = _shard_plan_signature(s, plan["split_count"])

            if final_path.is_file():
                rec = existing_by_no.get(s["shard_no"])
                if (
                    rec is not None
                    and rec.get("remote") == s["remote"]
                    and rec.get("size") == s["size"]
                    and isinstance(rec.get("sha256"), str)
                    and HEX64_RE.match(rec["sha256"])
                    and isinstance(rec.get("blocks"), list)
                    and len(rec["blocks"]) > 0
                ):
                    print(
                        f"skipping complete shard {s['shard_no']}/{plan['split_count']}: {s['remote']}",
                        flush=True,
                    )
                    continue
                verify_shard_file_header(
                    final_path,
                    plan["version"],
                    plan["alignment"],
                    s["split_no"],
                    plan["split_count"],
                    plan["total_tensors"],
                    s["tensors"],
                    s["data_start"],
                    s["size"],
                )
                sz, sha, blks = hash_file_blocks(final_path, args.block_bytes)
                entry = {
                    "shardNo": s["shard_no"],
                    "splitNo": s["split_no"],
                    "remote": s["remote"],
                    "size": sz,
                    "dataStart": s["data_start"],
                    "blockBytes": s["block_bytes"],
                    "tensorCount": s["tensor_count"],
                    "layers": s["layers"],
                    "sha256": sha,
                    "blocks": blks,
                }
                _upsert_manifest_shard(doc, entry)
                atomic_write_json(manifest_path, doc)
                print(
                    f"recorded existing shard {s['shard_no']}/{plan['split_count']}: {s['remote']} sha256={sha}",
                    flush=True,
                )
                continue

            if sidecar_path.is_file():
                state = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if state.get("plan") != sig:
                    raise ValueError(f"{sidecar_path}: resume plan does not match current mux plan; move aside")
                if not partial_path.is_file():
                    raise ValueError(f"{sidecar_path} exists without {partial_path}; remove sidecar to start over")
                done_tensors = int(state.get("doneTensors", 0))
                done_in_tensor = int(state.get("doneBytesInTensor", 0))
                if done_tensors < 0 or done_tensors > len(s["tensors"]):
                    raise ValueError(f"{sidecar_path}: invalid doneTensors {done_tensors}")
                if done_tensors == len(s["tensors"]):
                    if done_in_tensor != 0:
                        raise ValueError(f"{sidecar_path}: non-zero doneBytesInTensor at end of shard")
                    committed_pos = s["size"]
                else:
                    cur_t = s["tensors"][done_tensors]
                    if done_in_tensor < 0 or done_in_tensor > cur_t["bytes"]:
                        raise ValueError(f"{sidecar_path}: invalid doneBytesInTensor {done_in_tensor}")
                    committed_pos = s["data_start"] + cur_t["local_offset"] + done_in_tensor
                psize = partial_path.stat().st_size
                if psize < committed_pos:
                    raise ValueError(
                        f"{partial_path}: size {psize} < committed checkpoint {committed_pos}; move aside"
                    )
                if psize > committed_pos:
                    with open(partial_path, "r+b") as tf:
                        tf.truncate(committed_pos)
                        tf.flush()
                        full_sync(tf.fileno())
                print(
                    f"resuming shard {s['shard_no']}/{plan['split_count']}: {s['remote']} "
                    f"at tensor {done_tensors}/{len(s['tensors'])} (+{done_in_tensor} B)",
                    flush=True,
                )
                fp_mode = "r+b"
            else:
                if partial_path.exists():
                    partial_path.unlink()
                done_tensors = 0
                done_in_tensor = 0
                with open(partial_path, "wb") as init_fp:
                    init_fp.write(s["header"])
                    write_zeros(init_fp, s["data_start"] - len(s["header"]))
                    init_fp.flush()
                    full_sync(init_fp.fileno())
                state = {"plan": sig, "doneTensors": 0, "doneBytesInTensor": 0}
                atomic_write_json(sidecar_path, state)
                print(
                    f"building shard {s['shard_no']}/{plan['split_count']}: {s['remote']} "
                    f"({s['size'] / 1024**3:.2f} GiB, {s['tensor_count']} tensors)",
                    flush=True,
                )
                fp_mode = "r+b"

            with open(partial_path, fp_mode) as out_fp:
                bytes_since_ckpt = 0
                for ti in range(done_tensors, len(s["tensors"])):
                    t = s["tensors"][ti]
                    start_in_t = done_in_tensor if ti == done_tensors else 0
                    out_tensor_base = s["data_start"] + t["local_offset"]
                    if t["source"] == "base":
                        if start_in_t < t["bytes"]:
                            _copy_base_tensor(
                                base_fp,
                                base["data_start"] + t["base_offset"] + start_in_t,
                                out_fp,
                                out_tensor_base + start_in_t,
                                t["bytes"] - start_in_t,
                            )
                            bytes_since_ckpt += t["bytes"] - start_in_t
                    else:
                        def _on_ckpt(written_bytes: int, _ti: int = ti) -> None:
                            state["doneTensors"] = _ti
                            state["doneBytesInTensor"] = written_bytes
                            atomic_write_json(sidecar_path, state)

                        stream_range_to_file(
                            url=t["donor_url"],
                            remote_start=t["donor_abs_offset"],
                            nbytes=t["bytes"],
                            expected_remote_size=t["donor_remote_size"],
                            out_fp=out_fp,
                            out_file_offset=out_tensor_base,
                            already_written=start_in_t,
                            token=token,
                            timeout=args.timeout,
                            max_retries=args.max_retries,
                            checkpoint_bytes=checkpoint_bytes,
                            on_checkpoint=_on_ckpt,
                        )
                        bytes_since_ckpt = 0
                    pad = align_up(t["bytes"], plan["alignment"]) - t["bytes"]
                    if pad:
                        out_fp.seek(out_tensor_base + t["bytes"])
                        write_zeros(out_fp, pad)
                        bytes_since_ckpt += pad
                    is_last = ti == len(s["tensors"]) - 1
                    if t["source"] == "donor" or is_last or (checkpoint_bytes > 0 and bytes_since_ckpt >= checkpoint_bytes):
                        out_fp.flush()
                        full_sync(out_fp.fileno())
                        state["doneTensors"] = ti + 1
                        state["doneBytesInTensor"] = 0
                        atomic_write_json(sidecar_path, state)
                        bytes_since_ckpt = 0

            verify_shard_file_header(
                partial_path,
                plan["version"],
                plan["alignment"],
                s["split_no"],
                plan["split_count"],
                plan["total_tensors"],
                s["tensors"],
                s["data_start"],
                s["size"],
            )
            sz, sha, blks = hash_file_blocks(partial_path, args.block_bytes)
            if sz != s["size"]:
                raise ValueError(f"{partial_path}: hashed {sz} bytes != expected {s['size']}")
            os.replace(partial_path, final_path)
            sync_folder_of(final_path)
            if sidecar_path.exists():
                sidecar_path.unlink()
            entry = {
                "shardNo": s["shard_no"],
                "splitNo": s["split_no"],
                "remote": s["remote"],
                "size": sz,
                "dataStart": s["data_start"],
                "blockBytes": s["block_bytes"],
                "tensorCount": s["tensor_count"],
                "layers": s["layers"],
                "sha256": sha,
                "blocks": blks,
            }
            _upsert_manifest_shard(doc, entry)
            atomic_write_json(manifest_path, doc)
            print(
                f"completed shard {s['shard_no']}/{plan['split_count']}: {s['remote']} "
                f"({sz} B, sha256={sha}, blocks={len(blks)})",
                flush=True,
            )

    if args.join:
        join_path = Path(args.join).expanduser().resolve()
        first_shard = out_dir / plan["shards"][0]["remote"]
        cmd = [sys.executable, str(TOOLS_DIR / "gguf_join_split.py"), str(first_shard), str(join_path)]
        if args.delete_shards:
            cmd.append("--delete-shards")
        subprocess.run(cmd, check=True)
        doc = run_record_joined(join_path, manifest_path, block_bytes=args.block_bytes)

    return doc


def run_emit_shard(args: argparse.Namespace) -> dict:
    if not args.joined or not args.out or not args.manifest:
        raise ValueError("--emit-shard requires --joined, --out, and --manifest")
    shard_no = int(args.emit_shard)
    joined_path = Path(args.joined).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()

    if not joined_path.is_file():
        raise FileNotFoundError(f"joined GGUF not found: {joined_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    if out_path.exists() and not args.force:
        raise ValueError(f"{out_path} already exists; move it aside or pass --force")

    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_count = int(doc["splitCount"])
    if shard_no < 1 or shard_no > split_count:
        raise ValueError(f"--emit-shard {shard_no} out of range 1..{split_count}")

    shard_entry = next((s for s in doc.get("shards") or [] if int(s["shardNo"]) == shard_no), None)
    if shard_entry is None:
        raise ValueError(f"shard {shard_no} not found in {manifest_path}")
    want_size = int(shard_entry["size"])
    want_sha = str(shard_entry["sha256"])
    want_blocks = list(shard_entry["blocks"])
    if not HEX64_RE.match(want_sha) or not want_blocks:
        raise ValueError(f"manifest shard {shard_no} is missing valid sha256 or blocks")

    alignment = int(doc["alignment"])
    experts_per_shard = int(doc["expertsPerShard"])
    block_bytes = int(doc["blockBytes"])
    split_no = shard_no - 1
    if int(shard_entry["splitNo"]) != split_no:
        raise ValueError(f"manifest shard {shard_no} splitNo {shard_entry['splitNo']} != {split_no}")

    joined = read_gguf_file(joined_path)
    for key in SPLIT_KEYS:
        if key in joined["kv_meta"]:
            raise ValueError(f"{joined_path}: unexpected split key {key}")
    if joined["alignment"] != alignment:
        raise ValueError(f"{joined_path}: alignment {joined['alignment']} != manifest {alignment}")
    if len(joined["tensors"]) != int(doc["totalTensors"]):
        raise ValueError(f"{joined_path}: {len(joined['tensors'])} tensors != manifest {doc['totalTensors']}")
    if doc.get("joinedBytes") is not None and joined["size"] != int(doc["joinedBytes"]):
        raise ValueError(f"{joined_path}: size {joined['size']} != manifest joinedBytes {doc['joinedBytes']}")

    meta = validate_ergo_base(joined, require_q8_dense=True)
    non_expert, expert_groups = partition_ergo_tensors(
        joined["tensors"],
        meta["n_layers"],
        meta["n_dense"],
        experts_per_shard,
    )
    if 1 + len(expert_groups) != split_count:
        raise ValueError(f"partition produced {1 + len(expert_groups)} shards != manifest {split_count}")

    if split_no == 0:
        selected = non_expert
        selected_layers: list[int] = []
    else:
        selected_layers, selected = expert_groups[split_no - 1]
    if len(selected) != int(shard_entry["tensorCount"]):
        raise ValueError(
            f"shard {shard_no} tensor count {len(selected)} != manifest {shard_entry['tensorCount']}"
        )
    if list(shard_entry.get("layers", [])) != selected_layers:
        raise ValueError(
            f"shard {shard_no} layers {selected_layers} != manifest {shard_entry.get('layers')}"
        )

    emit_tensors: list[dict] = []
    local_off = 0
    for t in selected:
        emit_tensors.append({
            "name": t["name"],
            "dims": list(t["dims"]),
            "type": int(t["type"]),
            "bytes": int(t["bytes"]),
            "joined_offset": int(t["offset"]),
            "local_offset": local_off,
        })
        local_off += align_up(t["bytes"], alignment)
    block_data_bytes = local_off

    base_kv_raws = normalize_base_kvs(joined["kvs"], alignment)
    kvs = shard_kv_records(base_kv_raws, split_no, split_count, len(joined["tensors"]), alignment)
    header = build_gguf_header(joined["version"], kvs, emit_tensors, offset_key="local_offset")
    data_start = align_up(len(header), alignment)
    planned_size = data_start + block_data_bytes
    if data_start != int(shard_entry["dataStart"]) or planned_size != want_size:
        raise ValueError(
            f"reconstructed shard {shard_no} layout (data_start={data_start}, size={planned_size}) "
            f"!= manifest (data_start={shard_entry['dataStart']}, size={want_size})"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.skip_space_check:
        free_bytes = shutil.disk_usage(out_path.parent).free
        need_bytes = want_size + (1 << 30)
        if free_bytes < need_bytes:
            raise OSError(
                f"not enough free space in {out_path.parent}: {free_bytes / 1024**3:.2f} GiB free, "
                f"need {need_bytes / 1024**3:.2f} GiB"
            )

    partial_path = out_path.with_name(out_path.name + ".partial")
    hasher = StreamingBlockHasher(block_bytes)
    try:
        with open(joined_path, "rb") as jfp, open(partial_path, "wb") as ofp:
            ofp.write(header)
            hasher.update(header)
            write_zeros(ofp, data_start - len(header), hasher=hasher)
            for t in emit_tensors:
                jfp.seek(joined["data_start"] + t["joined_offset"])
                rem = t["bytes"]
                while rem > 0:
                    chunk = jfp.read(min(COPY_CHUNK, rem))
                    if not chunk:
                        raise EOFError(f"{joined_path}: ended early while reading {t['name']}")
                    ofp.write(chunk)
                    hasher.update(chunk)
                    rem -= len(chunk)
                pad = align_up(t["bytes"], alignment) - t["bytes"]
                write_zeros(ofp, pad, hasher=hasher)
            ofp.flush()
            full_sync(ofp.fileno())

        got_size, got_sha, got_blocks = hasher.finish()
        verify_shard_file_header(
            partial_path,
            joined["version"],
            alignment,
            split_no,
            split_count,
            len(joined["tensors"]),
            emit_tensors,
            data_start,
            want_size,
        )
        if got_size != want_size:
            raise ValueError(f"emitted shard {shard_no} size {got_size} != manifest {want_size}")
        if got_sha != want_sha:
            raise ValueError(f"emitted shard {shard_no} sha256 {got_sha} != manifest {want_sha}")
        if got_blocks != want_blocks:
            raise ValueError(f"emitted shard {shard_no} 1 GiB blocks mismatch against manifest")
        os.replace(partial_path, out_path)
        sync_folder_of(out_path)
    except BaseException:
        if partial_path.exists():
            try:
                partial_path.unlink()
            except OSError:
                pass
        raise

    print(
        f"emitted verified shard {shard_no}/{split_count}: {out_path} "
        f"({got_size} B, sha256={got_sha}, blocks={len(got_blocks)})",
        flush=True,
    )
    return {"shardNo": shard_no, "path": str(out_path), "size": got_size, "sha256": got_sha, "blocks": got_blocks}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build, verify, join, and deterministically re-emit 10-shard Amazon Ergo Fresh GGUF."
    )
    ap.add_argument("--base", default=str(Path("~/Models") / DEFAULT_BASE_FILENAME))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--prefix", default=DEFAULT_PREFIX)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--donor-repo", default=DEFAULT_DONOR_REPO)
    ap.add_argument("--donor-revision", default=DEFAULT_DONOR_REVISION)
    ap.add_argument("--hf-base-url", default=DEFAULT_HF_BASE_URL)
    ap.add_argument("--donor-base-url", default=None)
    ap.add_argument("--donor-prefix", default=DEFAULT_DONOR_PREFIX)
    ap.add_argument("--donor-shard-start", type=int, default=DEFAULT_DONOR_SHARD_START)
    ap.add_argument("--donor-shard-end", type=int, default=DEFAULT_DONOR_SHARD_END)
    ap.add_argument("--donor-shard-count", type=int, default=DEFAULT_DONOR_SHARD_COUNT)
    ap.add_argument("--experts-per-shard", type=int, default=DEFAULT_EXPERTS_PER_SHARD)
    ap.add_argument("--alignment", type=int, default=ALIGNMENT)
    ap.add_argument("--block-bytes", type=int, default=DEFAULT_BLOCK_BYTES)
    ap.add_argument("--header-probe-bytes", type=int, default=DEFAULT_HEADER_PROBE_BYTES)
    ap.add_argument("--checkpoint-mib", type=int, default=DEFAULT_CHECKPOINT_MIB)
    ap.add_argument("--token", default=None)
    ap.add_argument("--timeout", type=int, default=DEFAULT_HTTP_TIMEOUT)
    ap.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--join", default=None)
    ap.add_argument("--delete-shards", action="store_true")
    ap.add_argument("--record-joined", default=None)
    ap.add_argument("--emit-shard", type=int, default=None)
    ap.add_argument("--joined", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-space-check", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.delete_shards and not args.join:
        ap.error("--delete-shards requires --join")
    if args.emit_shard is not None:
        run_emit_shard(args)
        return 0
    if args.record_joined is not None:
        if not args.manifest:
            ap.error("--record-joined requires --manifest")
        raw_argv = argv if argv is not None else sys.argv[1:]
        has_block_bytes = any(a == "--block-bytes" or a.startswith("--block-bytes=") for a in raw_argv)
        run_record_joined(
            Path(args.record_joined).expanduser().resolve(),
            Path(args.manifest).expanduser().resolve(),
            block_bytes=args.block_bytes if has_block_bytes else None,
        )
        return 0
    run_mux(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
