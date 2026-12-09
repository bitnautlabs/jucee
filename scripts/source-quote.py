#!/usr/bin/env python3
"""source-quote.py KEY SOURCE "QUOTE" -- record a platform claim's source
only after reading it.

SOURCE is a page URL (developer.apple.com/documentation pages are read
through Apple's own data endpoint, a PDF through PDFKit, anything else as
text with its tags stripped) or man:PAGE(SECTION). The page is fetched now,
its text normalized (whitespace collapsed, curly quotes straightened), and
QUOTE must appear in it verbatim; a quote of more than 15 words is refused
(a citation, not a copy). On success the entry is appended to
docs/SOURCES.md under KEY with the page's title, the URL, the date read and
a hash of the text read; a commit cites it as "Source: KEY"
(scripts/citation-guard.sh). Nothing is written when the quote is not on
the page: an unread page has no entry (CONTRIBUTING.md, "Read primary docs,
measure, then code platform behavior.")."""
import datetime, hashlib, html, json, os, re, subprocess, sys, tempfile, urllib.request

def norm(t):
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace(" ", " ").replace("‑", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", t).strip()

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "jucee-source-quote/1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(), r.headers.get("Content-Type", "")

def apple_doc(url):
    m = re.match(r"https?://developer\.apple\.com/documentation/(.+?)/?(?:[?#].*)?$", url)
    data, _ = fetch(f"https://developer.apple.com/tutorials/data/documentation/{m.group(1).lower()}.json")
    d = json.loads(data)
    refs = d.get("references", {})
    out = []
    def walk(x):
        if isinstance(x, dict):
            t = x.get("type")
            if t in ("text", "codeVoice") and isinstance(x.get("text", x.get("code")), str):
                out.append(x.get("text", x.get("code")))
            elif t == "reference" and x.get("identifier") in refs:
                out.append(refs[x["identifier"]].get("title", ""))
            for k, v in x.items():
                if k not in ("references",): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(d.get("abstract", [])); out.append("\n")
    walk(d.get("primaryContentSections", [])); out.append("\n")
    for sec in d.get("topicSections", []) + d.get("seeAlsoSections", []):
        for ident in sec.get("identifiers", []):
            ref = refs.get(ident, {})
            out.append(ref.get("title", "")); walk(ref.get("abstract", []))
    title = d.get("metadata", {}).get("title", url)
    return title, " ".join(out)

def pdf_text(data):
    with tempfile.TemporaryDirectory() as td:
        pdf = os.path.join(td, "doc.pdf"); open(pdf, "wb").write(data)
        sw = os.path.join(td, "t.swift")
        open(sw, "w").write('import PDFKit\nlet d = PDFDocument(url: URL(fileURLWithPath: CommandLine.arguments[1]))!\nprint(d.string ?? "")\n')
        return subprocess.run(["xcrun", "swift", sw, pdf], capture_output=True, text=True, check=True).stdout

def read_source(src):
    m = re.match(r"man:([\w.+-]+)\((\w+)\)$", src)
    if m:
        page = subprocess.run(["man", "-P", "cat", m.group(2), m.group(1)], capture_output=True, text=True, check=True).stdout
        page = subprocess.run(["col", "-b"], input=page, capture_output=True, text=True).stdout
        return f"{m.group(1)}({m.group(2)})", page
    if re.match(r"https?://developer\.apple\.com/documentation/", src):
        return apple_doc(src)
    data, ctype = fetch(src)
    if "pdf" in ctype or src.lower().endswith(".pdf"):
        return os.path.basename(src), pdf_text(data)
    text = data.decode("utf-8", errors="replace")
    tm = re.search(r"<title>(.*?)</title>", text, re.S | re.I)
    title = html.unescape(tm.group(1)).strip() if tm else src
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", text, flags=re.S | re.I)
    return title, html.unescape(re.sub(r"<[^>]+>", " ", text))

def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    key, src, quote = sys.argv[1], sys.argv[2], norm(sys.argv[3])
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", key):
        sys.exit("source-quote: KEY is lower-case words joined by hyphens, e.g. mtl-hazard-tracking-default")
    if len(quote.split()) > 15:
        sys.exit(f"source-quote: the quote is {len(quote.split())} words; a citation quotes 15 at most")
    title, text = read_source(src)
    body = norm(text)
    if quote not in body:
        sys.exit(f"source-quote: the quote is not on the page read ({title}, {len(body)} characters); nothing written")
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
    ledger = os.path.join(root, "docs", "SOURCES.md")
    if not os.path.exists(ledger):
        open(ledger, "w").write(
            "# Sources read\n\n"
            "Every platform claim this project's code or commits make is cited from a\n"
            "page someone fetched and read: `scripts/source-quote.py` fetches it, finds\n"
            "the quote on it, and writes the entry; a commit cites it as `Source: key`,\n"
            "and `scripts/citation-guard.sh` refuses a citation that is not here\n"
            "(CONTRIBUTING.md, \"Read primary docs, measure, then code platform behavior.\").\n")
    digest = hashlib.sha256(body.encode()).hexdigest()[:16]
    day = datetime.date.today().isoformat()
    existing = open(ledger).read()
    entry = f'- "{quote}" -- read {day}, text {digest}\n'
    quote_prefix = f'- "{quote}" -- '
    for sec in existing.split("\n## ")[1:]:
        hdr, _, rest = sec.partition("\n")
        cur_key = hdr.strip()
        if cur_key == key:
            continue
        first_line = rest.splitlines()[0] if rest.splitlines() else ""
        if f" -- {src}" in first_line and quote_prefix in rest:
            sys.exit(f"source-quote: identical URL and quote already recorded under `## {cur_key}` -- cite `Source: {cur_key}`")
    if f"\n## {key}\n" in existing:
        parts = existing.split(f"\n## {key}\n", 1)
        head, rest = parts[0], parts[1]
        nxt = rest.find("\n## ")
        block, tail = (rest, "") if nxt < 0 else (rest[:nxt + 1], rest[nxt + 1:])
        if entry.split(" -- ")[0] in block:
            print(f"source-quote: {key} already holds that quote"); return
        new = head + f"\n## {key}\n" + block.rstrip("\n") + "\n" + entry + ("\n" + tail if tail else "")
        open(ledger, "w").write(new)
    else:
        with open(ledger, "a") as f:
            f.write(f"\n## {key}\n{title} -- {src}\n{entry}")
    print(f"source-quote: {key}: quote found on {title}; written to docs/SOURCES.md")

if __name__ == "__main__":
    main()
