"""Build the pretraining corpus: Wikipedia + Gutenberg fiction + TinyStories,
normalised to the 96-symbol alphabet the browser model uses."""
import glob, random, re, unicodedata
import pyarrow.parquet as pq

random.seed(7)
RAW = "raw"
SUBS = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
        "—": " - ", "…": "...", " ": " ", "\t": " ", "_": ""}
ALLOWED = set(chr(c) for c in range(32, 127)) | {"\n"}


def norm(t):
    for a, b in SUBS.items():
        t = t.replace(a, b)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if ch in ALLOWED)
    t = re.sub(r"[ ]{2,}", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


def gutenberg():
    docs = []
    for f in sorted(glob.glob(f"{RAW}/g*.txt")):
        t = open(f, encoding="utf-8", errors="ignore").read().replace("\r", "")
        m = re.search(r"\*\*\* ?START OF.*?\*\*\*", t)
        e = re.search(r"\*\*\* ?END OF", t)
        t = t[m.end() if m else 0: e.start() if e else len(t)]
        paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", t)]
        paras = [p for p in paras if len(p) > 40 and not p.isupper()]
        docs.append("\n".join(paras))
    return docs


def wiki(limit=42_000_000):
    docs, n = [], 0
    pf = pq.ParquetFile(f"{RAW}/wiki.parquet")
    for batch in pf.iter_batches(columns=["text"], batch_size=2000):
        for t in batch.column(0).to_pylist():
            t = re.split(r"\n(References|See also|External links|Notes|Further reading|Sources|Bibliography)\n", t)[0]
            lines = [l for l in t.split("\n") if len(l) > 60]  # drop headings/lists
            if not lines:
                continue
            d = "\n".join(lines)
            docs.append(d)
            n += len(d)
            if n > limit:
                return docs
    return docs


def tiny():
    t = open(f"{RAW}/tiny.txt", encoding="utf-8", errors="ignore").read()
    return [s.strip() for s in t.split("<|endoftext|>") if s.strip()]


docs = [("g", d) for d in gutenberg()] + [("w", d) for d in wiki()] + [("t", d) for d in tiny()]
# split long gutenberg books into chunks so they shuffle with the rest
out = []
for src, d in docs:
    d = norm(d)
    for i in range(0, len(d), 20000):
        chunk = d[i:i + 20000]
        # people often type in lower case without much punctuation care
        if random.random() < 0.15:
            chunk = chunk.lower()
        out.append(chunk)
random.shuffle(out)
text = "\n".join(out)
cut = len(text) - 1_500_000
open("corpus_train.txt", "w").write(text[:cut])
open("corpus_val.txt", "w").write(text[cut:])
print(f"{len(text)/1e6:.1f}M chars, {len(out)} chunks")
