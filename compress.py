
from tokenizer_lab_code.storage import load_model



EOT = "<|endoftext|>"



def read_docs(filename, n=10):

    with open(filename, encoding="utf-8") as f:

        text = f.read()

    parts = [p for p in text.split(EOT) if p.strip()]

    return [p + EOT for p in parts[:n]]



def measure(docs, tokenizer):

    b = sum(len(d.encode("utf-8")) for d in docs)

    t = sum(len(tokenizer.encode(d)) for d in docs)

    return b, t, b / t



ts = load_model("var/m1/tinystories-B-10k.json")

owt = load_model("var/m1/owt-B-32k.json")



ts_docs = read_docs("/data/tiny/TinyStoriesV2-GPT4-valid.txt")

owt_docs = read_docs("/data/owt/owt_valid.txt")



print(f"验证文档数: TinyStories {len(ts_docs)} 篇, OWT {len(owt_docs)} 篇\n")

for name, docs, tok in [

    ("TinyStories 文档 × TinyStories 词表", ts_docs, ts),

    ("TinyStories 文档 × OWT 词表", ts_docs, owt),

    ("OWT 文档 × OWT 词表", owt_docs, owt),

    ("OWT 文档 × TinyStories 词表", owt_docs, ts),

]:

    b, t, r = measure(docs, tok)

    print(f"{name}: {b} bytes / {t} tokens = {r:.2f} bytes/token")

