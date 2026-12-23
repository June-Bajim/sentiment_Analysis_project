"""Download pinned public training resources without executing remote code."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote
import sys

DIR = Path(__file__).resolve().parent / "pretrained"
MINILM = "https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2/resolve/4ca70771034acceecb2e72475f72050fcdde4ddc/"
SEMEVAL = "https://huggingface.co/datasets/alexcadillon/SemEval2014Task4/resolve/3fd43769112ef6517c263e303fbb7dc3002c35df/"


def obtain(name, url):
    dest = DIR / name
    if not dest.exists():
        from time import sleep
        for attempt in range(4):
            try:
                with urlopen(url, timeout=240) as source:
                    data = source.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                sleep(2**attempt)
        if name.endswith(".xml") and b"<sentences" not in data:
            raise ValueError(name)
        dest.write_bytes(data)
    expected = json.loads(DIR.with_name("source_hashes.json").read_text())[name]
    if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Hash mismatch: {name}")
    print("Verified", name)


if __name__ == "__main__":
    DIR.mkdir(exist_ok=True)
    for domain in ([] if "--runtime" in sys.argv else ["Laptop","Restaurants"]):
        name = domain + "_Train_v2.xml"
        obtain(name,SEMEVAL+quote("SemEval'14-ABSA-TrainData_v2 & AnnotationGuidelines/"+name))
    if "--data-only" not in sys.argv:
        for name in ("model.safetensors","config.json","tokenizer.json"):
            obtain(name,MINILM+name)
