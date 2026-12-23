import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def key(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def load_benchmarks():
    datasets = {}
    seen = set()
    for name, digest in json.loads((ROOT/"benchmark_lock.json").read_text()).items():
        path = ROOT/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Benchmark changed: {name}")
        with path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert Counter(r["expected_sentiment"] for r in rows) == dict.fromkeys(
            ["positive","negative","mixed","neutral"],25)
        for r in rows:
            k = key(r["content"])
            assert k and k not in seen
            seen.add(k)
        datasets[path.stem] = rows
    assert len(seen) == 200
    return datasets, seen


if __name__ == "__main__":
    sets, reserved = load_benchmarks()
    with (ROOT/"amazon_reviews.csv").open(encoding="utf-8-sig") as f:
        assert not reserved.intersection(key(r["content"]) for r in csv.DictReader(f))
    print("Benchmark integrity and source separation passed.")
