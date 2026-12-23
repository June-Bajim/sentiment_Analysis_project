"""Independent polarity annotations, star proxies and partition-local augmentation."""
from collections import Counter
from xml.etree import ElementTree
from random import Random

from benchmarks import ROOT, key, load_benchmarks

LABELS = ["mixed","negative","neutral","positive"]
SPLITS = ["fit","development","calibration","audit"]


def aspect_rows():
    for path in ["Laptop_Train_v2.xml", "Restaurants_Train_v2.xml"]:
        for node in ElementTree.parse(ROOT/"pretrained"/path).iter("sentence"):
            polarities = {e.attrib["polarity"] for e in node.iter("aspectTerm")}
            if not polarities:
                continue
            if "conflict" in polarities or {"negative","positive"} <= polarities:
                label = "mixed"
            elif "negative" in polarities:
                label = "negative"
            elif "positive" in polarities:
                label = "positive"
            else:
                label = "neutral"
            yield node.findtext("text"), label, "aspect"


def amazon():
    from train import dataset
    from sklearn.model_selection import train_test_split
    df = dataset()
    training, _ = train_test_split(df, test_size=.2, random_state=42, stratify=df.label)
    short = training[training.content.str.len().between(18,100)]
    for score in [1,5]:
        for row in short[short.score == score].sample(1100,random_state=19).itertuples():
            yield row.content, row.label, "rating"


def partitions(expand=False):
    reserved = load_benchmarks()[1]
    seen = set(reserved)
    rng = Random(1128)
    groups = {}
    for text,label,source in [*aspect_rows(),*amazon()]:
        text = " ".join(text.split())
        k = key(text)
        if k in seen or len(k)<5:
            continue
        seen.add(k)
        groups.setdefault((label,source),[]).append((text,label,source))
    out = {s:[] for s in SPLITS}
    for group in groups.values():
        rng.shuffle(group)
        for i,row in enumerate(group):
            out[SPLITS[i%10] if i%10 in (1,2,3) else "fit"].append(row)
    if expand:
        from augment import extra
        for name,rows in out.items():
            for text,label,source in extra(name,rows):
                if key(text) not in seen:
                    seen.add(key(text))
                    rows.append((text,label,source))
    for rows in out.values():
        rng.shuffle(rows)
    return out


def check(data):
    seen = load_benchmarks()[1]
    for name,rows in data.items():
        texts = {key(r[0]) for r in rows}
        assert len(texts)==len(rows) and seen.isdisjoint(texts)
        seen.update(texts)
        counts = Counter(label for _,label,_ in rows)
        assert set(counts)==set(LABELS)
        print(name,counts)
    assert sum(r[1:] == ("mixed","aspect") for r in data["fit"]) > 50


def linear(data):
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from threadpoolctl import threadpool_limits
    x,y,_ = zip(*data["fit"])
    val,truth,_ = zip(*data["development"])
    model = make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),
                          LogisticRegression(class_weight="balanced", max_iter=500))
    with threadpool_limits(limits=2):
        model.fit(x,y)
        assert list(model.classes_) == LABELS
        print("Development macro F1", f1_score(truth,model.predict(val),average="macro"))
    return model


if __name__ == "__main__":
    import sys
    data = partitions("--expand" in sys.argv)
    check(data)
    linear(data)
