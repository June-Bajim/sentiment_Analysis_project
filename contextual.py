"""Clause-level polarity, negation and contrast for the four-way model."""
import re

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks import ROOT
from four_data import LABELS
from minilm import predict_logits

# These cues are features. They never assign the final class by themselves.
BREAK = re.compile(r"[.,!?;:\n]+|\b(?:but|yet|though|although|however|while|despite|except|whereas|even if|otherwise|on the other hand|and|until)\b",re.I)
CONTRAST = re.compile(r"\b(?:but|yet|though|although|however|while|despite|except|whereas|even if|otherwise|until|shame|let down)\b",re.I)
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
POS = set("""love loved amazing great excellent exceptional wonderful perfect perfectly beautiful pretty attractive outstanding pleasant pleased happy convenient quick quickly fast efficient helpful easy easier simple useful cheap affordable reliable smooth smoothly best impressive impressed delighted brilliant nice clear clean fantastic awesome recommend enjoy enjoyed good responsive accurate polite friendly sturdy superb fine intuitive glad thank thanks appreciate handy better comfortable worth bargain flawless charming saves saved effortless gorgeous satisfied satisfaction terrific fun ideal prompt free reasonable timely fresh improved improvement solid""".split())
NEG = set("""hate hated bad awful poor worst worse terrible frustrating frustrated disappointed disappointing broken defective missing damaged wrong lost misleading useless confusing complicated cracked slow slowly sluggish inconvenient unreliable annoying rude expensive overpriced painful difficult delay delayed late delays problem problems issues issue failed failing fails error errors crash crashes crashed crashing freeze freezes frozen ridiculous annoying inaccurate ads complain complaints nightmare stuck horrible waste hassle vanished broken unhelpful unreliable lost unresolved ugly weak disappointed painful impossible unusable failed disappointing pathetic disaster charged misleading fake ruined unhappy upset furious rubbish buggy useless laggy long wait waiting tiny disappointed rejected blank frustrating vanished refund slowest ridiculous faulty torn stopped stopped unacceptable flimsy drained drains late damaged worthless""".split())
NEGATORS = set("no not nothing never without hardly barely neither nor cannot".split())
IMPLICIT = re.compile(r"\b(?:too (?:much|many|few|small|slow|high)|not worth|still (?:waiting|missing)|keeps? (?:asking|changing|restarting)|won't|unable to|can't (?:get|use|find|open|buy|remove|pay|access|see|log|sign)|can no longer|doesn't (?:work|load)|never (?:arrived|received|came)|out of (?:stock|service)|fell apart|no (?:help|response|reply|way)|does not (?:work|load)|had to|takes forever|not working)\b",re.I)
BALANCED = re.compile(r"\b(?:neither .{0,24} nor|so[- ]so|average|ordinary|standard|okay|indifferent|undecided|neutral|unremarkable|middle of the road|no (?:strong )?(?:opinion|preference)|nothing special)\b",re.I)


def cues(clause):
    signs = set()
    tokens = WORD.findall(clause.lower().replace("’","'"))
    for i,w in enumerate(tokens):
        if w not in POS and w not in NEG:
            continue
        if w == "refund" or (w == "long" and "too" not in tokens):
            continue
        preceding = tokens[max(0,i-3):i]
        flip = any(t in NEGATORS or t.endswith("n't") for t in preceding)
        if "not only" in " ".join(preceding):
            flip = False
        signs.add("positive" if (w in POS) != flip else "negative")
    if IMPLICIT.search(clause):
        signs.add("negative")
    return signs


def clauses(text):
    return [s.strip() for s in BREAK.split(text) if s.strip()][:12]


def evidence(linear, reviews):
    parts = [clauses(t) or [t] for t in reviews]
    scores = linear.predict_proba([c for row in parts for c in row])
    result, features = [], []
    cursor = 0
    for text, pieces in zip(reviews,parts):
        pos = neg = 0.
        signs = set()
        details = []
        for c in pieces:
            probs = scores[cursor]
            cursor += 1
            signal = cues(c)
            signs |= signal
            pos = max(pos,probs[3])
            neg = max(neg,probs[1])
            label = next(iter(signal)) if len(signal)==1 else "mixed" if signal else LABELS[probs.argmax()]
            details.append(dict(text=c,label=label,score=round(float(probs[LABELS.index(label)]),3)))
        contrast = bool(CONTRAST.search(text))
        features.append([pos,neg,min(pos,neg),float(contrast),min(3,len(pieces))/3,
                         float("positive" in signs),float("negative" in signs),
                         float(len(signs)==2),float(not signs),float(bool(BALANCED.search(text))),
                         float(contrast and bool(signs)), float(bool(IMPLICIT.search(text)))])
        result.append(details)
    return np.array(features),result


def features(bundle,rows):
    linear = bundle["linear"]
    raw = predict_logits(bundle["adapter"],rows)
    matrix,parts = evidence(linear,rows)
    base = linear.predict_proba(rows)
    return np.column_stack([raw, 2*base, 2*matrix]),raw,base,parts


def build():
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import f1_score
    from four_data import partitions, linear
    data = partitions(True)
    model = linear(data)
    bundle = dict(linear=model,adapter=dict(np.load(ROOT/"adapter.npz")))
    x,y,_ = zip(*data["development"])
    design,raw,_,_ = features(bundle,x)
    head = LogisticRegression(alpha=2.5,max_iter=500,class_weight="balanced")
    pred = cross_val_predict(head,design,y,cv=5)
    print("Development score with context, out-of-fold",f1_score(y,pred,average="macro"))
    print("MiniLM score",f1_score(y,np.array(LABELS)[raw.argmax(1)],average="macro"))
    bundle["head"] = head.fit(design,y)
    assert list(head.classes_)==LABELS and np.isfinite(design).all()
    joblib.dump(bundle,ROOT/"context.joblib",compress=3)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        build()
