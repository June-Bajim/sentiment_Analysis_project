"""Small CPU transformer encoder trained from scratch on review ratings."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import re

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

FILE = Path(__file__).with_name("encoder.joblib")
LENGTH, WIDTH = 32, 16
LABELS = ["negative", "neutral", "positive"]


def words(text):
    return re.findall(r"[\w']+", text.lower())[:LENGTH]


def encode(rows, vocab):
    x = np.zeros((len(rows), LENGTH), dtype=int)
    for i, row in enumerate(rows):
        tokens = [vocab.get(w, 1) for w in words(row)] or [1]
        x[i, :len(tokens)] = tokens
    return x


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def outer(a, b):
    return a.reshape(-1, a.shape[-1]).T @ b.reshape(-1, b.shape[-1])


def step(p, ids, y=None, weights=None):
    """Single attention head with residual FFN, masked mean pooling and linear head."""
    mask = (ids != 0)[..., None]
    pool = mask.astype("f") / mask.sum(1, keepdims=True).astype("f")
    x = p["embedding"][ids] + p["position"][:ids.shape[1]]
    q, k, v = [x @ p[t] for t in "qkv"]
    scale = WIDTH ** -.5
    scores = (q @ k.transpose(0, 2, 1)) * scale
    attention = softmax(np.where(mask.transpose(0, 2, 1), scores, -1e5))
    context = attention @ v
    h = x + context @ p["out"]
    hidden = np.tanh(h @ p["up"] + p["bias"])
    features = ((h + hidden @ p["down"]) * pool).sum(1)
    prob = softmax(features @ p["classifier"] + p["offset"])
    if y is None:
        return prob

    # Backpropagate weighted cross entropy through the residual and attention paths.
    delta = prob.copy()
    delta[np.arange(len(y)), y] -= 1
    delta *= weights[y, None] / len(y)
    grad = dict(classifier=features.T @ delta, offset=delta.sum(0))
    d = (delta @ p["classifier"].T)[:, None, :] * pool
    grad["down"] = outer(hidden, d)
    du = (d @ p["down"].T) * (1 - hidden**2)
    grad["up"], grad["bias"] = outer(h, du), du.sum((0, 1))
    dh = d + du @ p["up"].T
    grad["out"] = outer(context, dh)
    dc = dh @ p["out"].T
    da = dc @ v.transpose(0, 2, 1)
    ds = attention * (da - (da * attention).sum(-1, keepdims=True)) * scale
    dx = dh.copy()
    for key, value in zip("qkv", (ds @ k, ds.transpose(0, 2, 1) @ q,
                                  attention.transpose(0, 2, 1) @ dc)):
        grad[key] = outer(x, value)
        dx += value @ p[key].T
    grad["position"] = dx.sum(0)
    grad["embedding"] = np.zeros_like(p["embedding"])
    np.add.at(grad["embedding"], ids, dx)
    return grad


def train():
    from train import dataset
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split
    df = dataset()
    rows, test, labels, truth = train_test_split(df.content, df.label,
        stratify=df.label, test_size=.2, random_state=42)
    freq = Counter(w for row in rows for w in words(row))
    vocab = {w:i+2 for i,(w,_) in enumerate(freq.most_common(8000))}
    x, y = encode(rows, vocab), np.array([LABELS.index(l) for l in labels])
    rng = np.random.default_rng(42)
    def init(a,b):
        return rng.normal(0, .15, (a,b)).astype("f")
    w = WIDTH
    p = {name:init(w,w) for name in ("q","k","v","out")}
    p.update(embedding=init(len(vocab)+2,w), position=init(LENGTH,w)*.1,
             up=init(w,2*w), down=init(2*w,w), bias=np.zeros(2*w,"f"),
             classifier=init(w,3), offset=np.zeros(3,"f"))
    m, v = [{k:np.zeros_like(a) for k,a in p.items()} for _ in range(2)]
    weights = (len(y)/(3*np.bincount(y))).astype("f")
    t = 0
    for epoch in range(4):
        indices = rng.permutation(len(y))
        for start in range(0,len(y),128):
            idx = indices[start:start+128]
            grad = step(p,x[idx],y[idx],weights)
            t += 1
            for k, g in grad.items():
                m[k] = .9*m[k] + .1*g
                v[k] = .999*v[k] + .001*g*g
                p[k] -= .003 * (m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
        print("Epoch", epoch+1, flush=True)
    test_ids = encode(test, vocab)
    pred = np.concatenate([step(p,b).argmax(1) for b in np.array_split(test_ids,80)])
    scores = classification_report(truth, np.array(LABELS)[pred], output_dict=True)
    print(scores)
    joblib.dump((vocab,p,scores),FILE)


@lru_cache(maxsize=1)
def load_encoder():
    return joblib.load(FILE)


def predict(rows):
    vocab,p,_ = load_encoder()
    return [LABELS[i] for i in step(p,encode(rows,vocab)).argmax(1)]


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
