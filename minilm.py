"""MiniLM-L3 with a trainable rank-32 update to its last output projection.

NumPy inference and explicit gradients keep both training and deployment CPU-only.
Frozen token activations can be reused across epochs.
"""
from functools import lru_cache
import numpy as np
from scipy.special import erf, softmax
from safetensors.numpy import load_file
from tokenizers import Tokenizer
from threadpoolctl import threadpool_limits

from benchmarks import ROOT
from four_data import LABELS

FILES = ROOT / "pretrained"
WIDTH = 384
RANK = 32


@lru_cache(maxsize=1)
def resources():
    tok = Tokenizer.from_file(str(FILES / "tokenizer.json"))
    tok.enable_truncation(max_length=96)
    tok.no_padding()
    weights = load_file(str(FILES / "model.safetensors"))
    return tok, {k.removeprefix("bert."):v for k,v in weights.items()}


def normalize(x):
    x = x - x.mean(-1,keepdims=True)
    inv = 1 / np.sqrt((x*x).mean(-1,keepdims=True)+1e-12)
    return x*inv,inv


def frozen(ids,mask,projection):
    _, w = resources()

    def norm(x,key):
        return normalize(x)[0] * w[key+".weight"] + w[key+".bias"]

    def dense(x,key):
        return x @ w[key+".weight"].T + w[key+".bias"]

    x = w["embeddings.word_embeddings.weight"][ids]
    x += w["embeddings.position_embeddings.weight"][:ids.shape[1]]
    x += w["embeddings.token_type_embeddings.weight"][0]
    x = norm(x,"embeddings.LayerNorm")
    for i in range(3):
        root = f"encoder.layer.{i}."
        q,k,v = [dense(x,root+"attention.self."+name).reshape(*ids.shape,12,32).transpose(0,2,1,3)
                 for name in ("query","key","value")]
        scores = (q @ k.swapaxes(-1,-2)) * (32**-.5)
        scores = np.where(mask[:,None,None,:], scores, -10000.)
        attended = (softmax(scores,axis=-1) @ v).transpose(0,2,1,3).reshape(x.shape)
        x = norm(x+dense(attended,root+"attention.output.dense"),root+"attention.output.LayerNorm")
        hidden = dense(x,root+"intermediate.dense")
        hidden *= .5*(1+erf(hidden*(2**-.5)))
        residual = x+dense(hidden,root+"output.dense")
        if i == 2:
            return residual, hidden @ projection
        x = norm(residual,root+"output.LayerNorm")


def batches(rows,projection,batch_size=48):
    tokenizer,_ = resources()
    tokens = [e.ids for e in tokenizer.encode_batch(list(rows))]
    order = np.argsort([len(t) for t in tokens])
    for start in range(0,len(rows),batch_size):
        ix = order[start:start+batch_size]
        ids = np.zeros((len(ix),len(tokens[ix[-1]])),dtype=np.int32)
        for j,i in enumerate(ix):
            ids[j,:len(tokens[i])] = tokens[i]
        mask = ids != 0
        x,a = frozen(ids,mask,projection)
        yield ix,x,a,mask[:,:,None].astype("f")/mask.sum(1)[:,None,None].astype("f")


def forward(p,x,a,pool):
    z,inv = normalize(x+a @ p["adapter"])
    features = (z*pool).sum(1)
    pooled = features*p["gain"]+p["bias"]
    scores = pooled @ p["head"]+p["offset"]
    return scores,(features,pooled,z,inv)


def gradients(p,x,a,pool,y,class_weights):
    logits,(features,pooled,z,inv) = forward(p,x,a,pool)
    delta = softmax(logits,axis=1)
    delta[np.arange(len(y)),y] -= 1
    delta *= class_weights[y,None]/len(y)
    dpool = delta @ p["head"].T
    dz = (dpool*p["gain"])[:,None,:]*pool
    dx = (dz-dz.mean(-1,keepdims=True)-z*(z*dz).mean(-1,keepdims=True))*inv
    return dict(adapter=a.reshape(-1,RANK).T @ dx.reshape(-1,WIDTH),
                gain=(dpool*features).sum(0), bias=dpool.sum(0),
                head=pooled.T @ delta, offset=delta.sum(0))


def predict_logits(p,rows):
    out = np.zeros((len(rows),4),dtype="f")
    for ix,x,a,pool in batches(rows,p["projection"],batch_size=8):
        out[ix] = forward(p,x,a,pool)[0]
    return out


def fine_tune(data):
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(290)
    _,w = resources()
    prefix = "encoder.layer.2.output.LayerNorm."
    p = dict(projection=rng.normal(0,1536**-.5,(1536,RANK)).astype("f"),
             adapter=np.zeros((RANK,WIDTH),"f"),gain=w[prefix+"weight"].copy(),
             bias=w[prefix+"bias"].copy(),head=rng.normal(0,.01,(WIDTH,4)).astype("f"),
             offset=np.zeros(4,"f"))
    text,labels,_ = zip(*data["fit"])
    y = np.array([LABELS.index(x) for x in labels])
    val,target,_ = zip(*data["development"])
    weights = (len(y)/(4*np.bincount(y))).astype("f")
    train = list(batches(text,p["projection"]))
    dev = list(batches(val,p["projection"]))
    rates = dict(adapter=.003,head=.004,bias=.001,gain=.001,offset=.002)
    m,v = [{k:np.zeros_like(p[k]) for k in rates} for _ in range(2)]
    step = 0
    best = -1
    for epoch in range(8):
        rng.shuffle(train)
        for ix,x,a,pool in train:
            step += 1
            for k,g in gradients(p,x,a,pool,y[ix],weights).items():
                m[k] = .9*m[k]+.1*g
                v[k] = .999*v[k]+.001*g*g
                p[k] -= rates[k] * (m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        guesses = np.empty(len(val),int)
        for ix,x,a,pool in dev:
            guesses[ix] = forward(p,x,a,pool)[0].argmax(1)
        score = f1_score(target,np.array(LABELS)[guesses],average="macro")
        print(f"Epoch {epoch+1} development macro F1 {score:.4f}",flush=True)
        if score>best:
            best=score
            chosen = {k:value.copy() for k,value in p.items()}
    assert np.any(chosen["adapter"]) and np.isfinite(best)
    return chosen


if __name__ == "__main__":
    from four_data import partitions, check
    data = partitions(True)
    check(data)
    with threadpool_limits(limits=3):
        p = fine_tune(data)
        sample = predict_logits(p,["Great service","This is a significantly longer example."])
        assert np.allclose(sample[0],predict_logits(p,["Great service"])[0],atol=1e-4)
        np.savez(ROOT/"adapter.npz",**p)
