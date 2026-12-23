"""Compact, non-executable model artifact for the production web process."""
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax
from safetensors.numpy import load_file, save_file

from four_data import LABELS

ARTIFACT = Path(__file__).with_name("senti-v1.safetensors")
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def digest(term):
    # Lookup keys keep the literal vocabulary out of the web bundle.
    return int.from_bytes(hashlib.sha256(term.encode()).digest()[:8],"big")


def export(bundle, path=ARTIFACT):
    vec, clf = bundle["linear"]
    head = bundle["head"]
    assert list(head.classes_) == list(clf.classes_) == LABELS
    assert (vec.ngram_range,vec.sublinear_tf,vec.norm,vec.token_pattern) == ((1,2),True,"l2",TOKEN.pattern)
    hashes = [digest(t) for t in vec.get_feature_names_out()]
    assert len(set(hashes)) == len(hashes)
    arrays = {"keys":np.array(hashes,dtype=np.uint64),"idf":vec.idf_,
              "coef":clf.coef_,"bias":clf.intercept_,"head":head.coef_,
              "offset":head.intercept_,"temperature":np.array([bundle["temperature"]])}
    arrays.update({"adapter."+k:v for k,v in bundle["adapter"].items()})
    save_file({k:np.ascontiguousarray(v) for k,v in arrays.items()},str(path))


class Head:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def decision_function(self,x):
        return x @ self.weights.T + self.bias


class Linear:
    def __init__(self,tensors):
        self.vocab = {int(k):i for i,k in enumerate(tensors["keys"])}
        self.idf = tensors["idf"]
        self.coef = tensors["coef"]
        self.bias = tensors["bias"]

    def terms(self,text):
        tokens = TOKEN.findall(text.lower())
        counts = Counter(tokens)
        counts.update(a+" "+b for a,b in zip(tokens,tokens[1:]))
        names,indices,values = [],[],[]
        for term,count in counts.items():
            i = self.vocab.get(digest(term))
            if i is not None:
                names.append(term)
                indices.append(i)
                values.append((1+math.log(count))*self.idf[i])
        values = np.asarray(values)
        if len(values):
            values /= np.linalg.norm(values)
        return names,indices,values

    def predict_proba(self,rows):
        logits = []
        for text in rows:
            _,ix,values = self.terms(text)
            logits.append(self.coef[:,ix] @ values + self.bias)
        return softmax(np.array(logits),axis=1)

    def explain(self,rows,probabilities,results):
        for text,prob,result in zip(rows,probabilities,results):
            names,ix,values = self.terms(text)
            winner,second = prob.argsort()[-2:][::-1]
            strength = values*(self.coef[winner,ix]-self.coef[second,ix])
            result["against"] = LABELS[second]
            result["weights"] = [[names[i],round(float(strength[i]),3)]
                                 for i in abs(strength).argsort()[::-1][:6]]
            result["terms"] = [names[i] for i in strength.argsort()[::-1][:3] if strength[i]>0]
            if not ix:
                result["warning"] = "No recognized terms. Review manually."


def load(path=ARTIFACT):
    import json
    t = load_file(str(path))
    return dict(linear=Linear(t),head=Head(t["head"],t["offset"]),
                adapter={k[8:]:v for k,v in t.items() if k.startswith("adapter.")},
                temperature=float(t["temperature"][0]),
                metrics=json.loads(ARTIFACT.with_name("four_metrics.json").read_text()))


if __name__ == "__main__":
    import joblib
    export(joblib.load(ARTIFACT.with_name("calibrated.joblib")))
    print(ARTIFACT.name,hashlib.sha256(ARTIFACT.read_bytes()).hexdigest())
