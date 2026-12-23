"""Temperature scaling on a validation partition, followed by a held-out audit."""
import json
import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss,classification_report,confusion_matrix
from threadpoolctl import threadpool_limits

from benchmarks import ROOT
from contextual import features
from four_data import LABELS, partitions


def losses(logits, y, temp):
    probabilities = softmax(logits/temp,axis=1)
    truth = np.eye(len(LABELS))[[LABELS.index(t) for t in y]]
    return dict(nll=float(log_loss(y,probabilities,labels=LABELS)),
                brier=float(((probabilities-truth)**2).sum(1).mean()))


def temperature(logits,y):
    opt = minimize_scalar(lambda t: losses(logits,y,t)["nll"],bounds=(.25,5.),method="bounded")
    assert opt.success
    return float(opt.x)


def fit():
    data = partitions(True)
    bundle = joblib.load(ROOT/"context.joblib")
    def score(split):
        x,y,_ = zip(*data[split])
        design,raw,baseline,_ = features(bundle,x)
        return bundle["head"].decision_function(design),y,raw,baseline
    logits,y,_,_ = score("calibration")
    temp = temperature(logits,y)
    bundle["temperature"] = temp
    print("Calibration",len(y),temp,losses(logits,y,1),losses(logits,y,temp))
    assert losses(logits,y,temp)["nll"] <= losses(logits,y,1)["nll"]+1e-7
    logits,y,raw,baseline = score("audit")
    metrics = dict(temperature=temp, sizes={s:len(rows) for s,rows in data.items()},
                   before=losses(logits,y,1), after=losses(logits,y,temp),labels=LABELS)
    for name,values in [("tfidf",baseline),("minilm",raw),("ensemble",logits)]:
        pred = np.array(LABELS)[values.argmax(1)]
        metrics[name] = classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0)
        print(name,metrics[name]["accuracy"],metrics[name]["macro avg"]["f1-score"])
    metrics["matrix"] = confusion_matrix(y,pred,labels=LABELS).tolist()
    print("Audit",metrics["before"],metrics["after"])
    bundle["metrics"] = metrics
    temp_file = ROOT/"calibrated.tmp"
    joblib.dump(bundle,temp_file,compress=3)
    temp_file.replace(ROOT/"calibrated.joblib")
    (ROOT/"four_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        fit()
