"""Compare the frozen previous pipeline with the calibrated four-way pipeline."""
import csv
import json
from collections import Counter
from sklearn.metrics import classification_report, confusion_matrix
from threadpoolctl import threadpool_limits
from benchmarks import ROOT, load_benchmarks
from analysis_service import LABELS, legacy_analyze, analyze


def summarize(truth, pred):
    report = classification_report(truth,pred,labels=LABELS,output_dict=True,zero_division=0)
    return dict(correct=sum(t==p for t,p in zip(truth,pred)),macro_f1=report["macro avg"]["f1-score"],
                labels=LABELS, matrix=confusion_matrix(truth,pred,labels=LABELS).tolist())


def compare():
    datasets,_ = load_benchmarks()
    summary = {}
    for name,rows in datasets.items():
        texts = [r["content"] for r in rows]
        truth = [r["expected_sentiment"] for r in rows]
        previous = [r["sentiment"] for r in legacy_analyze(texts)]
        if name == "senti_100":
            with (ROOT/"senti_100_results.csv").open(encoding="utf-8-sig") as f:
                saved = list(csv.DictReader(f))
            assert [r["predicted_sentiment"] for r in saved] == previous
            assert [r["content"] for r in saved] == texts
        current = analyze(texts)
        predictions = [r["sentiment"] for r in current]
        counts = Counter()
        table = []
        for i,(text,expected,old,r) in enumerate(zip(texts,truth,previous,current),1):
            pred = r["sentiment"]
            change = ("kept correct" if old == expected else "fixed") if pred == expected else (
                      "regressed" if old == expected else "still wrong")
            counts[change]+=1
            if r["status"] == "uncertain":
                counts["uncertain"]+=1
                counts["uncertain errors"]+=int(pred!=expected)
            table.append([i,text,expected,old,pred,r["confidence"],r["status"],r["uncertainty"],
                          change,r["base"],r["transformer"]])
        for suffix, records in [("comparison",table),("new_errors",[r for r in table if r[2]!=r[4]])]:
            with (ROOT/f"{name}_{suffix}.csv").open("w",encoding="utf-8-sig",newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["review_id","content","expected_sentiment","previous","upgraded",
                                 "confidence_percent","status","reason_for_review","change","tfidf","minilm"])
                writer.writerows(records)
        summary[name] = dict(previous=summarize(truth,previous),upgraded=summarize(truth,predictions),
                             changes=dict(counts))
        print(name,summary[name],flush=True)
    (ROOT/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        compare()
