"""Rebuild and evaluate the review classifier independently of Flask."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
LABELS = ["negative", "neutral", "positive"]


def dataset():
    df = pd.read_csv(ROOT / "amazon_reviews.csv", usecols=["content", "score"]).dropna()
    df["content"] = df.content.str.lower().str.split().str.join(" ")
    df = df[df.content.ne("") & df.score.isin(range(1, 6))].copy()
    df["label"] = df.score.map({1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"})
    consistent = df.groupby("content").label.transform("nunique").eq(1)
    return df[consistent].drop_duplicates("content")


def train():
    df = dataset()
    x, test, y, truth = train_test_split(df.content, df.label, stratify=df.label,
                                          random_state=42, test_size=0.2)
    candidates = {
        "Logistic regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
    }
    scores = {}
    for name, estimator in candidates.items():
        pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                                  sublinear_tf=True), estimator)
        scores[name] = cross_val_score(pipeline, x, y, cv=3, scoring="f1_macro").tolist()
        print(name, scores[name], flush=True)
    winner = max(scores, key=lambda k: sum(scores[k]))
    pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                              sublinear_tf=True), candidates[winner])
    if winner == "Linear SVM":
        pipeline = CalibratedClassifierCV(pipeline, cv=3, ensemble=False)
    pipeline.fit(x, y)
    pred = pipeline.predict(test)
    metrics = dict(model=winner, folds=scores, train=len(x), test=len(test),
                   labels=LABELS, matrix=confusion_matrix(truth, pred, labels=LABELS).tolist(),
                   report=classification_report(truth, pred, output_dict=True, zero_division=0))
    print(metrics)
    temp = ROOT / "sentiment.tmp"
    joblib.dump((pipeline, metrics), temp, compress=3)
    temp.replace(ROOT / "sentiment.joblib")
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
