import csv
import io
import re
from pathlib import Path
from functools import lru_cache

import joblib


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(Path(__file__).with_name("sentiment.joblib"))


def parse_reviews(request):
    labels = []
    if request.is_json:
        body = request.get_json(silent=True)
        text = body.get("reviewText") if isinstance(body, dict) else None
        if not isinstance(text, str):
            raise ValueError("Expected a reviewText string.")
        rows = [text] if body.get("single") is True else text.splitlines()
    elif "file" in request.files:
        try:
            stream = io.StringIO(request.files["file"].read().decode("utf-8-sig"), newline="")
            reader = csv.DictReader(stream, strict=True)
            if "content" not in (reader.fieldnames or []):
                raise ValueError("Include a content column.")
            rows = []
            for row in reader:
                if None in row or row["content"] is None:
                    raise ValueError("Check your CSV columns.")
                if row["content"].strip():
                    rows.append(row["content"])
                    label = (row.get("expected_sentiment") or "").lower().strip()
                    if label and label not in LABELS:
                        raise ValueError(f"Unknown expected_sentiment on line {reader.line_num}.")
                    labels.append(label)
                if len(rows) > 500:
                    break
        except (UnicodeError, csv.Error):
            raise ValueError("Use a valid UTF-8 CSV.")
    else:
        raise ValueError("Send JSON or a CSV file.")
    rows = [" ".join(row.split()) for row in rows if row.strip()]
    if not 1 <= len(rows) <= 500 or any(len(row) > 5000 for row in rows):
        raise ValueError("Use 1–500 reviews with up to 5,000 characters each.")
    return rows, labels or [""] * len(rows)


TOPICS = {
    "Battery": r"battery|charging",
    "Camera": r"camera|photos?",
    "Display": r"display|screen",
    "Pricing": r"price|pricing|expensive|cheap|cost",
    "Product": r"product|quality|packaging",
    "Delivery": r"delivery|shipping|courier|shipment",
    "Payments": r"payment|refund|billing|charge",
    "Support": r"support|customer service|agent",
    "Usability": r"log in|login|interface|navigation|search",
    "Performance": r"crash(?:es|ed|ing)?|slow|freeze|loading",
}


LABELS = ["positive", "neutral", "negative", "mixed"]
NEUTRAL = re.compile(r"^(?:it(?:'s| is) )?(?:neither (?:good nor bad|bad nor good|great nor terrible)|(?:just |pretty )?average(?: \w+)?(?:,? nothing special)?|so[- ]so|nothing special)[.! ]*$", re.I)


def evaluate(results, field="sentiment"):
    from sklearn.metrics import classification_report, confusion_matrix
    pairs = [(r["expected"], r[field]) for r in results if r.get("expected")]
    if not pairs:
        return None
    y, pred = zip(*pairs)
    active = [x for x in LABELS if x in y or x in pred]
    report = classification_report(y, pred, labels=active, output_dict=True, zero_division=0)
    return dict(total=len(y), correct=sum(a == b for a,b in pairs), report=report,
                labels=LABELS, matrix=confusion_matrix(y, pred, labels=LABELS).tolist())


def legacy_analyze(rows):
    model, _ = load_model()
    parts = []
    for i, row in enumerate(rows):
        clauses = re.split(r"[.!?;]+|\b(?:but|however|although|yet|and)\b", row, flags=re.I)
        for clause in [c.strip() for c in clauses if c.strip()][:16]:
            parts.append((i, clause))
    probabilities = model.predict_proba(rows + [p[1] for p in parts])
    results = []
    for row, prob in zip(rows, probabilities):
        label = str(model.classes_[prob.argmax()])
        results.append(dict(review=row, sentiment=label, base=label, reason="Model prediction",
                            confidence=round(float(prob.max()) * 100, 1), topics=[], clauses=[]))
    for (i, clause), prob in zip(parts, probabilities[len(rows):]):
        label = str(model.classes_[prob.argmax()])
        result = results[i]
        result["clauses"].append(dict(text=clause, label=label, score=round(float(prob.max()), 3)))
        for topic, pattern in TOPICS.items():
            if re.search(r"\b(?:" + pattern + r")\b", clause, re.I):
                result["topics"].append(f"{topic} · {label}")
    from insights import enrich
    enrich(results, model.classes_, probabilities)
    from transformer import predict
    try:
        for result, label in zip(results, predict(rows)):
            result["transformer"] = label
    except FileNotFoundError:
        for result in results:
            result["transformer"] = None
    explain(model, rows, probabilities, results)
    for r in results:
        signs = {c["label"] for c in r["clauses"] if c["score"] >= .40}
        if NEUTRAL.fullmatch(r["review"]):
            r.update(sentiment="neutral", reason="Explicit neutral expression", confidence=None)
        elif {"positive", "negative"} <= signs:
            r.update(sentiment="mixed", reason="Opposing clause predictions", confidence=None)
    return results


def explain(model, rows, probabilities, results):
    """Rank linear feature contributions relative to the runner-up class."""
    if hasattr(model, "calibrated_classifiers_"):
        model = model.calibrated_classifiers_[0].estimator
    if not hasattr(model, "steps"):
        return
    vectorizer, estimator = model.steps[0][1], model.steps[1][1]
    features = vectorizer.get_feature_names_out()
    matrix = vectorizer.transform(rows)
    weights = getattr(estimator, "coef_", None)
    if weights is None:
        weights = estimator.feature_log_prob_
    for i, result in enumerate(results):
        start, end = matrix.indptr[i:i+2]
        ids = matrix.indices[start:end]
        winner, second = probabilities[i].argsort()[-2:][::-1]
        values = matrix.data[start:end] * (weights[winner, ids] - weights[second, ids])
        result["against"] = str(model.classes_[second])
        result["weights"] = [[str(features[ids[j]]), round(float(values[j]), 3)]
                             for j in abs(values).argsort()[::-1][:6]]
        result["terms"] = [str(features[ids[j]]) for j in values.argsort()[::-1][:3]
                           if values[j] > 0]
        if not len(ids):
            result["warning"] = "No recognized terms. Review manually."


@lru_cache(maxsize=1)
def calibrated_model():
    return joblib.load(Path(__file__).with_name("calibrated.joblib"))


def review_status(prob, text):
    ranked = sorted(prob)
    if not re.search(r"[a-zA-Z]{2}", text):
        return "No English words detected"
    if ranked[-1] < .60:
        return "Confidence below 60%"
    if ranked[-1]-ranked[-2] < .25:
        return "Top two classes are close"
    return ""


def analyze(rows):
    from contextual import features, LABELS as classes
    from insights import enrich
    from scipy.special import softmax
    from threadpoolctl import threadpool_limits

    bundle = calibrated_model()
    with threadpool_limits(limits=1):
        inputs, raw, base, details = features(bundle, rows)
        probabilities = softmax(bundle["head"].decision_function(inputs) / bundle["temperature"],axis=1)
    results = []
    for i, (row, prob) in enumerate(zip(rows, probabilities)):
        signal = review_status(prob,row)
        topics = []
        for clause in details[i]:
            for topic, pattern in TOPICS.items():
                if re.search(r"\b(?:" + pattern + r")\b",clause["text"],re.I):
                    topics.append(topic+" · "+clause["label"])
        results.append(dict(review=row, sentiment=classes[prob.argmax()],
                            status="uncertain" if signal else "classified",
                            uncertainty=signal, reason=signal or "Model evidence",
                            confidence=round(float(prob.max())*100,1),
                            base=classes[base[i].argmax()], transformer=classes[raw[i].argmax()],
                            topics=list(dict.fromkeys(topics)), clauses=details[i]))
    enrich(results,classes,probabilities)
    explain(bundle["linear"],rows,base,results)
    return results
