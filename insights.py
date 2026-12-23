"""Conservative keyword cues independent of sentiment labels."""
import re

EMOTIONS = {
    "Joy": r"happy|love|delighted|thrilled|amazing|wonderful",
    "Anger": r"angry|furious|hate|outraged|unacceptable",
    "Frustration": r"frustrat(?:ed|ing)|annoy(?:ed|ing)|irritat(?:ing|ed)|fed up",
    "Disappointment": r"disappoint(?:ing|ed|ment)|let down|regret|sad",
    "Anxiety": r"worried|anxious|scared|afraid|nervous",
    "Gratitude": r"thanks?|thank you|grateful|appreciate",
}


def enrich(results, classes, probabilities):
    for row, prob in zip(results, probabilities):
        row["probabilities"] = {str(k): round(float(v), 5) for k,v in zip(classes,prob)}
        row["emotions"], row["cues"] = [], []
        text = row["review"].lower()
        for name, pattern in EMOTIONS.items():
            for match in re.finditer(r"\b(?:" + pattern + r")\b", text):
                if re.search(r"\b(?:not|never|no|don't|isn't|wasn't)(?: \w+)? $", text[:match.start()]):
                    continue
                row["emotions"].append(name)
                row["cues"].append(match.group())
                break


ACTIONS = {
    "Delivery":"Check shipment tracking and late-delivery cases with fulfillment.",
    "Payments":"Reconcile failed charges and verify refund turnaround times.",
    "Support":"Audit unresolved tickets and response times.",
    "Usability":"Reproduce navigation and sign-in problems on common devices.",
    "Performance":"Compare crash and latency logs against recent app releases.",
    "Battery":"Test battery drain under normal usage.",
    "Camera":"Check image quality across lighting conditions.",
    "Display":"Inspect screen defects and readability complaints.",
    "Pricing":"Review price changes and unexpected fees.",
    "Product":"Inspect quality and packaging issues by product line.",
}


def recommend(results):
    evidence = {}
    for i,r in enumerate(results,1):
        for tag in dict.fromkeys(r["topics"]):
            topic, label = tag.split(" · ")
            if label == "negative":
                evidence.setdefault(topic, []).append(i)
    items = [dict(topic=topic, action=ACTIONS[topic], rows=indices)
             for topic,indices in sorted(evidence.items(), key=lambda x:-len(x[1]))[:5]]
    if not items:
        ids = [i for i,r in enumerate(results,1) if r["sentiment"] in ("negative","mixed")]
        if ids:
            items.append(dict(topic="Review triage",action="Read these reviews and tag recurring issues before acting.",rows=ids))
    return items
