import math

import joblib


def load_model(path="models/best_model.joblib"):
    return joblib.load(path)


def predict(model, text):
    """Return the predicted label and a confidence between 0 and 1."""
    label = model.predict([text])[0]
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        confidence = float(model.predict_proba([text]).max())
    else:  # e.g. LinearSVC: turn the distance from the decision boundary into a rough 0-1 score
        score = abs(float(model.decision_function([text]).ravel()[0]))
        confidence = 1 / (1 + math.exp(-score))
    return {"label": str(label), "confidence": round(confidence, 3)}
