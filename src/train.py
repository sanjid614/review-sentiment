"""Train and compare sentiment classifiers on a CSV with a text column and a label column."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def load_data(path, text_col="text", label_col="label"):
    df = pd.read_csv(path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Columns '{text_col}' and '{label_col}' must exist. Found: {list(df.columns)}")
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "label"]
    df["text"] = df["text"].astype(str)
    return df


def build_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")),
        ("clf", classifier),
    ])


def candidate_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "linear_svm": LinearSVC(),
        "naive_bayes": MultinomialNB(),
    }


def train_and_evaluate(df, out_dir="models", test_size=0.2, seed=42):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=test_size, random_state=seed, stratify=df["label"]
    )
    folds = max(2, min(5, int(y_train.value_counts().min())))

    results, fitted = [], {}
    for name, clf in candidate_models().items():
        pipe = build_pipeline(clf)
        cv = cross_val_score(pipe, x_train, y_train, cv=folds, scoring="f1_macro")
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        results.append({
            "model": name,
            "cv_f1_macro": round(cv.mean(), 4),
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
        })
        fitted[name] = pipe

    results_df = pd.DataFrame(results).sort_values("test_f1_macro", ascending=False).reset_index(drop=True)
    best_name = results_df.loc[0, "model"]
    best = fitted[best_name]

    # Error analysis: the reviews the best model gets wrong
    pred = best.predict(x_test)
    errors = pd.DataFrame({"text": x_test.values, "true": y_test.values, "predicted": pred})
    errors = errors[errors["true"] != errors["predicted"]]

    results_df.to_csv(out / "results.csv", index=False)
    (out / "results.md").write_text(results_df.to_markdown(index=False) if _has_tabulate() else results_df.to_string(index=False))
    errors.to_csv(out / "errors.csv", index=False)
    joblib.dump(best, out / "best_model.joblib")
    return results_df, errors


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/sample_reviews.csv")
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="label")
    p.add_argument("--out", default="models")
    args = p.parse_args()

    df = load_data(args.data, args.text_col, args.label_col)
    print(f"Loaded {len(df)} rows. Label counts:\n{df['label'].value_counts()}\n")
    results, errors = train_and_evaluate(df, args.out)
    print(results.to_string(index=False))
    print(f"\n{len(errors)} test reviews misclassified by the best model (see {args.out}/errors.csv)")
    print(f"Saved best model to {args.out}/best_model.joblib")


if __name__ == "__main__":
    main()
