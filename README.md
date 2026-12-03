# Review Sentiment

Classify product and app reviews as positive or negative. The project trains three classic text classifiers
(logistic regression, linear SVM, naive Bayes) on TF-IDF features, compares them, keeps the best one, lists the
reviews it gets wrong, and serves the model through a small web page and a JSON API.

**Stack:** Python, scikit-learn, pandas, Flask, pytest

## Important: use real data for real results

`data/sample_reviews.csv` is a **small synthetic toy dataset** made by `scripts/make_sample_data.py`. It only proves that
the code runs, and every model scores close to 100% on it because the reviews follow simple templates.
Do not quote those numbers. To get meaningful results, train on a real public dataset, for example the
"IMDB Dataset of 50K Movie Reviews" (columns `review`, `sentiment`) or a public Amazon reviews dataset:

```bash
python -m src.train --data path/to/IMDB_Dataset.csv --text-col review --label-col sentiment
```

Any CSV with a text column and a two-class label column works.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train          # trains, compares models, saves models/best_model.joblib
flask --app app run          # opens the demo at http://127.0.0.1:5000
pytest                       # runs the tests
```

API example:

```bash
curl -X POST localhost:5000/api/predict -H "Content-Type: application/json" -d '{"text":"Works perfectly, would buy again"}'
# {"confidence": 0.9, "label": "positive"}
```

Training writes these files to `models/`:

| File | Content |
| --- | --- |
| `results.csv` / `results.md` | Cross-validated F1 and test accuracy / F1 for each model |
| `errors.csv` | Test reviews the best model misclassified, for error analysis |
| `best_model.joblib` | The saved pipeline (TF-IDF plus classifier) |

## Results (fill this in after training on a real dataset)

| Model | CV macro F1 | Test accuracy | Test macro F1 |
| --- | --- | --- | --- |
| logistic_regression | | | |
| linear_svm | | | |
| naive_bayes | | | |

Add two or three sentences on what the errors in `errors.csv` have in common (sarcasm, negation, mixed reviews).
That analysis is what makes this project worth reading.

## How it works

1. `src/train.py` splits the data (stratified 80/20), tunes nothing yet, cross-validates each candidate on the training part,
   evaluates on the held-out test part and saves the best pipeline by macro F1.
2. `src/predict.py` returns the label and a confidence (probability, or a score based on the distance to the decision boundary for the SVM).
3. `app.py` loads the saved model once and serves `/` (web page) and `/api/predict` (JSON).

## Ideas to extend it

- Tune hyperparameters with `GridSearchCV`
- Add a small neural network (Keras) and compare it with the linear models
- Add a neutral class (three-class sentiment)
- Add Finnish reviews and compare results
- Add a confusion matrix plot to the README
- Deploy the demo and add the link here

## License

MIT
