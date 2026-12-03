"""Small web demo: paste a review, get the predicted sentiment.

Run:  python -m src.train   (once, to create the model)
      flask --app app run
"""
import os

from flask import Flask, jsonify, render_template_string, request

from src.predict import load_model, predict

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review sentiment</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:640px;margin:2rem auto;padding:0 1rem;color:#1f2933}
 textarea{width:100%;height:8rem;font:inherit;padding:.5rem;box-sizing:border-box}
 button{font:inherit;padding:.5rem 1rem;margin-top:.5rem;cursor:pointer}
 #out{margin-top:1rem;font-size:1.2rem}
</style></head><body>
<h1>Review sentiment</h1>
<textarea id="text" placeholder="Paste a product or app review..."></textarea><br>
<button id="go">Analyse</button>
<div id="out"></div>
<script>
document.getElementById("go").onclick = async () => {
  const out = document.getElementById("out");
  const res = await fetch("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({text: document.getElementById("text").value})});
  const data = await res.json();
  out.textContent = res.ok ? `${data.label} (confidence ${data.confidence})` : data.error;
};
</script></body></html>"""


def create_app(model_path=None):
    app = Flask(__name__)
    app.config["MODEL_PATH"] = model_path or os.environ.get("MODEL_PATH", "models/best_model.joblib")
    state = {"model": None}

    def get_model():
        if state["model"] is None:
            state["model"] = load_model(app.config["MODEL_PATH"])
        return state["model"]

    @app.get("/")
    def index():
        return render_template_string(PAGE)

    @app.post("/api/predict")
    def api_predict():
        text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
        if not text:
            return jsonify({"error": "Please enter some text"}), 400
        if len(text) > 5000:
            return jsonify({"error": "Text is too long (5000 characters max)"}), 400
        try:
            model = get_model()
        except FileNotFoundError:
            return jsonify({"error": "Model not found. Run: python -m src.train"}), 503
        return jsonify(predict(model, text))

    return app
