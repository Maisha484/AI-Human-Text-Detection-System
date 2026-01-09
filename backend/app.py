from __future__ import annotations

import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

# ======================
# CONFIG
# ======================
APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "models" / "ai_detector_pipeline.pkl"

app = Flask(__name__)
CORS(app)

_model = None


# ======================
# LOAD MODEL (LAZY)
# ======================
def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run `python train_model.py` first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


# ======================
# UTILS
# ======================
def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def text_stats(text: str):
    clean = basic_clean(text)
    words = clean.split() if clean else []
    return {
        "char_count": len(clean),
        "word_count": len(words),
        "sentence_hint": max(
            1,
            clean.count(".") + clean.count("!") + clean.count("?")
        ) if clean else 0,
    }


# ======================
# ROUTES
# ======================
@app.get("/health")
def health():
    return jsonify({
        "ok": True,
        "model_loaded": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
    })


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = basic_clean(data.get("text", ""))

    if len(text) < 40:
        return jsonify({
            "error": "Please provide at least 40 characters of text."
        }), 400

    model = load_model()

    # label: 1 = AI, 0 = Human
    ai_prob = float(model.predict_proba([text])[0][1])

    return jsonify({
        "label": "AI-generated" if ai_prob >= 0.5 else "Human-written",
        "ai_probability": round(ai_prob, 4),
        "human_probability": round(1 - ai_prob, 4),
        **text_stats(text)
    })


# ======================
# RUN
# ======================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
