# importing required libraries
from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from feature import FeatureExtraction
import warnings
import joblib
import inspect

# ── Load and validate model ──────────────────────────────────────────────────
model = joblib.load("model.joblib")

# Safety check: catch the "saved class instead of instance" bug immediately
if inspect.isclass(model):
    raise RuntimeError(
        "\n\nmodel.joblib contains the XGBClassifier CLASS, not a trained instance.\n"
        "   Please run:  python retrain.py\n"
        "   Then restart this app.\n"
    )

print(f"✅ Model loaded successfully: {type(model)}")

# ── Flask app ────────────────────────────────────────────────────────────────
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        url = request.form["url"]
        obj = FeatureExtraction(url)
        x = np.array(obj.getFeaturesList()).reshape(1, 30)

        y_pred = model.predict(x)[0]
        y_pro_phishing = model.predict_proba(x)[0, 0]
        y_pro_non_phishing = model.predict_proba(x)[0, 1]

        return render_template(
            'index.html',
            xx=round(y_pro_non_phishing, 2),
            url=url
        )

    return render_template("index.html", xx=-1)


if __name__ == "__main__":
    app.run(port=5501, host='localhost', debug=True)