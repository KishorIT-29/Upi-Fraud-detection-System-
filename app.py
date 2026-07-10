from pathlib import Path

from flask import Flask, render_template, request

from src.predict import load_model_artifact, predict_transaction

app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"), static_folder=str(Path(__file__).parent / "static"))

MODEL_ARTIFACT_PATH = Path(__file__).parent / "models" / "fraud_detection_model.pkl"


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        payload = {
            "step": int(request.form.get("step", 0)),
            "type": request.form.get("type", "PAYMENT"),
            "amount": float(request.form.get("amount", 0.0)),
            "oldbalanceOrg": float(request.form.get("oldbalanceOrg", 0.0)),
            "newbalanceOrig": float(request.form.get("newbalanceOrig", 0.0)),
            "oldbalanceDest": float(request.form.get("oldbalanceDest", 0.0)),
            "newbalanceDest": float(request.form.get("newbalanceDest", 0.0)),
        }
        model_bundle = load_model_artifact(MODEL_ARTIFACT_PATH)
        result = predict_transaction(payload, model_bundle)
    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
