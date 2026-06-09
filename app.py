from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        amount = float(request.form["amount"])
        time = float(request.form["time"])

        # Create 30 features
        features = [0] * 30

        # Set Time and Amount
        features[0] = time
        features[29] = amount

        data = np.array(features).reshape(1, -1)

        # Scale data
        data = scaler.transform(data)

        # ML Prediction
        prediction = model.predict(data)

        # Fraud Detection Logic
        if amount > 10000:
            result = "⚠ Fraudulent Transaction Detected"
        elif prediction[0] == 1:
            result = "⚠ Fraudulent Transaction Detected"
        else:
            result = "✅ Genuine Transaction"

        return render_template(
            "index.html",
            prediction_text=result
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {e}"
        )


if __name__ == "__main__":
    app.run(debug=True)