from flask import Flask, render_template, request
import pickle, json
import numpy as np

app = Flask(__name__)

# Load model
with open("model/rf_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/meta.json", "r") as f:
    meta = json.load(f)

features = meta["features"]

@app.route("/")
def index():
    return render_template("index.html", features=features)

@app.route("/predict", methods=["POST"])
def predict():
    data = [float(request.form[feature]) for feature in features]
    arr = np.array(data).reshape(1, -1)

    pred = model.predict(arr)[0]
    result = "⚠️ High Risk: Rockfall Likely!" if pred == 1 else "✅ Low Risk: Safe Conditions"

    return render_template("result.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
