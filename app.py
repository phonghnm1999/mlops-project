import numpy as np
from flask import Flask, request, jsonify, render_template
import mlflow.pyfunc

# =============================
# Load model từ Model Registry (Production)
# =============================
model_name = "DDM501c_best_model"
stage = "Production"

print(f" Đang load model '{model_name}' ở stage '{stage}' từ Model Registry...")
model = mlflow.pyfunc.load_model(model_uri=f"models:/{model_name}/{stage}")
print("  Model load thành công!")

NUM_FEATURES = 7 
app = Flask(__name__)

# =============================
# Hàm hỗ trợ tính toán
# =============================
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def predict_with_details(features: np.ndarray):
    """
    Trả về (pred_class:int, prob_per_class: np.ndarray[shape=(n_classes,)])
    """
    X = np.asarray(features, dtype=float).reshape(1, -1)

    pred = int(model.predict(X)[0])  # dự đoán lớp

    
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        scores = np.atleast_1d(scores).astype(float)
        if scores.ndim == 1:  # nhị phân
            p1 = _sigmoid(scores[0])
            proba = np.array([1 - p1, p1])
        else:  # đa lớp: softmax
            s = scores[0]
            e = np.exp(s - np.max(s))
            proba = e / e.sum()
    else:
        
        n_classes = 3
        proba = np.ones(n_classes) / n_classes

    return pred, np.asarray(proba, dtype=float)

# =============================
# Routes Flask
# =============================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Lấy input: JSON API hoặc form HTML
        if request.is_json:
            data = request.get_json()
            features = data.get("features")
        else:
            features = [request.form.get(f"feature{i}") for i in range(NUM_FEATURES)]

        # Ép sang float
        features = [float(x) for x in features]

        pred, proba = predict_with_details(features)
        n_classes = len(proba)
        labels = {i: f"Lớp {i}" for i in range(n_classes)}

        prob_table = [
            {"class": i, "label": labels[i], "prob": float(round(proba[i], 4))}
            for i in range(n_classes)
        ]

        # Nếu gọi từ form HTML
        if not request.is_json:
            return render_template(
                "result.html",
                features=features,
                prediction=pred,
                label=labels[pred],
                prob_table=prob_table
            )

        # Nếu gọi từ JSON API
        return jsonify({
            "prediction": pred,
            "label": labels[pred],
            "probabilities": prob_table
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)