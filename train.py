import os
import json
import pickle
import mlflow
import mlflow.sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA

# =============================
# Cấu hình MLflow local
# =============================
mlflow.set_tracking_uri("file:///C:/mlops_project/mlruns")
mlflow.set_experiment("DDM501c_MLflow_Demo")

# =============================
# Tạo dữ liệu
# =============================
X, y = make_classification(
    n_samples=300, n_features=7, n_informative=3, n_classes=3, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# PCA plot (log vào MLflow)
# =============================
with mlflow.start_run(run_name="PCA_Visualization"):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    plt.figure(figsize=(6, 4))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette="Set2")
    plt.title("Biểu diễn dữ liệu bằng PCA")
    plt.savefig("pca_plot.png")
    mlflow.log_artifact("pca_plot.png")
    plt.close()
    mlflow.end_run()

# =============================
# Danh sách mô hình
# =============================
models = {
    "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42),
    "LogisticRegression": LogisticRegression(max_iter=200),
    "SVC": SVC(kernel="linear", probability=True),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "DecisionTree": DecisionTreeClassifier(max_depth=4, random_state=42),
}

results = []

# Gọi autolog một lần
mlflow.sklearn.autolog()

# =============================
# Train và log MLflow
# =============================
for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        # In kết quả từng mô hình
        print(f"{name}: Accuracy = {acc:.4f}")

        # Log accuracy
        mlflow.log_metric("accuracy", acc)

        # Ma trận nhầm lẫn
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(4, 3))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=[f"Class {i}" for i in range(len(set(y)))],
            yticklabels=[f"Class {i}" for i in range(len(set(y)))],
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel("Thực tế")
        plt.xlabel("Dự đoán")
        cm_filename = f"cm_{name}.png"
        plt.savefig(cm_filename)
        mlflow.log_artifact(cm_filename)
        plt.close()

        results.append((name, acc, model))

# =============================
# In bảng tổng hợp kết quả
# =============================
df_results = pd.DataFrame(results, columns=["Model", "Accuracy", "ModelObject"])
print("\n===== Kết quả tổng hợp =====")
print(df_results[["Model", "Accuracy"]].to_string(index=False))

# =============================
# Chọn mô hình tốt nhất
# =============================
best_model_row = df_results.iloc[df_results["Accuracy"].idxmax()]
best_model_name = best_model_row["Model"]
best_model_acc = best_model_row["Accuracy"]
best_model = best_model_row["ModelObject"]

print(f"\nMô hình tốt nhất: {best_model_name} với Accuracy = {best_model_acc:.4f}")

# Lưu mô hình tốt nhất
os.makedirs("models", exist_ok=True)
best_model_path = "models/best_model.pkl"
with open(best_model_path, "wb") as f:
    pickle.dump(best_model, f)
with mlflow.start_run(run_name="best_model_register") as run:
# Log mô hình với registered_model_name
    mlflow.sklearn.log_model(
    sk_model=best_model,
    artifact_path="best_model",
    registered_model_name="DDM501c_best_model"
)

run_id = run.info.run_id
print(f"Best model logged with run_id={run_id}")

    # Tự động chuyển phiên bản mới nhất sang Production
client = MlflowClient()
latest = client.get_latest_versions("DDM501c_best_model", stages=["None"])[0]
client.transition_model_version_stage(
        name="DDM501c_best_model",
        version=latest.version,
        stage="Production",
        archive_existing_versions=True
    )
print("Best model registered and moved to Production stage.")
# Log best model vào MLflow
#with mlflow.start_run(run_name="Best_Model"):
#    mlflow.log_param("best_model_name", best_model_name)
#    mlflow.log_metric("best_model_accuracy", best_model_acc)
#    mlflow.log_artifact(best_model_path)
#    mlflow.sklearn.log_model(best_model, "best_model")
#    mlflow.end_run()

#print("\nĐã lưu best_model.pkl và log vào MLflow.")
