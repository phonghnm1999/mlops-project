# Đề cương báo cáo Word

## 1. Mục tiêu
- Xây dựng pipeline MLOps cơ bản:
  - Sinh dữ liệu synthetic bằng `make_classification`.
  - Huấn luyện nhiều mô hình phân loại cơ bản.
  - Log kết quả vào MLflow.
  - Chọn mô hình tốt nhất và đăng ký vào Model Registry.
  - Flask app load model từ **Registry/Production** để dự đoán.

## 2. Dữ liệu
- Sinh bằng `sklearn.datasets.make_classification` (n_samples=300, n_features=7).
- Chia train/test 80/20.

## 3. Mô hình
- LogisticRegression, RandomForest, SVC, KNN, DecisionTree.
- Train với tham số cố định.
- So sánh bằng **accuracy**.

## 4. MLflow
- Log params/metrics/artifacts (PCA plot, confusion matrix).
- Chọn model tốt nhất (theo accuracy).
- Đăng ký model vào Registry với tên `DDM501c_best_model`.
- Chuyển stage thành **Production**.

## 5. Ứng dụng Flask
- Luôn load model từ Registry stage Production:
  ```python
  mlflow.pyfunc.load_model("models:/DDM501c_best_model/Production")
  ```
- Giao diện nhập 7 feature và trả về class dự đoán + xác suất.

## 6. Cách chạy
```powershell
python train.py
mlflow ui --backend-store-uri ./mlruns --port 5001
python app.py
```
Mở [http://localhost:8000](http://localhost:8000).

## 7. Screenshot cần chụp
- MLflow UI: danh sách runs, run tốt nhất, artifacts.  
- Model Registry: `DDM501c_best_model` ở stage Production.  
- Flask app: trước và sau khi dự đoán.  

## 8. Kết luận
- Mô hình tốt nhất: DecisionTree (ví dụ).  
- Pipeline đã đầy đủ: train, log, chọn best, Registry, Flask.  
- Hướng phát triển: thêm XGBoost/LightGBM, Docker hóa, CI/CD.
