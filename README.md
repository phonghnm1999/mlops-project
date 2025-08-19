# Hướng dẫn chạy dự án (PowerShell - Windows)

---

##  Quy trình chạy dự án

### Bước 1: Vào thư mục dự án
```powershell
cd C:\mlops_project
```

### Bước 2: Cài đặt thư viện

```powershell

pip install -r requirements.txt
```

### Bước 3: Train model + log vào MLflow
```powershell
python train.py
```

 Sau bước này:
- MLflow sẽ log các **runs** vào thư mục `mlruns/`.
- **Mô hình tốt nhất** sẽ được **đăng ký vào MLflow Model Registry** (tên `DDM501c_best_model`) và **chuyển stage Production**.
- Đồng thời lưu bản sao minh chứng tại `models/best_model.pkl`.

### Bước 4: Mở giao diện MLflow UI
> Mở **một cửa sổ PowerShell mới**, rồi chạy:
```powershell
cd C:\mlops_project
mlflow ui --port 5001
```
Sau đó mở trình duyệt vào:
```
http://127.0.0.1:5001
```
(Đây là MLflow Tracking UI để xem runs, metrics, artifacts…)

### Bước 5: Chạy Flask App (web demo)
> Quay lại **cửa sổ PowerShell đầu tiên** (nơi đã train model), chạy:
```powershell
python app.py
```
Flask app chạy tại:
```
http://127.0.0.1:8000
```

---

##  Ghi chú khớp với code
- `train.py` đặt `mlflow.set_tracking_uri("file:///C:/mlops_project/mlruns")` và `set_experiment("DDM501c_MLflow_Demo")` ⇒ khớp với cách mở UI ở Bước 4.
- `app.py` **luôn** load model từ **Model Registry/Production**:
  ```python
  mlflow.pyfunc.load_model("models:/DDM501c_best_model/Production")
  ```
- File `models/best_model.pkl` là **bản lưu minh chứng**, Flask **không** dùng file này để dự đoán.

---


##  Tóm tắt
1) `cd C:\mlops_project`  
2) (Tuỳ chọn) tạo & kích hoạt `.venv`, sau đó `pip install -r requirements.txt`  
3) `python train.py`  
4) Mở UI: `mlflow ui --port 5001` (cửa sổ khác)  
5) `python app.py` và truy cập `http://127.0.0.1:8000`
