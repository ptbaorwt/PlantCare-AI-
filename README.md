# 🌿 PlantCare AI — Hệ thống phân loại bệnh cây trồng

Đồ án môn **Nhận dạng mẫu (Pattern Recognition)** — Ứng dụng AI hỗ trợ nông dân Việt Nam phát hiện bệnh cây trồng qua ảnh chụp điện thoại.

## 📊 Kết quả

| Model | Type | Accuracy | F1-Score |
|-------|------|----------|----------|
| **EfficientNet-B0** | Deep Learning (Transfer Learning) | **~95%+** | **~95%+** |
| Custom CNN | Deep Learning | ~93% | ~93% |
| Random Forest | Machine Learning | ~85-90% | ~85-90% |
| SVM | Machine Learning | ~80-88% | ~80-88% |

## 📥 Tải về & Chạy

### Cách 1: Clone + Tải data (chạy từ đầu)
```bash
git clone https://github.com/TEN-BAN/PlantCare-AI.git
cd PlantCare-AI
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install scikit-learn opencv-python matplotlib seaborn pillow tqdm joblib jupyter gradio
```
Tải [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) → giải nén vào `data/raw/PlantVillage/`
Chạy lần lượt notebook 01 → 08.

### Cách 2: Tải đầy đủ (có sẵn data + model, chạy ngay)
📦 **[Tải toàn bộ project từ Google Drive](THAY_LINK_GOOGLE_DRIVE_VÀO_ĐÂY)**

Giải nén → mở VS Code → chạy notebook hoặc app demo ngay.

## 🌱 Hỗ trợ

- **3 loại cây:** Cà chua, Khoai tây, Ớt chuông
- **15 lớp bệnh** (bao gồm trạng thái khỏe mạnh)
- **~19,000 ảnh** từ PlantVillage Dataset

## 🗂️ Cấu trúc dự án

```
planvilage_project/
├── data/
│   ├── raw/PlantVillage/            # Dataset gốc (tải từ Kaggle hoặc Drive)
│   └── processed/                   # Sau khi chia train/val/test
├── notebooks/
│   ├── 01_split_data.ipynb          # Chia dữ liệu
│   ├── 02_eda.ipynb                 # Phân tích dữ liệu (EDA)
│   ├── 03_feature_extraction.ipynb  # Trích xuất HOG, Color Histogram
│   ├── 04_random_forest.ipynb       # Train Random Forest
│   ├── 05_svm.ipynb                 # Train SVM
│   ├── 06_custom_cnn.ipynb          # Train Custom CNN
│   ├── 07_efficientnet.ipynb        # Train EfficientNet-B0 (model chính)
│   └── 08_comparison.ipynb          # So sánh tổng hợp
├── models/                          # Model weights (checkpoint)
├── output/                          # Biểu đồ + kết quả JSON
├── app_demo/
│   └── app_demo.py                  # Gradio web demo
├── .gitignore
└── README.md
```

## 🚀 Chạy Demo

```bash
python app_demo/app_demo.py
# Mở http://localhost:7860
```

Upload ảnh lá cây → Nhận kết quả phân loại + khuyến nghị xử lý bệnh.

## 🛠️ Công nghệ

- **ML/DL:** Python, PyTorch, Scikit-learn, OpenCV
- **Models:** EfficientNet-B0, Custom CNN, Random Forest, SVM
- **Features:** HOG, Color Histogram (HSV)
- **Demo:** Gradio
- **GPU:** NVIDIA RTX 3050 (CUDA)

## 📝 Pipeline

```
Machine Learning:   Ảnh → HOG + Color Histogram → Random Forest / SVM → Kết quả
Deep Learning:      Ảnh → CNN / EfficientNet (tự học features) → Kết quả
```

## 📚 Dataset

[PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) — 54,000+ ảnh, 38 lớp. Dự án sử dụng subset 15 lớp trên 3 loại cây phổ biến tại Việt Nam.

## 👤 Thông tin

- **Môn học:** Nhận dạng mẫu (Pattern Recognition)
- **Năm học:** 2025–2026
