"""
=============================================================================
APP DEMO — PlantCare AI
=============================================================================
Chạy: python app_demo/app_demo.py
Mở trình duyệt: http://localhost:7860
=============================================================================
"""

import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import gradio as gr

# ============================================================================
# CẤU HÌNH
# ============================================================================
PROJECT_DIR = r'C:\Mon Hoc\NhanDangMau\planvilage_project'
MODEL_DIR = os.path.join(PROJECT_DIR, 'models')
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
PROCESSED_DIR = os.path.join(PROJECT_DIR, 'data', 'processed')

# Load metadata
with open(os.path.join(OUTPUT_DIR, 'metadata.json'), 'r', encoding='utf-8') as f:
    metadata = json.load(f)

CLASS_NAMES_VN = metadata['class_names_vn']
RECOMMENDATIONS = metadata['recommendations']

# Lấy tên lớp từ thư mục train (đúng thứ tự ImageFolder)
CLASS_NAMES = sorted(os.listdir(os.path.join(PROCESSED_DIR, 'train')))
NUM_CLASSES = len(CLASS_NAMES)

# Mức độ nghiêm trọng
SEVERITY = {}
for cls in CLASS_NAMES:
    if 'healthy' in cls.lower():
        SEVERITY[cls] = ('🟢 Khỏe mạnh', '#27ae60')
    elif any(w in cls.lower() for w in ['late_blight', 'virus', 'mosaic']):
        SEVERITY[cls] = ('🔴 Nghiêm trọng', '#e74c3c')
    else:
        SEVERITY[cls] = ('🟡 Cần xử lý', '#f39c12')

# ============================================================================
# LOAD MODEL
# ============================================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Thử load EfficientNet trước, nếu không có thì load CNN
effnet_path = os.path.join(MODEL_DIR, 'efficientnet_b0_best.pth')
cnn_path = os.path.join(MODEL_DIR, 'custom_cnn_best.pth')

if os.path.exists(effnet_path):
    print("📦 Loading EfficientNet-B0...")
    model = models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    )
    model.load_state_dict(torch.load(effnet_path, map_location=device))
    MODEL_NAME = "EfficientNet-B0"
elif os.path.exists(cnn_path):
    print("📦 Loading Custom CNN...")
    class CustomCNN(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Dropout2d(0.25),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256 * 16, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
                nn.Linear(512, num_classes)
            )
        def forward(self, x):
            return self.classifier(self.features(x))
    model = CustomCNN(NUM_CLASSES)
    model.load_state_dict(torch.load(cnn_path, map_location=device))
    MODEL_NAME = "Custom CNN"
else:
    raise FileNotFoundError("Không tìm thấy model! Hãy chạy notebook 06 hoặc 07 trước.")

model = model.to(device)
model.eval()
print(f"✅ Loaded: {MODEL_NAME} on {device}")

# ============================================================================
# TRANSFORM
# ============================================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ============================================================================
# PREDICT FUNCTION
# ============================================================================
def predict(image):
    if image is None:
        return "Vui lòng upload ảnh lá cây", "", "", None
    
    # Preprocess
    img = Image.fromarray(image).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
    
    # Top 5 predictions
    top5_prob, top5_idx = torch.topk(probs, 5)
    
    # Main prediction
    pred_idx = top5_idx[0].item()
    pred_class = CLASS_NAMES[pred_idx]
    pred_conf = top5_prob[0].item()
    
    vn_name = CLASS_NAMES_VN.get(pred_class, pred_class)
    severity_text, severity_color = SEVERITY.get(pred_class, ('⚪ Không rõ', '#95a5a6'))
    recommendation = RECOMMENDATIONS.get(pred_class, 'Không có khuyến nghị.')
    
    # Format kết quả
    result_text = f"""
## 🌿 Kết quả phân tích

### Bệnh phát hiện: **{vn_name}**

| Thông tin | Chi tiết |
|-----------|----------|
| 📋 Tên bệnh | **{vn_name}** |
| 📊 Độ tin cậy | **{pred_conf*100:.1f}%** |
| ⚠️ Mức độ | **{severity_text}** |
| 🤖 Model | {MODEL_NAME} |

### 📊 Top 5 dự đoán:
"""
    for i in range(5):
        cls_name = CLASS_NAMES[top5_idx[i].item()]
        prob = top5_prob[i].item()
        vn = CLASS_NAMES_VN.get(cls_name, cls_name)
        bar = "█" * int(prob * 30)
        result_text += f"\n{i+1}. **{vn}** — {prob*100:.1f}% {bar}"
    
    # Khuyến nghị
    rec_text = f"""
## 💊 Khuyến nghị xử lý

{recommendation}
"""
    if 'healthy' in pred_class.lower():
        rec_text += "\n\n✅ Cây của bạn đang khỏe mạnh! Tiếp tục chăm sóc tốt."
    else:
        rec_text += "\n\n⚠️ **Lưu ý:** Nên tham khảo ý kiến chuyên gia nông nghiệp trước khi sử dụng thuốc."
    
    # Confidence dict cho Gradio label
    confidences = {}
    for i in range(5):
        cls_name = CLASS_NAMES[top5_idx[i].item()]
        vn = CLASS_NAMES_VN.get(cls_name, cls_name)
        confidences[vn] = float(top5_prob[i].item())
    
    return result_text, rec_text, confidences

# ============================================================================
# GRADIO INTERFACE
# ============================================================================
with gr.Blocks(
    title="🌿 PlantCare AI",
    theme=gr.themes.Soft(primary_hue="green"),
    css="""
    .main-title {text-align: center; color: #166534; margin-bottom: 0;}
    .sub-title {text-align: center; color: #6b7280; font-size: 14px; margin-top: 0;}
    """
) as demo:
    
    gr.Markdown("# 🌿 PlantCare AI")
    gr.Markdown("### Hệ thống phân loại bệnh cây trồng qua ảnh chụp điện thoại")
    gr.Markdown(f"*Model: {MODEL_NAME} | Device: {device} | {NUM_CLASSES} lớp bệnh | 3 loại cây (Cà chua, Khoai tây, Ớt chuông)*")
    
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(label="📸 Upload ảnh lá cây", type="numpy")
            predict_btn = gr.Button("🔍 Phân tích", variant="primary", size="lg")
            
            gr.Markdown("### 📝 Hướng dẫn")
            gr.Markdown("""
1. Chụp ảnh lá cây bằng điện thoại
2. Upload ảnh vào ô bên trên
3. Nhấn **Phân tích**
4. Xem kết quả + khuyến nghị xử lý
            """)
        
        with gr.Column(scale=2):
            result_output = gr.Markdown(label="Kết quả")
            rec_output = gr.Markdown(label="Khuyến nghị")
            label_output = gr.Label(label="📊 Phân bố xác suất", num_top_classes=5)
    
    predict_btn.click(
        fn=predict,
        inputs=[image_input],
        outputs=[result_output, rec_output, label_output]
    )
    
    # Ảnh mẫu
    gr.Markdown("### 🖼️ Thử với ảnh mẫu")
    
    # Tìm ảnh mẫu từ test set
    sample_images = []
    test_dir = os.path.join(PROCESSED_DIR, 'test')
    for cls_name in CLASS_NAMES[:5]:  # Lấy 5 lớp đầu
        cls_dir = os.path.join(test_dir, cls_name)
        if os.path.exists(cls_dir):
            imgs = os.listdir(cls_dir)
            if imgs:
                sample_images.append(os.path.join(cls_dir, imgs[0]))
    
    if sample_images:
        gr.Examples(
            examples=[[img] for img in sample_images],
            inputs=[image_input],
            label="Ảnh mẫu từ dataset"
        )

print("\n" + "=" * 50)
print("🌿 PlantCare AI Demo")
print("=" * 50)
print(f"Model: {MODEL_NAME}")
print(f"Device: {device}")
print(f"Classes: {NUM_CLASSES}")
print("=" * 50)

demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
