# CDCNpp Deepfake Detection - FaceForensics++

**State-of-the-art deepfake detection model** trained on the **FaceForensics++ (C23)** dataset using the **CDCNpp** architecture (CVPR 2020).

### Results
- **Best Validation AUC**: **0.7132** (Epoch 49)
- **Dataset**: FaceForensics++ (~18GB raw videos)
- **Framework**: PyTorch + Google Colab Pro+
- **Input**: Single cropped face frame (256×256)

### Model Performance
| Metric          | Value    |
|-----------------|----------|
| Best AUC        | 0.7132   |
| Final Val Acc   | ~85.07%  |

### Repository Contents
- Full training notebook (`notebooks/CDCNpp_Deepfake_Training_v1.ipynb`)
- Best trained models (`models/`)
- Face cropping using OpenCV DNN detector
- Clean inference script

### How to Use (Inference)

1. Clone the repo:
```bash
git clone https://github.com/yourusername/CDCNpp-Deepfake-Detection-FaceForensics.git
cd CDCNpp-Deepfake-Detection-FaceForensics

2. Install requirements:

Bashpip install -r requirements.txt

3. Run inference:

Pythonfrom src.inference import DeepfakeDetector

# Path to best model
MODEL_PATH = "models/best_cdcn_epoch_49_auc_0.7132.pth"

detector = DeepfakeDetector(MODEL_PATH)

# Test a video
prob, result = detector.predict("test_video.mp4", max_frames=20)

print(f"Prediction: {result}")
print(f"Fake Probability: {prob:.4f}")

Training Details
Architecture: CDCNpp (from official repo)
Optimizer: AdamW
Loss: BCEWithLogitsLoss + pos_weight for class imbalance
Best model saved based on Validation AUC
Future Work

Ensemble with other models (DeepAE project coming soon)
Video-level inference
Real-time demo

Trained by Abeera Javed