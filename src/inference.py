# src/inference.py

import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import os

# Import the model architecture
from CDCNs import CDCNpp

class DeepfakeDetector:
    def __init__(self, model_path, device=None):
        """
        Initialize the CDCNpp Deepfake Detector
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model architecture
        self.model = CDCNpp().to(self.device)
        
        # Load trained weights
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.eval()   # Set to evaluation mode
        
        print(f"Model loaded successfully from: {model_path}")
        
        # Face detector (OpenCV DNN)
        self.net = self._load_face_detector()
        
        # Image transforms (same as training)
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

    def _load_face_detector(self):
        """Load OpenCV DNN face detector"""
        prototxt = "deploy.prototxt"
        caffemodel = "res10_300x300_ssd_iter_140000.caffemodel"
        
        # Download if not exists
        if not os.path.exists(prototxt):
            import urllib.request
            print("Downloading face detector files...")
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt", 
                prototxt)
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel", 
                caffemodel)
        
        net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
        return net

    def detect_face(self, frame):
        """Detect and crop face from frame"""
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), 
                                    (104.0, 177.0, 123.0))
        self.net.setInput(blob)
        detections = self.net.forward()

        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                face = frame[max(0, startY):min(h, endY), max(0, startX):min(w, endX)]
                if face.size > 0:
                    return cv2.resize(face, (256, 256))
        
        # If no face detected, resize whole frame
        return cv2.resize(frame, (256, 256))

    def predict(self, video_path, max_frames=30):
        """
        Predict if video is Real or Fake
        Returns: probability of being FAKE, final prediction
        """
        cap = cv2.VideoCapture(video_path)
        fake_scores = []
        frame_count = 0
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Crop face
            face = self.detect_face(frame_rgb)
            
            # Convert to PIL and apply transforms
            face_pil = Image.fromarray(face)
            tensor = self.transform(face_pil).unsqueeze(0).to(self.device)
            
            # Inference
            with torch.no_grad():
                output = self.model(tensor)
                if isinstance(output, tuple):
                    output = output[0]
                if output.dim() > 2:
                    output = output.mean(dim=[1, 2])
                if output.dim() == 1:
                    output = output.unsqueeze(1)
                
                prob_fake = torch.sigmoid(output).item()
                fake_scores.append(prob_fake)
            
            frame_count += 1
        
        cap.release()
        
        # Average score
        avg_fake_prob = sum(fake_scores) / len(fake_scores) if fake_scores else 0.5
        prediction = "FAKE" if avg_fake_prob > 0.5 else "REAL"
        
        return avg_fake_prob, prediction

# =============== Example Usage ===============
if __name__ == "__main__":
    # Path to your best model
    MODEL_PATH = "../models/best_cdcn_epoch_49_auc_0.7132.pth"
    
    detector = DeepfakeDetector(MODEL_PATH)
    
    # Test on a video
    video_path = "test_video.mp4"
    prob, result = detector.predict(video_path, max_frames=20)
    
    print(f"Prediction: {result}")
    print(f"Fake Probability: {prob:.4f}")