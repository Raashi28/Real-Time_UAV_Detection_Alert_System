from ultralytics import YOLO
import os

# Load the trained YOLO model
model = YOLO("runs/detect/train8/weights/best.pt")

# Path to the image for detection
image_path = "C:/Users/Ritesh/Desktop/Project/droneimage2.jpg"

# Verify if the image exists before running detection
if os.path.exists(image_path):
    print(f"✅ Image found: {image_path}")
    results = model.predict(source=image_path, conf=0.5, save=True)
    print("✅ Inference Complete! Check the results in 'runs/detect/predict'")
else:
    print(f"❌ ERROR: Image not found at {image_path}. Please check the file path.")
