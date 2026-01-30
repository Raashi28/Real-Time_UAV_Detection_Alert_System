from ultralytics import YOLO

# Define model and dataset paths
MODEL_PATH = "yolov8n.pt"  # You can change this to 'yolov8s.pt', 'yolov8m.pt', etc.
DATASET_PATH = "C:/Users/Ritesh/Desktop/Project/drone_dataset/data.yaml"

# Load the YOLO model
model = YOLO(MODEL_PATH)

# Train the model
model.train(
    data=DATASET_PATH,
    epochs=50,  # You can increase or decrease the number of epochs
    batch=16,   # Adjust based on your system's capability
    imgsz=640,  # Image size for training
    device="cpu"  # Change to "cuda" if you have a GPU
)

print("✅ Training complete! Check results in the runs/ folder.")
