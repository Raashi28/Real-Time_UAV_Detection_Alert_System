import cv2
import pygame
from ultralytics import YOLO
import time

# Initialize pygame mixer for playing sound
pygame.mixer.init()
alert_sound = "alert.wav"  # Ensure this file is in the same directory as the script

# Load YOLO model with the correct path to the trained weights
model = YOLO('runs/detect/train8/weights/best.pt')  # Update with your trained model path

# Open webcam (camera index 0 by default)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Unable to access the webcam.")
    exit()

print("Starting real-time drone detection. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to read frame from webcam.")
        break

    # Perform drone detection
    results = model(frame, conf=0.3)  # Lowered confidence threshold to 0.3
    annotated_frame = results[0].plot()  # Annotate the frame

    # Check detected objects and their distances (bounding box size as an approximation)
    for detection in results[0].boxes.data:
        x1, y1, x2, y2, conf, cls = detection.tolist()
        width = x2 - x1  # Approximate distance using bounding box width

        # Set volume based on the bounding box size (larger box -> closer drone -> louder sound)
        volume = min(1.0, max(0.2, width / frame.shape[1]))  # Normalize volume
        pygame.mixer.music.set_volume(volume)

        # Play alert sound if not already playing
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.load(alert_sound)
            pygame.mixer.music.play()
            # Ensure the script waits for the sound to finish playing
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)

    # Display the annotated frame
    cv2.imshow('Real-Time Drone Detection', annotated_frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()

print("Real-time drone detection stopped.")
 