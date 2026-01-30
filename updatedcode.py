from ultralytics import YOLO
import cv2
import pygame
from plyer import notification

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

drone_alert_shown = False  # To prevent repeated notifications

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to read frame from webcam.")
        break

    # Perform drone detection
    results = model(frame, conf=0.5)  # Confidence threshold of 0.5
    annotated_frame = results[0].plot()  # Annotate the frame

    max_width = 0  
    drone_detected = False  
    

    for detection in results[0].boxes.data:
        x1, y1, x2, y2, conf, cls = detection.tolist()
        width = x2 - x1  # Approximate distance using bounding box width
        max_width = max(max_width, width)  # Track the largest bounding box

    if max_width > 0:  # If a drone is detected
        volume = min(1.0, max(0.2, max_width / frame.shape[1]))  # Normalize volume
        pygame.mixer.music.load(alert_sound)  
        pygame.mixer.music.set_volume(volume)  
        pygame.mixer.music.play()  

        # Show Windows notification only if it hasn’t been shown recently
        if not drone_alert_shown:
            notification.notify(
                title="Drone Alert!",
                message="A drone has been detected nearby!",
                app_name="Drone Detector",
                timeout=5  # Notification disappears after 5 seconds
            )
            drone_alert_shown = True  # Prevent repeated notifications

        drone_detected = True  # Set detection flag

    else:
        # Reset alert flag when no drone is detected
        drone_alert_shown = False

    # Display the annotated frame (without any text overlay)
    cv2.imshow('Real-Time Drone Detection', annotated_frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()

print("Real-time drone detection stopped.")

