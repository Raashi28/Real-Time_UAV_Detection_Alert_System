from flask import Flask, render_template, Response
import cv2
import pygame
from ultralytics import YOLO
import threading

app = Flask(__name__)
model = YOLO('runs/detect/train8/weights/best.pt')  # Load trained model
cap = cv2.VideoCapture(0)
pygame.mixer.init()
alert_sound = "alert.wav"  # Path to your alert sound file

def detect_drones(frame):
    results = model(frame, conf=0.5)
    detected = False
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = box.conf[0].item()
            if conf > 0.5:
                detected = True
                distance = (x2 - x1) * (y2 - y1)  # Approximate size as distance
                volume = min(1.0, max(0.2, distance / 100000))  # Scale volume
                pygame.mixer.music.set_volume(volume)
                pygame.mixer.music.load(alert_sound)
                pygame.mixer.music.play()
    return results, detected

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        results, detected = detect_drones(frame)
        annotated_frame = results[0].plot()
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)