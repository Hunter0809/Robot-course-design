from ultralytics import YOLO
import time
import cv2
from cv2 import getTickCount, getTickFrequency
model = YOLO("best_ncnn_model")

cap = cv2.VideoCapture(0)  # Open default camera

while cap.isOpened():
    loop_start = getTickCount()
    ret, frame = cap.read()
    
    if ret:
        results = model(frame,imgsz=640)
    annotated = results[0].plot()
    
    loop_time = getTickCount() - loop_start
    total_time = loop_time / getTickFrequency()
    FPS = 1 / total_time
    fps_text = f"FPS: {FPS:.2f}"
    
    cv2.putText(annotated, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("YOLOv13 NCNN Real-time Detection", annotated)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

