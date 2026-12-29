import cv2
from ultralytics import YOLO
import time

# ==============================
# Load your trained YOLOv8 model
# ==============================
MODEL_PATH = "/Users/rahulviswanath/GAUSSIANEVERGR/runs/classify/evergreen/weights/best.pt"
model = YOLO(MODEL_PATH)

# ==============================
# Start webcam
# ==============================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

print("✅ Webcam running. Press Q to quit.")

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO inference
    results = model(frame, imgsz=224)

    # Get top prediction
    probs = results[0].probs
    class_id = probs.top1
    confidence = float(probs.top1conf)
    label = model.names[class_id]

    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    # Display prediction + FPS
    text = f"{label} ({confidence:.1%}) | FPS: {fps:.1f}"
    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    # Show frame
    cv2.imshow("EverGreen Webcam", frame)

    # Quit on Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# Cleanup
# ==============================
cap.release()
cv2.destroyAllWindows()