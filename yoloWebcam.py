import cv2
import cvzone
import math
import numpy as np
from sort import *
from ultralytics import YOLO

VIDEO_PATH = "./videos/188613-883402208_tiny.mp4"
OUTPUT_PATH = "./videos/output.mp4"
MASK_PATH = "./videos/mask.png"
MODEL_PATH = "Weights/yolov8n.pt"
CLASSES_TO_DETECT = ["car", "truck", "bus"]


cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
out = None
model = YOLO(MODEL_PATH)
tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
mask = cv2.imread(MASK_PATH)

totalCount = []
track_history = {}  # {id: last_y_pos}
mask_ready = None
line_params = None  # Stores [y_left, y_right, width, height]

while True:
    success, img = cap.read()
    if not success:
        break

    # Initialize dynamic limits once
    if line_params is None:
        h, w = img.shape[:2]
        out = cv2.VideoWriter(
            OUTPUT_PATH,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )
        y_left = int(h * 0.75)
        y_right = int(h * 0.50)
        line_params = [y_left, y_right, w, h]
        if mask is not None:
            mask_ready = cv2.resize(mask, (w, h))
        else:
            mask_ready = np.ones((h, w, 3), dtype=np.uint8) * 255

    imgRegion = cv2.bitwise_and(img, mask_ready)

    # Detections
    results = model(imgRegion, stream=True)
    detections = np.empty((0, 5))

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding Box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1

            # Confidence
            conf = math.ceil((box.conf[0] * 100)) / 100
            # Class Name
            cls = int(box.cls[0])
            currentClass = model.names[cls]

            if currentClass in CLASSES_TO_DETECT and conf > 0.3:
                currentArray = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, currentArray))

    # Tracker Update
    resultsTracker = tracker.update(detections)

    # Draw Slanted Trigger Line
    y_l, y_r, w_f, h_f = line_params
    cv2.line(img, (0, y_l), (w_f, y_r), (0, 0, 255), 2)

    for result in resultsTracker:
        x1, y1, x2, y2, id = result
        x1, y1, x2, y2, id = int(x1), int(y1), int(x2), int(y2), int(id)
        w, h = x2 - x1, y2 - y1
        
        # Tracking Point: Bottom-Center (Tires/Ground)
        cx, cy_bottom = x1 + w // 2, y2
        cv2.circle(img, (cx, cy_bottom), 5, (255, 0, 255), cv2.FILLED)

        # Robust Crossing Logic
        # Calculate expected Y at the current horizontal position (cx)
        y_line_target = y_l + (y_r - y_l) * (cx / w_f)
        
        # Get previous position
        if id in track_history:
            prev_cy_bottom = track_history[id]
            
            # Detect transition from above to below (Downbound)
            if prev_cy_bottom < y_line_target <= cy_bottom:
                if id not in totalCount:
                    totalCount.append(id)
                    # Visual feedback: Flash line green
                    cv2.line(img, (0, y_l), (w_f, y_r), (0, 255, 0), 5)
            # Detect transition from below to above (Upbound)
            elif prev_cy_bottom > y_line_target >= cy_bottom:
                if id not in totalCount:
                    totalCount.append(id)
                    cv2.line(img, (0, y_l), (w_f, y_r), (0, 255, 0), 5)

        # Update history
        track_history[id] = cy_bottom

        # UI: Bounding Box and ID
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))
        cvzone.putTextRect(img, f'ID: {id}', (max(0, x1), max(35, y1)), 
                          scale=1, thickness=1, offset=3)

    # UI: Total Count Display
    cvzone.putTextRect(img, f' Total Vehicles: {len(totalCount)} ', (15, 30), 
                      scale=1, thickness=1, offset=5, colorR=(0, 0, 0))

    if out is not None:
        out.write(img)

    cv2.imshow("Traffic Monitoring & Counting", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
if out is not None:
    out.release()
cv2.destroyAllWindows()
