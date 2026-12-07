# Enhanced YOLOv8 Vehicle Counter

A high-accuracy vehicle monitoring and counting system using YOLOv8 for detection and the SORT algorithm for tracking.


https://github.com/user-attachments/assets/f4585c12-087b-4cf3-9f5b-2f2c5fe8691c


## Features
- **Slanted Trigger Line**: Dynamically calculated crossing line that matches camera perspective.
- **Robust Crossing Logic**: Uses bottom-center (tire level) tracking and transition-based detection to ensure no vehicle is missed, even at high speeds.
- **Premium UI**: Real-time visualization with unique ID tracking, center-point indicators, and a persistent count display.
- **Bi-directional Counting**: Supports tracking vehicles moving in both directions across the line.

## Prerequisites
- Python 3.8+
- OpenCV
- Ultralytics (YOLOv8)
- cvzone
- numpy
- filterpy & scikit-image (for SORT)

## Setup
1. Clone the repository.
2. Install dependencies: `pip install ultralytics cvzone opencv-python filterpy scikit-image`
3. Run the counter: `python yoloWebcam.py`

## Credits
- **YOLOv8**: [Ultralytics](https://github.com/ultralytics/ultralytics)
- **SORT**: [Simple Online and Realtime Tracking](https://github.com/abewley/sort)
