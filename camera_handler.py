import cv2
import threading

camera = cv2.VideoCapture(0)
frame_lock = threading.Lock()
current_frame = None

def update_frames():
    global current_frame
    while True:
        success, frame = camera.read()
        if not success:
            continue
        with frame_lock:
            current_frame = frame.copy()

def get_current_frame():
    with frame_lock:
        return current_frame.copy() if current_frame is not None else None

# Tự chạy khi import
threading.Thread(target=update_frames, daemon=True).start()