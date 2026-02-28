import threading
import time

import cv2
from ultralytics import YOLO


class PingPongVision:
    def __init__(self, model_path="yolov8n.pt", video_path=None):
        self.model = YOLO(model_path)
        self.video_path = video_path

    def generate_frames(self, stop_event: threading.Event):
        if self.video_path:
            cap = cv2.VideoCapture(self.video_path)
        else:
            # Fallback to webcam if no video path is provided (for testing purposes)
            cap = cv2.VideoCapture(0)

        while not stop_event.is_set():
            success, frame = cap.read()

            if not success:
                if self.video_path:
                    # Loop video
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            # 1. Run YOLO inference
            # classes=[0, 32, 60] filters for person, sports ball, and dining table
            results = self.model(frame, classes=[0, 32, 60], verbose=False)

            # 2. Extract and print data (Sense)
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    cls_id = int(box.cls[0].item())
                    cls_name = self.model.names[cls_id]

                    if cls_name in ["person", "sports ball"]:
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        print(
                            f"[{cls_name}] Center: ({cx:.1f}, {cy:.1f}) | Box: {x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}"
                        )

            # 3. Draw bounding boxes
            annotated_frame = results[0].plot()

            # 4. Yield frame for streaming
            ret, buffer = cv2.imencode(".jpg", annotated_frame)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )

            time.sleep(0.03)

        cap.release()
