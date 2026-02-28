import os
import threading
import time

import cv2
import numpy as np
import supervision as sv
from dotenv import load_dotenv

# Use Roboflow Inference instead of ultralytics YOLO
from inference import get_model

# Load environment variables from .env file
load_dotenv()
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")


class PingPongVision:
    def __init__(
        self, model_id="table-tennis-ahs7k/1", video_path=None, commentator=None
    ):
        # Dynamically fetch the custom model from Roboflow Universe
        self.model = get_model(model_id=model_id, api_key=ROBOFLOW_API_KEY)
        self.video_path = video_path
        self.commentator = commentator

        # Supervision helps draw the boxes easily with Roboflow
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()

        # Kalman Filter 초기화 (x, y 좌표와 속도 dx, dy 예측)
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf_initialized = False
        self.missed_frames = 0
        self.max_missed_frames = 15  # 공을 놓쳤을 때 몇 프레임까지 궤적을 예측할지 설정

        # 궤적을 그리기 위한 리스트 저장
        self.trajectory = []
        self.max_trajectory_len = 30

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

            # 1. Run Roboflow inference
            results = self.model.infer(frame)[0]

            # 2. Convert to Supervision Detections for easy handling
            detections = sv.Detections.from_inference(results)

            # 3. 테이블 영역 및 플레이어/탁구채 영역 찾기
            table_rect = None
            max_table_area = 0
            player_rects = []

            for i in range(len(detections)):
                cls_name = detections.data["class_name"][i].lower()
                x1, y1, x2, y2 = detections.xyxy[i]

                if cls_name in ["table", "table tennis"]:
                    area = (x2 - x1) * (y2 - y1)
                    if area > max_table_area:
                        max_table_area = area
                        table_rect = (x1, y1, x2, y2)
                elif cls_name in ["person", "player", "racket", "paddle", "bat"]:
                    # 플레이어나 탁구채의 위치를 저장 (공이 맞는(Hit) 순간을 감지하기 위함)
                    player_rects.append((x1, y1, x2, y2))

            # 4. Extract and filter data (Sense)
            mask = []
            best_ball = None
            best_ball_conf = -1

            for i in range(len(detections)):
                x1, y1, x2, y2 = detections.xyxy[i]
                cls_name = detections.data["class_name"][i]
                conf = detections.confidence[i]
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                valid = True
                if cls_name == "ball":
                    # 필터 1: 너무 높거나 낮거나 너무 큰 객체 필터링 (천장 조명 등)
                    if cy < 350 or cy > 900 or (x2 - x1) > 150 or (y2 - y1) > 150:
                        valid = False

                    # 필터 2: 테이블 영역 기반 필터링
                    # 공은 테이블 위로 튀어오르므로 Y 좌표는 위쪽으로 여유 공간(300px)을 더 많이 줍니다.
                    if table_rect and valid:
                        tx1, ty1, tx2, ty2 = table_rect
                        if (
                            cx < tx1 - 200
                            or cx > tx2 + 200
                            or cy < ty1 - 300
                            or cy > ty2 + 100
                        ):
                            valid = False

                    if valid and conf > best_ball_conf:
                        best_ball_conf = conf
                        best_ball = (cx, cy, x1, y1, x2, y2)

                mask.append(valid)

                if valid:
                    pass  # 유효한 객체는 화면에 네모 박스가 그려지도록 마스크에 True 저장

            # Apply the mask to drop the false positives (lights, outside table balls)
            filtered_detections = detections[mask]

            annotated_frame = frame.copy()

            # 5. Kalman Filter를 이용한 공 궤적 예측 및 보정
            predicted_cx, predicted_cy = None, None

            if best_ball is not None:
                # 진짜 공을 찾은 경우: 칼만 필터 보정 (Correct)
                cx, cy, bx1, by1, bx2, by2 = best_ball
                measured = np.array(
                    [[np.float32(cx)], [np.float32(cy)]], dtype=np.float32
                )

                if not self.kf_initialized:
                    # 필터 초기화
                    self.kf.statePre = np.array(
                        [[np.float32(cx)], [np.float32(cy)], [0.0], [0.0]],
                        dtype=np.float32,
                    )
                    self.kf.statePost = np.array(
                        [[np.float32(cx)], [np.float32(cy)], [0.0], [0.0]],
                        dtype=np.float32,
                    )
                    self.kf.errorCovPre = np.eye(4, dtype=np.float32)
                    self.kf.errorCovPost = np.eye(4, dtype=np.float32)
                    self.kf_initialized = True
                else:
                    self.kf.correct(measured)

                prediction = self.kf.predict()
                predicted_cx, predicted_cy = (
                    int(prediction[0, 0]),
                    int(prediction[1, 0]),
                )
                self.missed_frames = 0
            else:
                # 공을 놓친 경우: 칼만 필터 예측 (Predict)
                if self.kf_initialized:
                    prediction = self.kf.predict()
                    predicted_cx, predicted_cy = (
                        int(prediction[0, 0]),
                        int(prediction[1, 0]),
                    )
                    self.missed_frames += 1

                    # 충돌(Hit) 감지: 예측된 공이 사람이나 탁구채 영역 안에 들어갔는지 확인
                    hit_detected = False
                    for px1, py1, px2, py2 in player_rects:
                        if px1 <= predicted_cx <= px2 and py1 <= predicted_cy <= py2:
                            hit_detected = True
                            break

                    # 공을 너무 오래 놓치거나, 탁구채/사람에게 맞아서 궤적이 급변할 것으로 예상될 때 초기화
                    if self.missed_frames > self.max_missed_frames or hit_detected:
                        self.kf_initialized = False
                        self.trajectory.clear()
                        predicted_cx, predicted_cy = None, None
                        if hit_detected:
                            print(
                                "[Event] Ball hit the player/racket! Resetting trajectory."
                            )
                            if self.commentator:
                                self.commentator.add_event(
                                    "Hit", "Player hit the ball!"
                                )

            # 6. 화면 그리기 (Draw bounding boxes and predictions)
            labels = [
                f"{filtered_detections.data['class_name'][i]} {filtered_detections.confidence[i]:.2f}"
                for i in range(len(filtered_detections))
            ]
            annotated_frame = self.box_annotator.annotate(
                scene=annotated_frame, detections=filtered_detections
            )
            annotated_frame = self.label_annotator.annotate(
                scene=annotated_frame, detections=filtered_detections, labels=labels
            )

            # 예측된 공의 위치를 노란색 원과 텍스트로 표시 및 궤적 그리기
            if (
                self.kf_initialized
                and predicted_cx is not None
                and predicted_cy is not None
            ):
                # 궤적 리스트에 현재 예측된 (혹은 보정된) 위치 추가
                self.trajectory.append((predicted_cx, predicted_cy))
                if len(self.trajectory) > self.max_trajectory_len:
                    self.trajectory.pop(0)

                # 궤적 선 그리기
                for j in range(1, len(self.trajectory)):
                    pt1 = self.trajectory[j - 1]
                    pt2 = self.trajectory[j]
                    cv2.line(annotated_frame, pt1, pt2, (0, 255, 255), 2)

                cv2.circle(
                    annotated_frame, (predicted_cx, predicted_cy), 12, (0, 255, 255), -1
                )
                cv2.putText(
                    annotated_frame,
                    "Predicted Ball",
                    (predicted_cx - 40, predicted_cy - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
            else:
                self.trajectory.clear()

            # 7. Yield frame for streaming
            ret, buffer = cv2.imencode(".jpg", annotated_frame)
            if ret:
                frame_bytes = buffer.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )

            time.sleep(0.03)

        cap.release()
