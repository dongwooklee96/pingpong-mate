import threading
import time

import numpy as np
from api.routes import AppState, setup_routes
from llm.commentator import MatchCommentator
from reachy_mini import ReachyMini, ReachyMiniApp
from reachy_mini.utils import create_head_pose
from vision.detector import PingPongVision


class HelloWorld(ReachyMiniApp):
    custom_app_url: str | None = "http://0.0.0.0:8042"
    request_media_backend: str | None = "default"

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event):
        t0 = time.time()

        # 1. State Management
        state = AppState()

        # 1.5 Commentator Setup
        commentator = MatchCommentator()
        commentator.set_reachy(reachy_mini)

        # 2. Vision Setup
        video_path = "/Users/dwlee/Documents/github/reachy_mini/hello_world/hello_world/static/videos/play_video1.mp4"
        vision_handler = PingPongVision(video_path=video_path, commentator=commentator)

        # 비전 감지를 /video_feed 접속 여부와 무관하게 항상 백그라운드에서 실행
        def _run_vision():
            for _ in vision_handler.generate_frames(stop_event):
                pass

        vision_thread = threading.Thread(target=_run_vision, daemon=True)
        vision_thread.start()

        # 3. API Routes Setup
        setup_routes(self.settings_app, state, vision_handler, stop_event)

        # 4. Main Control Loop
        dummy_events = [
            ("Cut", "예리한 커트로 공의 회전을 완전히 끊어냈습니다!"),
            ("Spin", "강한 탑스핀으로 공이 테이블에 깊숙이 박혔습니다!"),
            ("Net", "아, 공이 네트에 걸렸습니다! 아쉬운 실수입니다!"),
            ("Cut", "백핸드 커트로 상대의 공격을 절묘하게 받아쳤습니다!"),
            ("Spin", "사이드스핀을 섞은 서브, 상대가 받기 어려울 것 같습니다!"),
            ("Net", "또 네트에 걸렸습니다! 긴장한 걸까요?"),
        ]
        dummy_event_index = 0
        last_dummy_time = 0.0

        while not stop_event.is_set():
            t = time.time() - t0

            if t - last_dummy_time >= 7.0:
                ev = dummy_events[dummy_event_index % len(dummy_events)]
                commentator.add_event(ev[0], ev[1])
                dummy_event_index += 1
                last_dummy_time = t

            if commentator.is_commenting:
                # 해설 중: 고개 끄덕임 + 더듬이
                pitch = 5.0 * np.sin(2.0 * np.pi * 1.2 * t)
                yaw = 4.0 * np.sin(2.0 * np.pi * 0.6 * t)
                head_pose = create_head_pose(yaw=yaw, pitch=pitch, degrees=True)
                amp_deg = 30.0
                a = amp_deg * np.sin(2.0 * np.pi * 1.5 * t)
                antennas_deg = np.array([a, a])
            else:
                # 평상시: 정면 고정 + 느린 더듬이
                head_pose = create_head_pose(yaw=0.0, degrees=True)
                if state.antennas_enabled:
                    amp_deg = 25.0
                    a = amp_deg * np.sin(2.0 * np.pi * 0.1 * t)
                    antennas_deg = np.array([a, -a])
                else:
                    antennas_deg = np.array([0.0, 0.0])

            if state.sound_play_requested:
                print("Playing sound...")
                reachy_mini.media.play_sound("wake_up.wav")
                state.sound_play_requested = False

            antennas_rad = np.deg2rad(antennas_deg)

            try:
                reachy_mini.set_target(
                    head=head_pose,
                    antennas=antennas_rad,
                )
            except ConnectionError as e:
                print(f"[Warning] Robot connection lost: {e}. Retrying...")
                time.sleep(1.0)
                continue

            time.sleep(0.02)

        # Clean up commentator thread
        commentator.stop()


if __name__ == "__main__":
    app = HelloWorld()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
