import threading
import time

import numpy as np
from reachy_mini import ReachyMini, ReachyMiniApp
from reachy_mini.utils import create_head_pose

from hello_world.api.routes import AppState, setup_routes
from hello_world.vision.detector import PingPongVision


class HelloWorld(ReachyMiniApp):
    custom_app_url: str | None = "http://0.0.0.0:8042"
    request_media_backend: str | None = "default"

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event):
        t0 = time.time()

        # 1. State Management
        state = AppState()

        # 2. Vision Setup
        video_path = "/Users/dwlee/Documents/github/reachy_mini/hello_world/hello_world/static/videos/play_video1.mp4"
        vision_handler = PingPongVision(model_path="yolov8n.pt", video_path=video_path)

        # 3. API Routes Setup
        setup_routes(self.settings_app, state, vision_handler, stop_event)

        # 4. Main Control Loop
        while not stop_event.is_set():
            t = time.time() - t0

            # 고개 움직임 제거: 정면 고정
            head_pose = create_head_pose(yaw=0.0, degrees=True)

            if state.antennas_enabled:
                amp_deg = 25.0
                # 안테나 움직임 속도도 느리게 조절 (0.1 Hz)
                a = amp_deg * np.sin(2.0 * np.pi * 0.1 * t)
                antennas_deg = np.array([a, -a])
            else:
                antennas_deg = np.array([0.0, 0.0])

            if state.sound_play_requested:
                print("Playing sound...")
                reachy_mini.media.play_sound("wake_up.wav")
                state.sound_play_requested = False

            antennas_rad = np.deg2rad(antennas_deg)

            reachy_mini.set_target(
                head=head_pose,
                antennas=antennas_rad,
            )

            time.sleep(0.02)


if __name__ == "__main__":
    app = HelloWorld()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
