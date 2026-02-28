from pydantic import BaseModel


class AntennaState(BaseModel):
    enabled: bool


class AppState:
    def __init__(self):
        self.antennas_enabled = True
        self.sound_play_requested = False


def setup_routes(app, state: AppState, vision_handler, stop_event):
    @app.post("/antennas")
    def update_antennas_state(antenna_state: AntennaState):
        state.antennas_enabled = antenna_state.enabled
        return {"antennas_enabled": state.antennas_enabled}

    @app.post("/play_sound")
    def request_sound_play():
        state.sound_play_requested = True
        return {"status": "ok"}

    @app.get("/video_feed")
    def video_feed():
        from fastapi.responses import StreamingResponse

        return StreamingResponse(
            vision_handler.generate_frames(stop_event),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )
