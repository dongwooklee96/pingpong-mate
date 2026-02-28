from pydantic import BaseModel


class AntennaState(BaseModel):
    enabled: bool


class PointRequest(BaseModel):
    player: int  # 1 or 2


class ScoreConfig(BaseModel):
    p1_name: str
    p2_name: str
    points_per_set: int
    sets_to_win: int


class AppState:
    def __init__(self):
        self.antennas_enabled = True
        self.sound_play_requested = False

        # Score state
        self.p1_name = "Player 1"
        self.p2_name = "Player 2"
        self.points_per_set = 11
        self.sets_to_win = 2  # best of 3

        self.p1_points = 0
        self.p2_points = 0
        self.p1_sets = 0
        self.p2_sets = 0
        self.set_history = []   # [(p1, p2), ...]
        self.game_winner = None

    def add_point(self, player: int):
        if self.game_winner:
            return

        if player == 1:
            self.p1_points += 1
        else:
            self.p2_points += 1

        p1, p2 = self.p1_points, self.p2_points
        target = self.points_per_set

        # 세트 종료 조건: target 이상 && 2점 차 이상
        p1_wins_set = p1 >= target and p1 - p2 >= 2
        p2_wins_set = p2 >= target and p2 - p1 >= 2

        if p1_wins_set or p2_wins_set:
            self.set_history.append((p1, p2))
            if p1_wins_set:
                self.p1_sets += 1
            else:
                self.p2_sets += 1
            self.p1_points = 0
            self.p2_points = 0

            if self.p1_sets >= self.sets_to_win:
                self.game_winner = 1
            elif self.p2_sets >= self.sets_to_win:
                self.game_winner = 2

    def reset(self):
        self.p1_points = 0
        self.p2_points = 0
        self.p1_sets = 0
        self.p2_sets = 0
        self.set_history = []
        self.game_winner = None

    def to_dict(self):
        return {
            "p1_name": self.p1_name,
            "p2_name": self.p2_name,
            "points_per_set": self.points_per_set,
            "sets_to_win": self.sets_to_win,
            "p1_points": self.p1_points,
            "p2_points": self.p2_points,
            "p1_sets": self.p1_sets,
            "p2_sets": self.p2_sets,
            "set_history": self.set_history,
            "game_winner": self.game_winner,
        }


def setup_routes(app, state: AppState, vision_handler, stop_event):
    @app.post("/antennas")
    def update_antennas_state(antenna_state: AntennaState):
        state.antennas_enabled = antenna_state.enabled
        return {"antennas_enabled": state.antennas_enabled}

    @app.get("/score")
    def get_score():
        return state.to_dict()

    @app.post("/score/point")
    def add_point(req: PointRequest):
        state.add_point(req.player)
        return state.to_dict()

    @app.post("/score/config")
    def set_config(cfg: ScoreConfig):
        state.p1_name = cfg.p1_name
        state.p2_name = cfg.p2_name
        state.points_per_set = cfg.points_per_set
        state.sets_to_win = cfg.sets_to_win
        state.reset()
        return state.to_dict()

    @app.post("/score/reset")
    def reset_score():
        state.reset()
        return state.to_dict()

    @app.get("/video_feed")
    def video_feed():
        from fastapi.responses import StreamingResponse

        return StreamingResponse(
            vision_handler.generate_frames(stop_event),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )
