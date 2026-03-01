import os
import queue
import threading
import time

import numpy as np
import scipy.signal

from dotenv import load_dotenv
import anthropic
from google import genai
from google.genai import types

# 환경변수 로드
load_dotenv()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Claude: 해설 텍스트 생성
if ANTHROPIC_API_KEY:
    claude = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
else:
    claude = None
    print("Warning: ANTHROPIC_API_KEY is not set.")

# Gemini: TTS (음성 변환)
if GEMINI_API_KEY:
    gemini = genai.Client(api_key=GEMINI_API_KEY)
else:
    gemini = None
    print("Warning: GEMINI_API_KEY is not set. No audio output.")

GEMINI_TTS_SAMPLE_RATE = 24000


def _parse_sample_rate(mime_type: str, default: int = 24000) -> int:
    for part in mime_type.split(";"):
        part = part.strip()
        if part.startswith("rate="):
            try:
                return int(part.split("=", 1)[1])
            except ValueError:
                pass
    return default


def _pcm_to_float32(pcm_data: bytes, src_rate: int, dst_rate: int) -> np.ndarray:
    audio = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
    if src_rate != dst_rate:
        num_samples = int(len(audio) * dst_rate / src_rate)
        audio = scipy.signal.resample(audio, num_samples)
    return audio


class MatchCommentator:
    def __init__(self):
        self.event_queue = queue.Queue()
        self.is_running = True
        self.is_commenting = False
        self.reachy = None
        self.thread = threading.Thread(target=self._commentary_loop)
        self.thread.start()

    def set_reachy(self, reachy_mini):
        self.reachy = reachy_mini
        self.reachy.media.start_playing()

    def add_event(self, event_type: str, details: str):
        event = {"type": event_type, "details": details, "time": time.time()}
        self.event_queue.put(event)
        print(f"[Event Log] {event_type}: {details}")

    def _commentary_loop(self):
        while self.is_running:
            try:
                events = []
                while not self.event_queue.empty():
                    events.append(self.event_queue.get_nowait())

                if events:
                    self._generate_commentary(events)

                time.sleep(3)
            except Exception as e:
                print(f"Commentator Error: {e}")

    def _generate_commentary(self, events):
        self.is_commenting = True
        print("\n" + "=" * 50)

        if not claude:
            print("🎙️ [Mock]: (상황 분석 중...)")
            for ev in events:
                print(f"   - {ev['type']} -> {ev['details']}")
            print("=" * 50 + "\n")
            time.sleep(3)
            self.is_commenting = False
            return

        try:
            # Step 1: Claude로 한국어 해설 텍스트 생성
            prompt = (
                "너는 스포츠 탁구 중계 캐스터야. 톤이 아주 높고 흥분한 상태야. "
                "다음 발생한 이벤트들을 보고, 단 1문장으로만 생동감 넘치게 한국어로 말해줘.\n"
                "이벤트 로그:\n"
            )
            for ev in events:
                prompt += f"- {ev['type']}: {ev['details']}\n"

            message = claude.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=100,
                messages=[{"role": "user", "content": prompt}],
            )
            commentary_text = message.content[0].text.strip()
            print(f"[Claude 해설]: {commentary_text}")

            # Step 2: Gemini TTS로 음성 변환
            if not gemini:
                print("[TTS 스킵]: GEMINI_API_KEY 없음")
                return

            response = gemini.models.generate_content(
                model="gemini-2.5-flash-preview-tts",
                contents=commentary_text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name="Kore",
                            )
                        )
                    ),
                ),
            )

            if not response.candidates or not response.candidates[0].content.parts:
                print("[DEBUG] 오디오 응답 없음")
                return

            audio_part = response.candidates[0].content.parts[0].inline_data
            if audio_part is None:
                print("[DEBUG] inline_data가 None")
                return

            mime_type = audio_part.mime_type or ""
            src_rate = _parse_sample_rate(mime_type, default=GEMINI_TTS_SAMPLE_RATE)
            dst_rate = self.reachy.media.get_output_audio_samplerate()
            print(f"[DEBUG] {src_rate}Hz→{dst_rate}Hz, {len(audio_part.data)} bytes")

            audio = _pcm_to_float32(audio_part.data, src_rate, dst_rate)

            if self.reachy:
                self.reachy.media.push_audio_sample(audio)
                print("[DEBUG] push_audio_sample 완료")

        except Exception as e:
            print(f"🎙️ [API 오류]: {e}")

        print("=" * 50 + "\n")
        self.is_commenting = False

    def stop(self):
        self.is_running = False
        self.thread.join()
