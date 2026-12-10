"""Wyoming TTS adapter forwarding synthesis requests to an OpenAI-compatible API."""
from __future__ import annotations

import asyncio
import io
import logging
import os
import wave
from typing import Optional

import httpx
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.server import AsyncEventHandler, AsyncTcpServer
from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
_LOGGER = logging.getLogger("qwen-wyoming-adapter")

API_BASE_URL = os.getenv("API_BASE_URL", "http://192.168.4.111:8003/v1").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
MODEL = os.getenv("MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
TIMEOUT = float(os.getenv("TIMEOUT", "180"))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "10200"))
TTS_PATH = os.getenv("TTS_PATH", "/audio/speech")
VOICE_FIELD = os.getenv("VOICE_FIELD", "voice")
RESPONSE_FORMAT = os.getenv("RESPONSE_FORMAT", "wav")
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "Vivian")
VOICES = [
    value.strip()
    for value in os.getenv(
        "VOICES", "Vivian,Serena,Uncle_Fu,Dylan,Eric,Ryan,Aiden,Ono_Anna,Sohee"
    ).split(",")
    if value.strip()
]
LANGUAGES = [
    value.strip()
    for value in os.getenv("LANGUAGES", "de,en,zh,ja,ko,fr,ru,pt,es,it").split(",")
    if value.strip()
]
CHUNK_BYTES = 8192


def api_url() -> str:
    return f"{API_BASE_URL}/{TTS_PATH.lstrip('/')}"


class QwenTtsHandler(AsyncEventHandler):
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        super().__init__(reader, writer)
        self.stream_text: list[str] = []
        self.stream_voice: Optional[str] = None
        self.streaming = False

    async def handle_event(self, event: Event) -> bool:
        try:
            if Describe.is_type(event.type):
                await self.write_event(self.info_event())
                return True

            if SynthesizeStart.is_type(event.type):
                request = SynthesizeStart.from_event(event)
                self.stream_text = []
                self.stream_voice = request.voice.name if request.voice else None
                self.streaming = True
                return True

            if SynthesizeChunk.is_type(event.type):
                self.stream_text.append(SynthesizeChunk.from_event(event).text)
                return True

            if SynthesizeStop.is_type(event.type):
                text = "".join(self.stream_text)
                voice = self.stream_voice
                self.stream_text = []
                self.stream_voice = None
                self.streaming = False
                if text.strip():
                    await self.synthesize(text, voice)
                return True

            if Synthesize.is_type(event.type):
                # Home Assistant may send this legacy event in addition to the
                # streaming sequence. The accumulated chunks are synthesized at stop.
                if self.streaming:
                    return True
                request = Synthesize.from_event(event)
                await self.synthesize(
                    request.text, request.voice.name if request.voice else None
                )
                return True

            _LOGGER.debug("Ignoring Wyoming event: %s", event.type)
            return True
        except Exception as exc:
            _LOGGER.exception("Synthesis request failed")
            await self.write_event(Error(text=str(exc), code="synthesis-error").event())
            return True

    def info_event(self) -> Event:
        attribution = Attribution(
            name="Qwen TTS API",
            url="https://github.com/Alex10000121/qwen-wyoming-adapter",
        )
        voices = [
            TtsVoice(
                name=voice,
                attribution=attribution,
                installed=True,
                description=f"Qwen CustomVoice speaker {voice}",
                version=None,
                languages=LANGUAGES,
            )
            for voice in VOICES
        ]
        program = TtsProgram(
            name="qwen-wyoming-adapter",
            attribution=attribution,
            installed=True,
            description="Wyoming bridge to an existing OpenAI-compatible Qwen TTS API",
            version=None,
            voices=voices,
            supports_synthesize_streaming=False,
        )
        return Info(tts=[program]).event()

    async def synthesize(self, text: str, requested_voice: Optional[str]) -> None:
        text = text.strip()
        if not text:
            raise ValueError("Synthesis text is empty")

        voice = requested_voice if requested_voice in VOICES else DEFAULT_VOICE
        payload = {
            "model": MODEL,
            "input": text,
            VOICE_FIELD: voice,
            "response_format": RESPONSE_FORMAT,
        }
        headers = {"Accept": "audio/wav"}
        if API_KEY:
            headers["Authorization"] = f"Bearer {API_KEY}"

        _LOGGER.info("Synthesis request: chars=%d voice=%s model=%s", len(text), voice, MODEL)
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            response = await client.post(api_url(), json=payload, headers=headers)
            if response.is_error:
                raise RuntimeError(
                    f"TTS API returned HTTP {response.status_code}: {response.text[:1000]}"
                )
            wav_bytes = response.content

        await self.send_wav(wav_bytes)

    async def send_wav(self, wav_bytes: bytes) -> None:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            channels = wav_file.getnchannels()
            width = wav_file.getsampwidth()
            rate = wav_file.getframerate()
            if channels < 1 or width < 1 or rate < 1:
                raise ValueError("TTS API returned an invalid WAV audio format")

            frames_per_chunk = max(1, CHUNK_BYTES // (channels * width))
            await self.write_event(
                AudioStart(rate=rate, width=width, channels=channels).event()
            )
            while True:
                audio = wav_file.readframes(frames_per_chunk)
                if not audio:
                    break
                await self.write_event(
                    AudioChunk(
                        rate=rate,
                        width=width,
                        channels=channels,
                        audio=audio,
                    ).event()
                )
            await self.write_event(AudioStop().event())


async def main() -> None:
    if not VOICES:
        raise RuntimeError("VOICES must contain at least one voice name")

    _LOGGER.info("Starting Wyoming TTS adapter on %s:%d", HOST, PORT)
    _LOGGER.info("Forwarding to %s using model %s", api_url(), MODEL)
    await AsyncTcpServer(HOST, PORT).run(QwenTtsHandler)


if __name__ == "__main__":
    asyncio.run(main())
