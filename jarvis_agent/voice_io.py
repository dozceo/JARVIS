"""Voice I/O boundary. The desktop app injects concrete STT/TTS engines; this
module only defines the contract and the thin orchestration that ties a mic turn
to the agent and back to the speaker. No engine is bundled — these are hooks.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from jarvis_agent.agent import JarvisAgent


@runtime_checkable
class SpeechToText(Protocol):
    async def transcribe(self, audio: bytes) -> str:
        """Return the recognized text for a chunk of captured audio."""
        ...


@runtime_checkable
class TextToSpeech(Protocol):
    async def synthesize(self, text: str) -> bytes:
        """Return audio bytes for the given text (played by the desktop app)."""
        ...


class VoiceLoop:
    """One-shot mic->agent->speaker turn. The desktop app owns wake-word
    detection and audio capture, then calls :meth:`handle_audio_turn`.
    """

    def __init__(self, agent: JarvisAgent, stt: SpeechToText, tts: TextToSpeech) -> None:
        self._agent = agent
        self._stt = stt
        self._tts = tts

    async def handle_audio_turn(
        self, user_id: str, session_id: str, audio: bytes
    ) -> tuple[dict, bytes]:
        """STT -> agent -> TTS. Returns the raw payload and synthesized audio."""
        text = await self._stt.transcribe(audio)
        payload = await self._agent.process_utterance(user_id, session_id, text)
        audio_out = await self._tts.synthesize(payload["speech_response"])
        return payload, audio_out

    async def handle_text_turn(
        self, user_id: str, session_id: str, text: str
    ) -> dict:
        """For text-only clients or tests: skip STT/TTS, return the payload."""
        return await self._agent.process_utterance(user_id, session_id, text)
