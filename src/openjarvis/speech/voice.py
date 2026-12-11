"""Jarvis AI voice service — persona routing and speech-friendly text normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from openjarvis.speech.tts import TTSBackend, TTSResult

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_|~~)")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class VoicePersona:
    """Named AI voice preset mapping a persona to backend-specific voice defaults."""

    name: str
    description: str
    speed: float
    backend_voices: Dict[str, str]

    def voice_for(self, backend_id: str) -> str:
        return self.backend_voices.get(backend_id, "")


VOICE_PERSONAS: Dict[str, VoicePersona] = {
    "jarvis": VoicePersona(
        name="jarvis",
        description="Composed, crisp British-style AI assistant cadence",
        speed=1.0,
        backend_voices={
            "openai_tts": "onyx",
            "kokoro": "am_michael",
            "cartesia": "a0e99841-438c-4a64-b679-ae501e7d6091",
            "system": "system-default",
        },
    ),
    "aria": VoicePersona(
        name="aria",
        description="Warm, natural conversational voice",
        speed=1.02,
        backend_voices={
            "openai_tts": "nova",
            "kokoro": "af_heart",
            "cartesia": "79a125e8-cd45-4c13-8a67-188112f4dd22",
            "system": "system-default",
        },
    ),
    "atlas": VoicePersona(
        name="atlas",
        description="Deep, steady briefing voice for digests and reports",
        speed=0.95,
        backend_voices={
            "openai_tts": "echo",
            "kokoro": "am_adam",
            "cartesia": "b7d50908-b17c-442d-ad8d-810c63997ed9",
            "system": "system-default",
        },
    ),
}


def prepare_text_for_speech(text: str) -> str:
    """Normalize markdown/LLM output into natural spoken prose."""
    cleaned = _THINK_TAG_RE.sub("", text or "")
    cleaned = _CODE_BLOCK_RE.sub(" code snippet omitted ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_EMPHASIS_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


class JarvisVoiceService:
    """High-level AI voice coordinator built on top of TTSBackend."""

    def __init__(self, backend: TTSBackend, *, default_persona: str = "jarvis") -> None:
        self._backend = backend
        self._default_persona = default_persona if default_persona in VOICE_PERSONAS else "jarvis"

    @property
    def backend(self) -> TTSBackend:
        return self._backend

    def list_personas(self) -> List[Dict[str, object]]:
        return [
            {
                "name": p.name,
                "description": p.description,
                "speed": p.speed,
                "voice_id": p.voice_for(self._backend.backend_id),
            }
            for p in VOICE_PERSONAS.values()
        ]

    def speak(
        self,
        text: str,
        *,
        persona: str = "",
        voice_id: str = "",
        speed: Optional[float] = None,
        output_format: str = "mp3",
    ) -> TTSResult:
        spoken = prepare_text_for_speech(text)
        if not spoken:
            raise ValueError("Text contains no speakable content")

        chosen_persona = VOICE_PERSONAS.get((persona or self._default_persona).lower(), VOICE_PERSONAS["jarvis"])
        resolved_voice = voice_id or chosen_persona.voice_for(self._backend.backend_id)
        resolved_speed = speed if speed is not None else chosen_persona.speed

        result = self._backend.synthesize(
            spoken,
            voice_id=resolved_voice,
            speed=resolved_speed,
            output_format=output_format,
        )
        result.metadata = {
            **result.metadata,
            "persona": chosen_persona.name,
            "spoken_chars": len(spoken),
        }
        return result


__all__ = [
    "JarvisVoiceService",
    "VOICE_PERSONAS",
    "VoicePersona",
    "prepare_text_for_speech",
]
