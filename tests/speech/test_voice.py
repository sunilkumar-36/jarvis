"""Tests for Jarvis AI voice service, personas, system TTS fallback, and discovery."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from openjarvis.core.config import JarvisConfig
from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult
from openjarvis.speech.voice import (
    VOICE_PERSONAS,
    JarvisVoiceService,
    prepare_text_for_speech,
)


class _DummyTTS(TTSBackend):
    backend_id = "openai_tts"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "nova",
        speed: float = 1.0,
        output_format: str = "mp3",
    ) -> TTSResult:
        self.calls.append(
            {
                "text": text,
                "voice_id": voice_id,
                "speed": speed,
                "output_format": output_format,
            }
        )
        return TTSResult(
            audio=b"ID3-fake-mp3",
            format=output_format,
            voice_id=voice_id,
            metadata={"backend": self.backend_id},
        )

    def available_voices(self) -> list[str]:
        return ["alloy", "echo", "onyx", "nova"]

    def health(self) -> bool:
        return True


def test_prepare_text_for_speech_strips_markdown_and_think_tags():
    raw = (
        "<think>internal chain of thought</think>"
        "## Morning Briefing\n"
        "Check [your inbox](https://mail.example) for **urgent** updates and `status`.\n"
        "```python\nprint('hello')\n```"
    )
    spoken = prepare_text_for_speech(raw)
    assert "internal chain" not in spoken
    assert "Morning Briefing" in spoken
    assert "your inbox" in spoken
    assert "https://mail.example" not in spoken
    assert "**" not in spoken
    assert "`" not in spoken
    assert "code snippet omitted" in spoken


def test_jarvis_voice_service_resolves_persona_and_voice():
    backend = _DummyTTS()
    service = JarvisVoiceService(backend)

    result = service.speak("**Good morning**, sir.", persona="jarvis")
    assert result.audio == b"ID3-fake-mp3"
    assert result.voice_id == VOICE_PERSONAS["jarvis"].voice_for("openai_tts")
    assert result.metadata["persona"] == "jarvis"
    assert backend.calls[0]["text"] == "Good morning, sir."


def test_jarvis_voice_service_rejects_empty_text():
    service = JarvisVoiceService(_DummyTTS())
    with pytest.raises(ValueError, match="no speakable content"):
        service.speak("<think>only hidden thoughts</think>   ")


def test_system_tts_backend_registered_and_synthesizes():
    from openjarvis.speech.system_tts import SystemTTSBackend

    TTSRegistry.register_value("system", SystemTTSBackend)
    assert TTSRegistry.contains("system")

    backend = SystemTTSBackend()
    with patch(
        "openjarvis.speech.system_tts._system_synthesize_wav",
        return_value=b"RIFF-fake-wav",
    ):
        res = backend.synthesize("Systems online.")

    assert res.audio == b"RIFF-fake-wav"
    assert res.format == "wav"
    assert res.voice_id == "system-default"


def test_get_tts_backend_discovery_and_explicit():
    from openjarvis.speech._discovery import TTS_DISCOVERY_ORDER, get_tts_backend

    assert TTS_DISCOVERY_ORDER[0] == "kokoro"
    assert "system" in TTS_DISCOVERY_ORDER

    cfg = JarvisConfig()
    cfg.speech.tts_backend = "system"
    with patch("openjarvis.speech._discovery._create_tts_backend") as mock_create:
        mock_create.return_value = _DummyTTS()
        resolved = get_tts_backend(cfg)
        assert resolved is not None
        assert resolved.backend_id == "openai_tts"
