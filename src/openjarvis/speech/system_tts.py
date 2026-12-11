"""Local OS text-to-speech fallback backend.

Uses built-in OS speech synthesizers (Windows SAPI, macOS ``say``, or Linux
``espeak-ng``/``espeak``) to synthesize WAV audio with zero extra Python packages.
"""

from __future__ import annotations

import base64
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult


def _find_system_synthesizer() -> str | None:
    if sys.platform == "win32":
        return shutil.which("powershell") or shutil.which("pwsh")
    if sys.platform == "darwin":
        return shutil.which("say")
    return shutil.which("espeak-ng") or shutil.which("espeak")


def _system_synthesize_wav(text: str, *, speed: float = 1.0) -> bytes:
    """Synthesize speech to WAV bytes using the host OS TTS engine."""
    synth = _find_system_synthesizer()
    if not synth:
        raise RuntimeError("No local OS speech synthesizer available")

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "jarvis_voice.wav"
        if sys.platform == "win32":
            rate = max(-10, min(10, int(round((speed - 1.0) * 5))))
            escaped_path = str(out_path).replace("'", "''")
            escaped_text = text.replace("'", "''")
            ps_script = (
                "$ErrorActionPreference = 'Stop'; "
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {rate}; "
                f"$s.SetOutputToWaveFile('{escaped_path}'); "
                f"$s.Speak('{escaped_text}'); "
                "$s.Dispose()"
            )
            encoded = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")
            proc = subprocess.run(
                [synth, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
            )
            if not out_path.exists():
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"OS speech synthesizer did not produce an audio file: {err}")
        elif sys.platform == "darwin":
            wpm = max(90, min(360, int(round(175 * speed))))
            subprocess.run(
                [synth, "-r", str(wpm), "-o", str(out_path), "--data-format=LEI16@22050", text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=60,
            )
        else:
            wpm = max(80, min(400, int(round(165 * speed))))
            subprocess.run(
                [synth, "-s", str(wpm), "-w", str(out_path), text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=60,
            )

        if not out_path.exists():
            raise RuntimeError("OS speech synthesizer did not produce an audio file")
        return out_path.read_bytes()


@TTSRegistry.register("system")
class SystemTTSBackend(TTSBackend):
    """Offline OS-native speech synthesis fallback for OpenJarvis."""

    backend_id = "system"

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "system-default",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        wav_bytes = _system_synthesize_wav(text, speed=speed)
        return TTSResult(
            audio=wav_bytes,
            format="wav",
            voice_id=voice_id or "system-default",
            sample_rate=22050,
            metadata={"backend": "system", "requested_format": output_format},
        )

    def available_voices(self) -> List[str]:
        return ["system-default"]

    def health(self) -> bool:
        return _find_system_synthesizer() is not None
