"""CLI commands for Jarvis AI voice synthesis and diagnostics."""

from __future__ import annotations

import tempfile
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group("voice")
def voice() -> None:
    """Synthesize speech and inspect AI voice backends."""


@voice.command("speak")
@click.argument("text")
@click.option("--persona", default="", help="Voice persona (jarvis, aria, atlas).")
@click.option("--voice", "voice_id", default="", help="Explicit backend voice ID.")
@click.option("--speed", type=float, default=None, help="Speech speed multiplier.")
@click.option("--out", "output_path", default="", help="Save synthesized audio to file.")
@click.option("--no-play", is_flag=True, help="Do not play audio locally after synthesis.")
def speak_cmd(
    text: str,
    persona: str,
    voice_id: str,
    speed: float | None,
    output_path: str,
    no_play: bool,
) -> None:
    """Speak TEXT aloud using the configured Jarvis AI voice."""
    from openjarvis.core.config import load_config
    from openjarvis.speech._discovery import get_tts_backend
    from openjarvis.speech.voice import JarvisVoiceService

    cfg = load_config()
    backend = get_tts_backend(cfg)
    if backend is None:
        console.print("[red]No healthy TTS voice backend available.[/red]")
        raise SystemExit(1)

    service = JarvisVoiceService(backend, default_persona=cfg.speech.voice_persona)
    result = service.speak(
        text,
        persona=persona or cfg.speech.voice_persona,
        voice_id=voice_id or cfg.speech.voice_id,
        speed=speed if speed is not None else cfg.speech.voice_speed,
        output_format="wav" if backend.backend_id == "system" else "mp3",
    )

    if output_path:
        dest = Path(output_path)
        result.save(dest)
        console.print(
            f"[green]Saved[/green] {len(result.audio)} bytes via "
            f"[cyan]{backend.backend_id}[/cyan] ({result.voice_id}) -> {dest}"
        )

    if not no_play:
        from openjarvis.cli.digest_cmd import _play_audio

        if output_path:
            _play_audio(output_path)
        else:
            with tempfile.NamedTemporaryFile(suffix=f".{result.format}", delete=False) as tmp:
                tmp.write(result.audio)
                tmp_path = tmp.name
            _play_audio(tmp_path)


@voice.command("voices")
def voices_cmd() -> None:
    """List available AI voice personas and backend voices."""
    from openjarvis.core.config import load_config
    from openjarvis.speech._discovery import get_tts_backend
    from openjarvis.speech.voice import JarvisVoiceService

    cfg = load_config()
    backend = get_tts_backend(cfg)
    if backend is None:
        console.print("[yellow]No healthy TTS backend detected.[/yellow]")
        return

    service = JarvisVoiceService(backend, default_persona=cfg.speech.voice_persona)
    table = Table(title=f"Jarvis AI Voice Personas (backend: {backend.backend_id})")
    table.add_column("Persona", style="cyan")
    table.add_column("Voice ID")
    table.add_column("Speed")
    table.add_column("Description")
    for p in service.list_personas():
        table.add_row(str(p["name"]), str(p["voice_id"]), str(p["speed"]), str(p["description"]))
    console.print(table)
    console.print(f"Backend voices: {', '.join(backend.available_voices())}")


@voice.command("status")
def status_cmd() -> None:
    """Show AI voice (TTS) and speech-to-text (STT) backend readiness."""
    from openjarvis.core.config import load_config
    from openjarvis.speech._discovery import get_speech_backend, get_tts_backend

    cfg = load_config()
    stt = get_speech_backend(cfg)
    tts = get_tts_backend(cfg)
    console.print(f"STT backend: [cyan]{stt.backend_id if stt else 'unavailable'}[/cyan]")
    console.print(f"TTS backend: [cyan]{tts.backend_id if tts else 'unavailable'}[/cyan]")
