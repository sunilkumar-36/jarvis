"""Tests for speech API endpoints."""

from unittest.mock import MagicMock

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from openjarvis.speech._stubs import TranscriptionResult  # noqa: E402
from openjarvis.speech.tts import TTSResult  # noqa: E402


@pytest.fixture
def mock_speech_backend():
    backend = MagicMock()
    backend.backend_id = "mock"
    backend.health.return_value = True
    backend.transcribe.return_value = TranscriptionResult(
        text="Hello world",
        language="en",
        confidence=0.95,
        duration_seconds=1.5,
        segments=[],
    )
    return backend


@pytest.fixture
def mock_tts_backend():
    backend = MagicMock()
    backend.backend_id = "mock_tts"
    backend.health.return_value = True
    backend.available_voices.return_value = ["onyx", "nova"]
    backend.synthesize.return_value = TTSResult(
        audio=b"fake-synthesized-audio",
        format="mp3",
        voice_id="onyx",
        metadata={"backend": "mock_tts"},
    )
    return backend


@pytest.fixture
def app_with_speech(mock_speech_backend, mock_tts_backend):
    from fastapi import FastAPI

    from openjarvis.server.api_routes import speech_router

    app = FastAPI()
    app.state.speech_backend = mock_speech_backend
    app.state.tts_backend = mock_tts_backend
    app.include_router(speech_router)
    return app


@pytest.fixture
def client(app_with_speech):
    return TestClient(app_with_speech)


def test_transcribe_endpoint(client, mock_speech_backend):
    response = client.post(
        "/v1/speech/transcribe",
        files={"file": ("test.wav", b"fake audio data", "audio/wav")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "Hello world"
    assert data["language"] == "en"
    assert data["confidence"] == 0.95
    assert data["duration_seconds"] == 1.5


def test_transcribe_no_file(client):
    response = client.post("/v1/speech/transcribe")
    assert response.status_code == 400 or response.status_code == 422


def test_health_endpoint(client):
    response = client.get("/v1/speech/health")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is True
    assert data["backend"] == "mock"


def test_health_no_backend():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from openjarvis.server.api_routes import speech_router

    app = FastAPI()
    app.state.speech_backend = None
    app.state.tts_backend = None
    app.include_router(speech_router)
    client = TestClient(app)

    response = client.get("/v1/speech/health")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is False
    assert data["tts"]["available"] is False


def test_synthesize_endpoint(client, mock_tts_backend):
    response = client.post(
        "/v1/speech/synthesize",
        json={"text": "**Systems nominal**, sir.", "persona": "jarvis"},
    )
    assert response.status_code == 200
    assert response.content == b"fake-synthesized-audio"
    assert response.headers["x-jarvis-backend"] == "mock_tts"
    mock_tts_backend.synthesize.assert_called_once()


def test_synthesize_empty_text_rejected(client):
    response = client.post("/v1/speech/synthesize", json={"text": "   "})
    assert response.status_code == 400


def test_synthesize_no_tts_backend():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from openjarvis.server.api_routes import speech_router

    app = FastAPI()
    app.state.tts_backend = None
    app.include_router(speech_router)
    client = TestClient(app)

    response = client.post("/v1/speech/synthesize", json={"text": "Hello"})
    assert response.status_code == 501


def test_list_voices_endpoint(client):
    response = client.get("/v1/speech/voices")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is True
    assert data["backend"] == "mock_tts"
    assert "onyx" in data["voices"]
    assert any(p["name"] == "jarvis" for p in data["personas"])
