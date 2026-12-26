from types import SimpleNamespace

import numpy as np
import pytest
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins

import speechrecognition_chibi_asr as plugin


@pytest.fixture(scope="session", autouse=True)
def loaded_plugins():
    load_recognizer_plugins()


@pytest.fixture
def calls(monkeypatch):
    calls = SimpleNamespace(downloads=[], loads=[], samples=[])

    def recognize(samples):
        calls.samples.append(samples)
        return SimpleNamespace(text="こんにちは", kana="コンニチワ")

    def load(folder, device):
        calls.loads.append((folder, device))
        return SimpleNamespace(recognize=recognize)

    def snapshot_download(repo_id, **kwargs):
        calls.downloads.append((repo_id, kwargs))
        return "downloaded"

    monkeypatch.setattr(plugin.chibi_asr, "load", load)
    monkeypatch.setattr(plugin, "snapshot_download", snapshot_download)
    plugin._load.cache_clear()
    yield calls
    plugin._load.cache_clear()


def test_returns_text_and_downloads_released_checkpoint_once(calls):
    recognizer = sr.Recognizer()
    audio = sr.AudioData(b"\x00\x00" * 160, 16000, 2)

    assert recognizer.recognize_chibi_asr(audio) == "こんにちは"
    assert recognizer.recognize_chibi_asr(audio) == "こんにちは"

    assert calls.downloads == [
        ("simulacra-inc/chibi-asr", {"revision": "v0.1.0", "allow_patterns": ["model.safetensors", "config.json"]})
    ]
    assert calls.loads == [("downloaded", "cpu")]


def test_show_all_returns_whole_result_from_local_checkpoint(calls):
    audio = sr.AudioData(b"\x00\x00" * 160, 16000, 2)

    result = sr.Recognizer().recognize_chibi_asr(audio, model_path="local", device="cuda", show_all=True)

    assert result.kana == "コンニチワ"
    assert calls.downloads == []
    assert calls.loads == [("local", "cuda")]


@pytest.mark.parametrize(
    "frame_data, sample_rate, sample_width",
    [
        (np.full(800, 16384, "<i2").tobytes(), 8000, 2),
        (np.full(1600, 16384 << 16, "<i4").tobytes(), 16000, 4),
        (np.full(4800, 16384, "<i2").tobytes(), 48000, 2),
    ],
)
def test_converts_audio_to_16khz_float_samples(calls, frame_data, sample_rate, sample_width):
    sr.Recognizer().recognize_chibi_asr(sr.AudioData(frame_data, sample_rate, sample_width))

    (samples,) = calls.samples
    assert samples.dtype == np.float32
    assert abs(len(samples) - 1600) <= 2
    np.testing.assert_allclose(samples, 0.5, atol=1e-3)
