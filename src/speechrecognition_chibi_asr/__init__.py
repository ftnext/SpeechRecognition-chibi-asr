from functools import lru_cache

import chibi_asr
import numpy as np
from huggingface_hub import snapshot_download
from speech_recognition.experimental.plugins import hookimpl

__version__ = "0.1.0"

REPO_ID = "simulacra-inc/chibi-asr"
REVISION = "v0.1.0"
SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def _load(model_path, device):
    if model_path is None:
        model_path = snapshot_download(REPO_ID, revision=REVISION, allow_patterns=["model.safetensors", "config.json"])
    return chibi_asr.load(model_path, device=device)


def recognize_chibi_asr(self, audio_data, *, model_path=None, device="cpu", show_all=False):
    """Transcribe Japanese speech with chibi-asr.

    ``model_path`` is a checkpoint folder; by default the released one is downloaded from Hugging Face.
    Returns the display text, or ``chibi_asr``'s whole result (with ``kana``, ``candidates``, ...) if ``show_all``.
    """
    raw = audio_data.get_raw_data(convert_rate=SAMPLE_RATE, convert_width=2)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    result = _load(model_path, device).recognize(samples)
    return result if show_all else result.text


@hookimpl
def recognizer_methods():
    return [("recognize_chibi_asr", recognize_chibi_asr)]
