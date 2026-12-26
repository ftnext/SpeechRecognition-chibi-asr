# SpeechRecognition-chibi-asr

SpeechRecognition plugin (experimental) example with chibi-asr

An example of a third-party recognizer plugin for [SpeechRecognition](https://github.com/Uberi/speech_recognition),
using [chibi-asr](https://github.com/simulacra-inc/chibi-asr), a small Japanese speech recognizer.

It needs SpeechRecognition 3.19.0 or later, which provides the experimental plugin API, and Python 3.11 or later.

## Install

```sh
python -m pip install git+https://github.com/ftnext/SpeechRecognition-chibi-asr
```

## Use

```python
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins

load_recognizer_plugins()  # once, at startup

r = sr.Recognizer()
with sr.AudioFile("japanese.wav") as source:
    audio = r.record(source)

print(r.recognize_chibi_asr(audio))
print(r.recognize_chibi_asr(audio, show_all=True).kana)
```

The first call downloads the released checkpoint (about 111 MB) from
[Hugging Face](https://huggingface.co/simulacra-inc/chibi-asr).

| Argument | Default | Meaning |
|---|---|---|
| `model_path` | `None` | A local checkpoint folder (`model.safetensors` and `config.json`) |
| `device` | `"cpu"` | The PyTorch device |
| `show_all` | `False` | Return chibi-asr's whole result instead of the display text |

## How the plugin works

1. `pyproject.toml` registers the module in the `speech_recognition` entry point group.
2. The module implements the `recognizer_methods` hook with `@hookimpl`.
3. The hook returns `("recognize_chibi_asr", function)`, where the function takes `(self, audio_data, ...)`.

## Test

```sh
python -m pip install -e ".[dev]"
pytest
```
