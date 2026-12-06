# MinimalDiarization

A small .NET library that turns speech audio into speaker embeddings with an ECAPA-TDNN model on ONNX Runtime, plus a console test app that tells speakers apart live from a microphone.

## What it does

- `EcapaTdnnModel` loads an ECAPA-TDNN ONNX model and, given 16 kHz mono PCM16 audio, computes the mel-spectrogram front end in C# and returns a 192-dimension speaker embedding.
- Runs on the CUDA execution provider when available and falls back to CPU.
- `MinimalDiarizationTest` is a demo: it captures microphone audio, segments speech with [MinimalSileroVad](https://github.com/calebtt/MinimalSileroVad), computes an embedding per utterance, and matches it to known speakers by cosine similarity (default threshold 0.65) with a running-mean embedding per speaker.
- `MinimalDiarization/export_ecapa_onnx.py` exports the pretrained SpeechBrain `spkrec-ecapa-voxceleb-mel-spec` model to ONNX.

## Tech stack

C# on .NET 8, ONNX Runtime (GPU package), Serilog, NAudio (Windows mic capture; a `parec` subprocess is used on Linux), Whisper.net in the demo, Python with PyTorch and SpeechBrain for the model export.

## Build and run

```bash
git clone --recurse-submodules https://github.com/calebtt/MinimalDiarization.git
cd MinimalDiarization/MinimalDiarizationTest
dotnet run
```

The demo expects the model at `models/ecapa_tdnn.onnx` (a copy is in the repo; regenerate it with `export_ecapa_onnx.py` if needed). The MinimalSileroVad submodule is required. On Linux, set `MIC_DEVICE` to choose a capture source.

## Status

Experimental. The embedding model works, but the demo's speaker matching is a simple threshold approach and has no automated tests.
