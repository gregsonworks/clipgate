#!/usr/bin/env python3
"""Whisper runner for the Video Watcher (fix round, Nov 26, 2026).

Runs under the interpreter named by CLIPGATE_STT_PYTHON (default:
the project .venv), which needs faster-whisper installed. Unlike a
chunked transcribe_chunks.py helper, this runner keeps per-word
probabilities and accepts an initial prompt, which the Watcher
needs for:

  - context biasing (title / channel / name terms -> initial_prompt)
  - low-confidence surfacing (word probabilities in the output JSON)

It transcribes one audio file in a single faster-whisper pass and
writes one JSON document:

  {"language": ..., "duration": ...,
   "segments": [{"start":, "end":, "text":, "avg_logprob":,
                 "no_speech_prob":,
                 "words": [{"start":, "end":, "word":,
                            "probability":}, ...]}, ...]}

Usage:
  whisper_runner.py --input audio.wav --model <model dir>
                    --output out.json [--language en]
                    [--initial-prompt "..."] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--language", default=None)
    ap.add_argument("--initial-prompt", default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import wave

    import numpy as np
    from faster_whisper import WhisperModel

    # Decode the wav ourselves and hand faster-whisper a numpy array:
    # its file-path decode goes through PyAV, whose installed version
    # rejects a kwarg faster-whisper 1.2.1 passes. The house helper
    # avoids the same trap the same way (ffmpeg pipe -> numpy).
    with wave.open(args.input, "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sr != 16000 or width != 2:
        raise ValueError(f"expected 16kHz 16-bit wav, got {sr}Hz width {width}")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    # A local model directory is used as-is, offline. A model name
    # (for example "small") is downloaded by faster-whisper into its
    # cache on first use.
    model = WhisperModel(args.model, device="cpu", compute_type="int8",
                         cpu_threads=max(1, args.threads), num_workers=1,
                         local_files_only=Path(args.model).is_dir())
    segments, info = model.transcribe(
        audio,
        language=args.language,
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
        initial_prompt=args.initial_prompt or None,
    )
    out_segments = []
    for seg in segments:
        words = []
        for w in seg.words or []:
            words.append({
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "word": w.word,
                "probability": round(float(w.probability), 4),
            })
        out_segments.append({
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "text": seg.text,
            "avg_logprob": round(float(seg.avg_logprob), 4),
            "no_speech_prob": round(float(seg.no_speech_prob), 4),
            "words": words,
        })
    payload = {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration": round(float(info.duration), 3),
        "segments": out_segments,
    }
    Path(args.output).write_text(json.dumps(payload, indent=1))
    print(json.dumps({"status": "ok", "segments": len(out_segments),
                      "language": info.language}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
