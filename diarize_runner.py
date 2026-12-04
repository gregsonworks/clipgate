#!/usr/bin/env python3
"""Speaker diarization runner for the Video Watcher (Nov 26, 2026).

Runs under the interpreter named by CLIPGATE_DIAR_PYTHON (default:
the project .venv), which needs sherpa-onnx installed. Real
diarization:
pyannote segmentation 3.0 (ONNX) + ERes2Net speaker embeddings +
fast clustering, all local, no gated downloads, no network.

Reads a 16 kHz mono wav, writes JSON turns:
  {"method": "sherpa-onnx (pyannote-segmentation-3.0 + eres2net)",
   "speakers": N, "turns": [{"start":, "end":, "speaker": int}, ...]}

Adjacent same-speaker turns separated by <0.3s are merged.

Usage:
  diarize_runner.py --input audio.wav --segmentation model.onnx
                    --embedding embedding.onnx --output turns.json
                    [--threshold 0.5] [--threads 2]
"""
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
        channels = w.getnchannels()
        width = w.getsampwidth()
    if width != 2:
        raise ValueError(f"expected 16-bit wav, got sample width {width}")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--segmentation", required=True)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num-clusters", type=int, default=-1)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    import sherpa_onnx

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=args.segmentation),
            num_threads=args.threads, debug=False, provider="cpu"),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=args.embedding, num_threads=args.threads,
            debug=False, provider="cpu"),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=args.num_clusters, threshold=args.threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise ValueError("invalid diarization config")
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)
    samples, sr = read_wav(args.input)
    if sr != sd.sample_rate:
        raise ValueError(f"wav sample rate {sr} != required {sd.sample_rate}")
    result = sd.process(samples).sort_by_start_time()
    turns: list[dict] = []
    for r in result:
        turn = {"start": round(float(r.start), 3),
                "end": round(float(r.end), 3),
                "speaker": int(r.speaker)}
        if turns and turns[-1]["speaker"] == turn["speaker"] \
                and turn["start"] - turns[-1]["end"] < 0.3:
            turns[-1]["end"] = turn["end"]
        else:
            turns.append(turn)
    speakers = sorted({t["speaker"] for t in turns})
    payload = {
        "method": "sherpa-onnx (pyannote-segmentation-3.0 + eres2net "
                  "embeddings + fast clustering)",
        "speakers": len(speakers),
        "turns": turns,
    }
    Path(args.output).write_text(json.dumps(payload, indent=1))
    print(json.dumps({"status": "ok", "speakers": len(speakers),
                      "turns": len(turns)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
