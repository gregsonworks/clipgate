#!/usr/bin/env python3
"""Video Watcher: turn one video into an agent-readable watch package.

Usage:
  watch.py <url-or-local-file> [--slug NAME] [--language en]
           [--frame-every 120] [--scene-threshold 0.35] [--max-frames 80]
           [--max-frame-gap 40] [--flag-threshold 0.5]
           [--no-diarize] [--diarize-threshold 0.7]

The package lands in output/<slug>/ next to this script:
  transcript.md    full transcript, timestamped at least every 30 seconds;
                   speaker changes marked when diarization ran; words the
                   recogniser was unsure of flagged (see the footer)
  frames/          key frames (chapters, scene changes, periodic, gap fills)
  frames/index.md  frame time -> file map
  speakers.json    diarization turns, when diarization ran
  watch-report.md  the agent-facing brief (mechanical parts filled,
                   judgement sections marked for the watching agent)
  manifest.json    probe data and provenance

Built on standard parts, nothing house-specific. Every tool, model,
and directory below resolves from an environment variable with a
portable default; see the README Setup section for the full table.
  download     yt-dlp (CLIPGATE_YT_DLP, default: yt-dlp on PATH)
  probe/frames ffmpeg + ffprobe on PATH
  transcript   captions first when the source carries its own AND they
               cover the video (manual preferred, then auto-generated,
               pulled by yt-dlp as WebVTT and de-rolled). Coverage rule
               (Battery v1 failure mode 4): captions are accepted whole
               only at >=95% tail coverage; at partial coverage the
               uncovered head/tail is transcribed from audio and merged,
               so no speech is silently dropped. Otherwise the local
               whisper route: whisper_runner.py run by the interpreter
               named by CLIPGATE_STT_PYTHON (default: the project .venv
               from the README setup) with faster-whisper and the model
               named by CLIPGATE_WHISPER_MODEL (default "small", a
               faster-whisper model name downloaded on first use, or a
               path to a local model directory), which keeps per-word
               probabilities and takes a context prompt built from the
               title / channel / chapter names (context biasing). If
               the runner fails and CLIPGATE_TRANSCRIBE_HELPER names a
               chunked transcribe helper, that helper is the fallback
               (no probabilities, no biasing on that route); with no
               helper configured, a runner failure is a hard error.
  diarization  diarize_runner.py run by the interpreter named by
               CLIPGATE_DIAR_PYTHON (sherpa-onnx: pyannote
               segmentation 3.0 + ERes2Net speaker embeddings +
               clustering), all local, models in the directory named
               by CLIPGATE_DIAR_MODEL_DIR. Speaker turns land in
               speakers.json and as speaker-change markers in
               transcript.md. Diarization is optional: without the
               models or the package it is skipped, never fatal.

Fix round Nov 26, 2026 (Proving Battery v1 -> v2): distribution-aware
frame sampling (a guaranteed maximum frame gap; the dense rescue now
keys on the largest gap, not the scene count), context biasing,
captions coverage rule, low-confidence word flagging, speaker
diarization. See hidden_files/watcher-proving/battery-v2.md.

On-demand only: one video per run, only the video it is handed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return None
    return value.strip() or None


def _venv_python() -> Path | None:
    """The project virtualenv's interpreter, if the venv exists."""
    for cand in (TOOL_DIR / ".venv" / "bin" / "python",
                 TOOL_DIR / ".venv" / "Scripts" / "python.exe"):
        if cand.exists():
            return cand
    return None


def _lane_python(env_name: str) -> Path:
    """Interpreter for one runner lane (whisper, diarization, motion).

    Resolution order: the env var, the project .venv (the README
    setup creates one venv that serves every lane), then the
    interpreter running watch.py itself.
    """
    raw = _env(env_name)
    if raw:
        return Path(raw).expanduser()
    return _venv_python() or Path(sys.executable)


OUTPUT_DIR = Path(_env("CLIPGATE_OUTPUT_DIR")
                  or TOOL_DIR / "output").expanduser()
YT_DLP = _env("CLIPGATE_YT_DLP") or shutil.which("yt-dlp") or "yt-dlp"
STT_PYTHON = _lane_python("CLIPGATE_STT_PYTHON")
_helper = _env("CLIPGATE_TRANSCRIBE_HELPER")
TRANSCRIBE_HELPER = Path(_helper).expanduser() if _helper else None
WHISPER_MODEL = _env("CLIPGATE_WHISPER_MODEL") or "small"
WHISPER_RUNNER = TOOL_DIR / "whisper_runner.py"
DIAR_PYTHON = _lane_python("CLIPGATE_DIAR_PYTHON")
DIAR_RUNNER = TOOL_DIR / "diarize_runner.py"
CV2_PYTHON = _lane_python("CLIPGATE_CV2_PYTHON")
MOTION_RUNNER = TOOL_DIR / "motion_runner.py"
# Global-motion verdict thresholds (motion fix, 2026-12-01; calibrated
# in the motion lab on the six-render Aquila test set: camera-move
# renders measure out_share_med <= 0.081 and resid_p90_med <= 2.58,
# photographic-locomotion renders >= 0.202 and >= 4.54 — both
# thresholds sit in the empty band between the measured classes).
GLOBAL_OUT_SHARE_MIN = 0.12
GLOBAL_RESID_P90_MIN = 3.5
DIAR_MODEL_DIR = Path(_env("CLIPGATE_DIAR_MODEL_DIR")
                      or TOOL_DIR / "models-diar").expanduser()
DIAR_SEG_MODEL = DIAR_MODEL_DIR / \
    "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
DIAR_EMB_MODEL = DIAR_MODEL_DIR / "embedding.onnx"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def fail(msg: str) -> "SystemExit":
    print(f"ERROR: {msg}", file=sys.stderr)
    return SystemExit(1)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "video"


def fmt_time(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def probe(path: Path) -> dict:
    res = run(["ffprobe", "-v", "quiet", "-print_format", "json",
               "-show_format", "-show_streams", str(path)])
    if res.returncode != 0:
        raise fail(f"ffprobe failed on {path}: {res.stderr[-500:]}")
    return json.loads(res.stdout)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def streams_of(meta: dict, kind: str) -> list[dict]:
    return [s for s in meta.get("streams", [])
            if s.get("codec_type") == kind]


# ---------------------------------------------------------------- acquire

def fetch_captions(source: str, info: dict, src_dir: Path) -> tuple[Path | None, str | None]:
    """Pull the source's own captions when it carries them (YouTube first).

    Manual captions win over auto-generated ones. Returns (vtt_path, kind)
    where kind is "manual" or "auto-generated", or (None, None).
    """
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    for kind, table, flag in (("manual", manual, "--write-subs"),
                              ("auto-generated", auto, "--write-auto-subs")):
        langs = [k for k in table if k == "en" or k.startswith("en-")
                 or k.startswith("en.")]
        if not langs:
            continue
        res = run([str(YT_DLP), "--no-playlist", "--skip-download",
                   flag, "--sub-langs", "en.*", "--sub-format", "vtt",
                   "-o", str(src_dir / "video.%(ext)s"), source])
        vtts = sorted(src_dir.glob("video*.vtt"))
        if res.returncode == 0 and vtts:
            return vtts[0], kind
    return None, None


def vtt_segments(vtt_path: Path) -> list[dict]:
    """Parse a WebVTT file into timed segments.

    YouTube auto captions roll: each cue repeats the previous line and
    adds one new line. The cleanup keeps only the new text per cue.
    Segments are then grouped so no block spans more than about 30
    seconds and blocks break on pauses, matching the transcript shape
    the whisper route produces.
    """
    def parse_time(ts: str) -> float:
        parts = ts.strip().split(":")
        parts = [float(p) for p in parts]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        return parts[0] * 3600 + parts[1] * 60 + parts[2]

    raw: list[tuple[float, float, list[str]]] = []
    text = vtt_path.read_text(errors="replace")
    for block in re.split(r"\n\s*\n", text):
        m = re.search(r"(\d[\d:.]*)\s*-->\s*(\d[\d:.]*)", block)
        if not m:
            continue
        body = block[m.end():]
        body = re.sub(r"<[^>]+>", "", body)
        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if lines:
            raw.append((parse_time(m.group(1)), parse_time(m.group(2)),
                        lines))
    # de-roll: YouTube cues repeat the previous cue's tail lines and
    # append one new line. Drop the longest line prefix of this cue
    # that matches a line suffix of the previous cue; what remains is
    # the genuinely new text. Manual captions rarely repeat lines, so
    # this is a no-op for them.
    cleaned: list[tuple[float, float, str]] = []
    prev_lines: list[str] = []
    for start, end, lines in raw:
        overlap = 0
        for i in range(1, min(len(lines), len(prev_lines)) + 1):
            if lines[:i] == prev_lines[-i:]:
                overlap = i
        new_lines = lines[overlap:]
        prev_lines = lines
        if new_lines:
            cleaned.append((start, end, " ".join(new_lines)))
    segments: list[dict] = []
    cur: dict | None = None
    for start, end, body in cleaned:
        if cur is None or start - cur["end"] > 1.5 \
                or end - cur["start"] > 30:
            cur = {"start": start, "end": end, "text": body}
            segments.append(cur)
        else:
            cur["end"] = end
            cur["text"] += " " + body
    return segments


def acquire(source: str, work: Path) -> tuple[Path, dict]:
    """Return (video_path, info_dict). Downloads into work/ or copies local."""
    src_dir = work / "source"
    src_dir.mkdir(parents=True, exist_ok=True)
    if re.match(r"https?://", source):
        if shutil.which(YT_DLP) is None \
                and not Path(YT_DLP).expanduser().exists():
            raise fail(f"yt-dlp not found (looked for {YT_DLP!r}); "
                       "install yt-dlp or set CLIPGATE_YT_DLP to its "
                       "path (see README Setup)")
        res = run([str(YT_DLP), "--no-playlist", "--write-info-json",
                   "-f", "bv*[height<=720]+ba/b[height<=720]/b",
                   "--merge-output-format", "mp4",
                   "-o", str(src_dir / "video.%(ext)s"), source])
        info_files = list(src_dir.glob("*.info.json"))
        info = {}
        if info_files:
            info = json.loads(info_files[0].read_text())
        videos = [p for p in src_dir.iterdir()
                  if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
                  and not p.name.endswith(".info.json")]
        if res.returncode != 0 or not videos:
            tail = (res.stderr or res.stdout)[-800:]
            raise fail(f"download failed for {source}\n{tail}")
        info.setdefault("webpage_url", source)
        return videos[0], info
    local = Path(source).expanduser()
    if not local.exists():
        raise fail(f"local file not found: {source}")
    dest = src_dir / local.name
    if local.resolve() != dest.resolve():
        shutil.copy2(local, dest)
    return dest, {"title": local.stem, "webpage_url": str(local)}


# ---------------------------------------------------------------- frames

def scene_times(video: Path, threshold: float, work: Path) -> list[float]:
    """Timestamps where ffmpeg scene detection fires."""
    res = run(["ffmpeg", "-hide_banner", "-i", str(video),
               "-vf", f"select='gt(scene,{threshold})',showinfo",
               "-vsync", "vfr", "-f", "null", "-"])
    times = []
    for line in res.stderr.splitlines():
        if "showinfo" in line and "pts_time:" in line:
            m = re.search(r"pts_time:([0-9.]+)", line)
            if m:
                times.append(float(m.group(1)))
    return times


def grab_frame(video: Path, t: float, out: Path) -> bool:
    res = run(["ffmpeg", "-hide_banner", "-loglevel", "error",
               "-ss", f"{t:.2f}", "-i", str(video),
               "-frames:v", "1", "-q:v", "3", str(out)])
    return res.returncode == 0 and out.exists() and out.stat().st_size > 0


def extract_frames(video: Path, frames_dir: Path, duration: float,
                   chapters: list[dict], every: int, threshold: float,
                   max_frames: int, work: Path,
                   max_gap: int = 40) -> tuple[list[dict], dict]:
    """Sample frames with a guaranteed maximum gap (Battery fix 1).

    Candidates come from chapters, scene changes and the periodic
    ladder, as before. Then a fill pass walks the timeline and inserts
    evenly spaced "gap fill" frames wherever two neighbours sit more
    than max_gap seconds apart (head and tail included), so coverage
    no longer depends on how much motion the scene detector happens
    to see. This replaces the old rescue, which keyed on the scene
    COUNT and stayed silent when scenes clustered in one stretch.
    If the cap binds, the closest pair loses its lower-priority
    member (scene changes first, then periodic, then gap fills;
    chapter starts are kept last).
    """
    wanted: dict[float, str] = {}
    for ch in chapters:
        wanted[float(ch.get("start_time", 0))] = "chapter start"
    scenes = [st for st in scene_times(video, threshold, work)
              if st <= duration]
    t = 0.0
    while t < duration:
        wanted.setdefault(t, "periodic")
        t += every
    for st in scenes:
        wanted[st] = "scene change"
    # End-of-render guarantee (ClipGate proof pass fix 3, Nov 30 2026):
    # the end-card window and the final frame are always sampled,
    # whatever the ladder and scene detector did, so loop and end-card
    # checks grade evidence, not sampling gaps.
    if duration > 0.2:
        wanted[duration - 0.05] = "final frame"
        for back in (1.0, 2.0):
            if duration - back > 0.1:
                wanted[duration - back] = "end-card window"
    # dedupe: drop times within 1.5s of a kept time; on a collision the
    # higher-priority reason wins (the end-of-render anchors outrank
    # everything, so the guarantee survives dedupe). Exception: inside
    # the tail zone (last 3.5s) the window shrinks to 0.4s — on a
    # looping reel the end card can sit a second before the final
    # frame, and the 1.5s rule ate exactly that card frame in the
    # fix-pass re-grade (Reel 03: card at ~10s, final frame 10.95s).
    priority = {"final frame": 9, "end-card window": 8,
                "chapter start": 3, "gap fill": 2, "periodic": 1,
                "scene change": 0}
    kept: list[tuple[float, str]] = []
    for t, why in sorted(wanted.items()):
        if kept:
            window = 0.4 if t >= duration - 3.5 else 1.5
            if t - kept[-1][0] < window:
                if priority.get(why, 0) > priority.get(kept[-1][1], 0):
                    kept[-1] = (t, why)
                continue
        kept.append((t, why))
    # gap fill: split every over-long interval evenly so each piece
    # is <= max_gap and >= max_gap/2 where possible
    filled: list[tuple[float, str]] = []
    bounds = [t for t, _ in kept]
    reason = dict(kept)
    points = [0.0] + bounds + [duration]
    all_times: list[tuple[float, str]] = [(t, reason[t]) for t in bounds]
    for a, b in zip(points, points[1:]):
        gap = b - a
        if gap > max_gap:
            n = int(gap // max_gap) + 1
            for i in range(1, n):
                ft = a + gap * i / n
                if 0 < ft < duration:
                    all_times.append((ft, "gap fill"))
    all_times.sort(key=lambda x: x[0])
    deduped: list[tuple[float, str]] = []
    for t, why in all_times:
        if deduped:
            window = 0.4 if t >= duration - 3.5 else 1.5
            if t - deduped[-1][0] < window:
                if priority.get(why, 0) > \
                        priority.get(deduped[-1][1], 0):
                    deduped[-1] = (t, why)
                continue
        deduped.append((t, why))
    kept = deduped
    # cap: thin the closest pair, lower priority first (priority map
    # defined at the dedupe step above; the end-of-render anchors sit
    # at the top of it, so the cap cannot thin them away either)
    while len(kept) > max_frames:
        best_i, best_gap = 0, float("inf")
        for i in range(len(kept) - 1):
            g = kept[i + 1][0] - kept[i][0]
            if g < best_gap:
                best_gap, best_i = g, i
        a, b = kept[best_i], kept[best_i + 1]
        drop = best_i if priority.get(a[1], 0) <= priority.get(b[1], 0) \
            else best_i + 1
        kept.pop(drop)
    times = [t for t, _ in kept]
    gaps = [b - a for a, b in zip([0.0] + times, times + [duration])]
    stats = {
        "count": len(times),
        "worst_gap_seconds": round(max(gaps), 1) if gaps else None,
        "max_gap_target": max_gap,
        "gap_fills": sum(1 for _, w in kept if w == "gap fill"),
        "scenes_detected": len(scenes),
    }
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for t, why in kept:
        name = f"frame-{fmt_time(t).replace(':', '')}.jpg"
        if grab_frame(video, t, frames_dir / name):
            frames.append({"time": t, "stamp": fmt_time(t),
                           "file": f"frames/{name}", "reason": why})
    stats["count"] = len(frames)
    return frames, stats


def ocr_frames(frames: list[dict], frames_dir: Path) -> dict[str, str]:
    """OCR with tesseract when present; empty dict when unavailable."""
    if not shutil.which("tesseract"):
        return {}
    results = {}
    for fr in frames:
        res = run(["tesseract", str(frames_dir.parent / fr["file"]),
                   "stdout", "--psm", "6"])
        text = (res.stdout or "").strip()
        if text:
            results[fr["file"]] = text
    return results


# ------------------------------------------------- measurement & checks
# ClipGate proof pass fixes 2, 4, 5, 6, 7, 8 and the cross-version
# delta grade (Nov 30, 2026). Everything in this section is measured
# locally with ffmpeg / PIL / numpy; nothing leaves the machine.

LOGO_PASS = 0.75          # calibrated on the proof set: official art
                          # 0.95, hand-drawn shields 0.59–0.64, absent
                          # 0.29 (grayscale NCC; see fix-pass log)
SEAM_PASS = 8.0           # mean abs luma diff, first vs final frame
LUFS_TARGET, LUFS_TOL = -14.0, 1.5
PEAK_CEILING = -1.0


def measure_audio(video: Path, duration: float) -> dict:
    """EBU R128 loudness + silence spans (fix 2).

    A render with an audio stream gets real numbers; designed silence
    measures as silence (-inf LUFS, full-span silence) instead of
    being unjudgeable.
    """
    out: dict = {"integrated_lufs": None, "true_peak_dbfs": None,
                 "silence_spans": [], "silence_seconds": 0.0,
                 "all_silence": False}
    res = run(["ffmpeg", "-hide_banner", "-i", str(video), "-vn",
               "-af", "ebur128=peak=true", "-f", "null", "-"])
    hits = re.findall(r"I:\s+(-?[0-9.]+|-inf) LUFS", res.stderr)
    if hits and hits[-1] != "-inf":
        out["integrated_lufs"] = float(hits[-1])
    peaks = re.findall(r"Peak:\s+(-?[0-9.]+|-inf) dBFS", res.stderr)
    if peaks and peaks[-1] != "-inf":
        out["true_peak_dbfs"] = float(peaks[-1])
    res2 = run(["ffmpeg", "-hide_banner", "-i", str(video), "-vn",
                "-af", "silencedetect=noise=-50dB:d=0.4",
                "-f", "null", "-"])
    starts = [float(x) for x in
              re.findall(r"silence_start: ([0-9.]+)", res2.stderr)]
    ends = [float(x) for x in
            re.findall(r"silence_end: ([0-9.]+)", res2.stderr)]
    spans = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else duration
        spans.append({"start": round(s, 2), "end": round(e, 2)})
    out["silence_spans"] = spans
    out["silence_seconds"] = round(sum(s["end"] - s["start"]
                                       for s in spans), 2)
    out["all_silence"] = out["integrated_lufs"] is None
    return out


def signalstats_series(video: Path, duration: float,
                       crop: str | None = None) -> list[dict]:
    """Per-step luma difference (YDIF) and mean luma (YAVG).

    Full-frame by default; crop="center" reads the middle quarter,
    crop="corner" the top-left quarter. ARBITRATION (2026-12-01,
    motion lab): this centre/corner split does NOT separate subject
    motion from camera moves and is supporting evidence only. Luma
    difference confounds texture distribution with motion type — on
    Reels 02/03 the corner crop is low-texture, so its YDIF stays
    near zero under a push-in while the textured centre dominates,
    exactly the signature genuine locomotion produces on
    Thanksgiving v3/v4. No threshold on these series separates the
    classes. The verdict source for locomotion is the global-motion
    check (measure_motion_global); see motion_runner.py.
    """
    fps = 4.0 if duration <= 300 else max(0.5, 600.0 / duration)
    vf = f"scale=160:-2,fps={fps},signalstats,metadata=print"
    if crop == "center":
        vf = ("crop=iw/2:ih/2," + vf)
    elif crop == "corner":
        vf = ("crop=iw/4:ih/4:0:0," + vf)
    res = run(["ffmpeg", "-hide_banner", "-i", str(video),
               "-vf", vf, "-f", "null", "-"])
    rows: list[dict] = []
    cur: dict | None = None
    for line in res.stderr.splitlines():
        m = re.search(r"frame:\d+\s+pts:\d+\s+pts_time:([0-9.]+)", line)
        if m:
            cur = {"t": float(m.group(1))}
            rows.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r"lavfi\.signalstats\.YDIF=([0-9.]+)", line)
        if m:
            cur["ydif"] = float(m.group(1))
        m = re.search(r"lavfi\.signalstats\.YAVG=([0-9.]+)", line)
        if m:
            cur["yavg"] = float(m.group(1))
    return [r for r in rows if "ydif" in r]


def summarise_motion(full: list[dict], center: list[dict],
                     frame_times: list[float],
                     duration: float,
                     corner: list[dict] | None = None) -> dict:
    """Interval motion table + abrupt-change flags (fix 4)."""
    def bucket(series: list[dict], a: float, b: float) -> list[float]:
        return [r["ydif"] for r in series if a <= r["t"] < b]
    raw_bounds = [0.0] + sorted(frame_times) + [duration]
    bounds = [raw_bounds[0]]
    for b in raw_bounds[1:]:
        if b - bounds[-1] >= 0.3 or b == raw_bounds[-1]:
            bounds.append(b)
    intervals = []
    subject_motion = False
    for a, b in zip(bounds, bounds[1:]):
        f = bucket(full, a, b)
        c = bucket(center, a, b)
        k = bucket(corner, a, b) if corner else []
        fm = sum(f) / len(f) if f else 0.0
        cm = sum(c) / len(c) if c else 0.0
        km = sum(k) / len(k) if k else 0.0
        if fm < 0.7:
            cls = "no change evidenced"
        elif cm > 2.0 and cm > 1.5 * fm and cm >= km:
            cls = "localised change — subject motion evidenced"
            subject_motion = True
        elif fm > 2.0 and km > cm:
            cls = "global change — push-in/zoom pattern (corners " \
                  "move more than the centre; not locomotion)"
        elif fm > 2.0:
            cls = "global change — camera move or transition"
        else:
            cls = "weak change"
        intervals.append({"from": round(a, 2), "to": round(b, 2),
                          "mean_ydif": round(fm, 2),
                          "center_ydif": round(cm, 2),
                          "corner_ydif": round(km, 2), "class": cls})
    abrupt = [{"t": r["t"], "ydif": r["ydif"]}
              for r in full if r["ydif"] > 25.0]
    return {"intervals": intervals, "subject_motion": subject_motion,
            "abrupt_changes": abrupt,
            "mean_ydif": round(sum(r["ydif"] for r in full)
                               / len(full), 2) if full else 0.0}


def measure_motion_global(video: Path, work: Path) -> dict | None:
    """Global-motion check (motion fix, 2026-12-01): fit a global
    camera transform per frame pair and measure the residual motion
    it cannot explain (motion_runner.py, cv2 lane — the same runner
    pattern as whisper/diarize). This is the verdict source for
    locomotion. The centre-vs-corner frame-difference discriminator
    it replaces certified push-ins over stills as subject motion on
    Reels 02/03 and Thanksgiving v2 against ground truth (motion
    lab arbitration, 2026-12-01). Returns None when the cv2 lane is
    unavailable; locomotion then grades AGENT JUDGEMENT, never a
    measured verdict from the discriminator."""
    if not CV2_PYTHON.exists() or not MOTION_RUNNER.exists():
        return None
    try:
        res = run([str(CV2_PYTHON), str(MOTION_RUNNER), str(video),
                   str(work)], timeout=1800)
        out = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        return None
    if out.get("status") != "measured":
        return None
    out["subject_motion"] = bool(
        out["out_share_med"] >= GLOBAL_OUT_SHARE_MIN
        or out["resid_p90_med"] >= GLOBAL_RESID_P90_MIN)
    out["method"] = ("global affine fit per frame pair (RANSAC); "
                     "residual motion beyond the camera transform")
    return out


def probe_integrity(video: Path, work: Path, duration: float) -> dict:
    """Full decode, freeze spans, loop seam (fix 6)."""
    out: dict = {"decode_errors": [], "freeze_spans": [],
                 "seam_diff": None}
    res = run(["ffmpeg", "-hide_banner", "-v", "error",
               "-i", str(video), "-f", "null", "-"])
    errs = [ln.strip() for ln in res.stderr.splitlines() if ln.strip()]
    out["decode_errors"] = errs[:10]
    out["decode_error_count"] = len(errs)
    res = run(["ffmpeg", "-hide_banner", "-i", str(video),
               "-vf", "freezedetect=n=-60dB:d=0.5", "-f", "null", "-"])
    starts = [float(x) for x in
              re.findall(r"freeze_start: ([0-9.]+)", res.stderr)]
    ends = [float(x) for x in
            re.findall(r"freeze_end: ([0-9.]+)", res.stderr)]
    durs = [float(x) for x in
            re.findall(r"freeze_duration: ([0-9.]+)", res.stderr)]
    for i, s in enumerate(starts):
        out["freeze_spans"].append({
            "start": s,
            "end": ends[i] if i < len(ends) else duration,
            "duration": durs[i] if i < len(durs) else None})
    first = work / "seam-first.jpg"
    last = work / "seam-last.jpg"
    if grab_frame(video, 0.1, first) and \
            grab_frame(video, max(0.1, duration - 0.1), last):
        try:
            from PIL import Image
            import numpy as np
            a = np.asarray(Image.open(first).convert("L")
                           .resize((96, 96)), dtype=float)
            b = np.asarray(Image.open(last).convert("L")
                           .resize((96, 96)), dtype=float)
            out["seam_diff"] = round(float(np.abs(a - b).mean()), 2)
        except Exception:
            out["seam_diff"] = None
    return out


def verified_specs(meta: dict, path: Path) -> dict:
    """Codec / colour / faststart block (fix 7)."""
    vs = streams_of(meta, "video")
    aus = streams_of(meta, "audio")
    v = vs[0] if vs else {}
    specs: dict = {
        "video_codec": v.get("codec_name"),
        "width": v.get("width"), "height": v.get("height"),
        "pixel_format": v.get("pix_fmt"),
        "color_range": v.get("color_range"),
        "color_space": v.get("color_space"),
        "color_transfer": v.get("color_transfer"),
        "color_primaries": v.get("color_primaries"),
        "audio_codec": aus[0].get("codec_name") if aus else None,
        "faststart": None,
    }
    fps = v.get("avg_frame_rate") or "0/1"
    try:
        num, den = fps.split("/")
        specs["fps"] = round(float(num) / float(den), 2) if \
            float(den) else None
    except Exception:
        specs["fps"] = None
    try:
        data = path.read_bytes()
        moov = data.find(b"moov")
        mdat = data.find(b"mdat")
        if moov >= 0 and mdat >= 0:
            specs["faststart"] = moov < mdat
    except Exception:
        pass
    return specs


def logo_match(frame_path: Path, ref_path: Path) -> dict:
    """Template-match the reference shield in a frame (fix 5).

    The reference master is shield + wordmark on transparency; the
    end cards composite the shield alone, so the template is the
    shield crop (top 70%), composited on black. Multi-scale
    zero-normalised cross-correlation on grayscale, FFT-based.
    Grayscale beat edge maps in calibration by a wide margin
    (official 0.95 vs drawn 0.59–0.64 vs absent 0.29, against
    0.50 / 0.25 / 0.15 on edges). Returns the best score 0..1 and
    where it was found.
    """
    import numpy as np
    from PIL import Image
    ref = Image.open(ref_path).convert("RGBA")
    shield = ref.crop((0, 0, ref.width, int(ref.height * 0.70)))
    bg = Image.new("RGBA", shield.size, (0, 0, 0, 255))
    templ_src = Image.alpha_composite(bg, shield).convert("L")
    frame = Image.open(frame_path).convert("L")
    fw = 360
    fh = int(frame.height * fw / frame.width)
    farr = np.asarray(frame.resize((fw, fh)), dtype=float)
    best = {"score": 0.0, "scale": None, "x": None, "y": None}
    for i in range(25, 100, 5):
        frac = i / 100
        tw = int(fw * frac)
        th = int(templ_src.height * tw / templ_src.width)
        if th >= fh or tw >= fw:
            continue
        tarr = np.asarray(templ_src.resize((tw, th)), dtype=float)
        t = tarr - tarr.mean()
        tenergy = float((t * t).sum())
        if tenergy == 0:
            continue
        # Cross-correlation via the correlation theorem: F(f) *
        # conj(F(t)), no template flip (flip + conjugate matches the
        # mirror image and wrecks the normalisation — caught by a
        # synthetic paste test in the fix pass). Index (y, x) of the
        # result is the template's top-left corner directly.
        corr = np.fft.irfft2(
            np.fft.rfft2(farr, (fh + th, fw + tw)) *
            np.conj(np.fft.rfft2(t, (fh + th, fw + tw))),
            s=(fh + th, fw + tw))[:fh - th + 1, :fw - tw + 1]
        ones = np.ones_like(tarr)
        ii = np.pad(farr, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        jj = np.pad(farr * farr, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        win_sum = (ii[th:, tw:] - ii[:-th, tw:] - ii[th:, :-tw]
                   + ii[:-th, :-tw])
        win_sq = (jj[th:, tw:] - jj[:-th, tw:] - jj[th:, :-tw]
                  + jj[:-th, :-tw])
        n = th * tw
        denom = np.sqrt(np.maximum(win_sq - win_sum ** 2 / n, 0)
                        * tenergy)
        with np.errstate(invalid="ignore", divide="ignore"):
            ncc = np.where(denom > 0, corr / denom, 0)
        idx = int(np.argmax(ncc))
        y, x = np.unravel_index(idx, ncc.shape)
        if float(ncc[y, x]) > best["score"]:
            best = {"score": round(float(ncc[y, x]), 3),
                    "scale": frac, "x": int(x), "y": int(y)}
    best["pass"] = best["score"] >= LOGO_PASS
    return best


def label_transitions(frames: list[dict], frames_dir: Path) -> None:
    """Flag mid-fade / mid-crossfade frames (fix 8).

    A frame is transitional when it differs strongly from BOTH
    neighbours and its mean luma sits between theirs — the fade
    signature. Graders were failing renders on these frames'
    ghosting and half-legible headlines; the label tells the reader
    to grade them as transitions, not as content.
    """
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return
    thumbs = []
    for fr in frames:
        try:
            im = Image.open(frames_dir.parent / fr["file"]) \
                .convert("L").resize((64, 64))
            arr = np.asarray(im, dtype=float)
        except Exception:
            arr = None
        thumbs.append(arr)
    for i, fr in enumerate(frames):
        if i == 0 or i == len(frames) - 1 or thumbs[i] is None \
                or thumbs[i - 1] is None or thumbs[i + 1] is None:
            continue
        d_prev = float(np.abs(thumbs[i] - thumbs[i - 1]).mean())
        d_next = float(np.abs(thumbs[i] - thumbs[i + 1]).mean())
        if d_prev < 6 or d_next < 6:
            continue
        # A true fade/crossfade frame is (near) a convex blend of its
        # neighbours; a merely busy motion frame is not. Test the
        # blend reconstruction before labelling — the first version of
        # this check (diffs + luma-between) labelled half of a healthy
        # render transitional.
        best = None
        for a in (0.25, 0.4, 0.5, 0.6, 0.75):
            blend = a * thumbs[i - 1] + (1 - a) * thumbs[i + 1]
            resid = float(np.abs(thumbs[i] - blend).mean())
            if best is None or resid < best:
                best = resid
        if best is not None and best < 0.45 * min(d_prev, d_next):
            fr["transition"] = True


def audio_spec_ok(meas: dict | None) -> bool | None:
    """True/False against the watcher's audio spec; None when no audio."""
    if meas is None:
        return None
    if meas.get("all_silence"):
        return False
    lufs = meas.get("integrated_lufs")
    peak = meas.get("true_peak_dbfs")
    if lufs is None or peak is None:
        return False
    return abs(lufs - LUFS_TARGET) <= LUFS_TOL and peak <= PEAK_CEILING


def check_requirements(req_lines: list[str], ctx: dict) -> list[dict]:
    """Grade quoted requirements against measured evidence (fix 5).

    Machine-checkable requirements (logo, loudness, motion, loop)
    get a measured PASS/FAIL with the numbers attached. The rest are
    returned as AGENT JUDGEMENT with the evidence pointers, never
    silently passed.
    """
    results = []
    for raw in req_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        item = {"requirement": line, "status": "AGENT JUDGEMENT",
                "evidence": "frames/index.md + manifest.json"}
        if "logo" in low and ctx.get("logo"):
            lg = ctx["logo"]
            item["status"] = "PASS" if lg["pass"] else "FAIL"
            item["evidence"] = (f"reference template match on the "
                                f"end-card window (best frame "
                                f"{lg.get('frame', 'n/a')}): score "
                                f"{lg['score']} (pass at {LOGO_PASS}), "
                                f"scale {lg['scale']}")
        elif ("lufs" in low or "loudness" in low or "peak" in low
              or "audio" in low) and "logo" not in low:
            meas = ctx.get("audio_meas")
            if meas is None:
                item["status"] = "FAIL"
                item["evidence"] = "no audio track in the render"
            elif meas.get("all_silence"):
                item["status"] = "FAIL"
                item["evidence"] = "audio track measures as silence"
            else:
                ok = audio_spec_ok(meas)
                item["status"] = "PASS" if ok else "FAIL"
                item["evidence"] = (
                    f"integrated {meas.get('integrated_lufs')} LUFS "
                    f"(target {LUFS_TARGET} ±{LUFS_TOL}), true peak "
                    f"{meas.get('true_peak_dbfs')} dBFS (ceiling "
                    f"{PEAK_CEILING})")
        elif "move" in low or "motion" in low or "locomotion" in low:
            gm = ctx.get("motion_global")
            if gm:
                item["status"] = "PASS" if gm["subject_motion"] \
                    else "FAIL"
                item["evidence"] = (
                    "global-motion check: residual outlier share "
                    f"{gm['out_share_med']} (locomotion at "
                    f">={GLOBAL_OUT_SHARE_MIN}), residual p90 "
                    f"{gm['resid_p90_med']}px (locomotion at "
                    f">={GLOBAL_RESID_P90_MIN}px), {gm['pairs']} "
                    "frame pairs — subject motion "
                    + ("evidenced: motion a fitted camera transform "
                       "cannot explain is present"
                       if gm["subject_motion"] else
                       "not evidenced: a fitted camera transform "
                       "explains the change (camera move over "
                       "stills)"))
            else:
                item["status"] = "AGENT JUDGEMENT"
                item["evidence"] = (
                    "global-motion check unavailable on this run; "
                    "the frame-difference table is supporting "
                    "evidence only — its centre/corner discriminator "
                    "is not verdict-grade (known to read push-ins "
                    "as locomotion)")
        elif "loop" in low:
            integ = ctx.get("integrity") or {}
            sd = integ.get("seam_diff")
            if sd is not None:
                item["status"] = "PASS" if sd <= SEAM_PASS else "FAIL"
                item["evidence"] = (f"first/final frame difference "
                                    f"{sd} (seamless at ≤{SEAM_PASS})")
        results.append(item)
    return results


def measure_render(video: Path, work: Path, meta: dict) -> dict:
    """The measured block for one render (used for delta grading)."""
    duration = float(meta["format"].get("duration", 0))
    has_audio = bool(streams_of(meta, "audio"))
    full = signalstats_series(video, duration)
    center = signalstats_series(video, duration, crop="center")
    corner = signalstats_series(video, duration, crop="corner")
    anchors = [float(t) for t in range(2, int(duration), 2)]
    return {
        "duration": duration,
        "audio_meas": measure_audio(video, duration)
        if has_audio else None,
        "motion": summarise_motion(full, center, anchors, duration,
                                   corner=corner),
        "motion_global": measure_motion_global(video, work),
        "integrity": probe_integrity(video, work, duration),
        "specs": verified_specs(meta, video),
    }


def _final_frame_logo(video: Path, meta: dict, work: Path, tag: str,
                      reference: Path | None) -> dict | None:
    """Best logo match across the end-card window (see main())."""
    if reference is None:
        return None
    dur = float(meta["format"].get("duration", 0))
    best = None
    for back in (0.05, 1.05, 2.05, 3.05):
        f = work / f"delta-final-{tag}-{back}.jpg"
        if dur - back > 0.1 and grab_frame(video, dur - back, f):
            cand = logo_match(f, reference)
            if best is None or cand["score"] > best["score"]:
                best = cand
    return best


def change_series(a: Path, b: Path, dur: float) -> list[dict]:
    """Where two versions actually differ, per 2s interval.

    Blend-difference luma between the renders at matched times,
    summarised so a fix verdict can point at the seconds that moved.
    """
    fps = 2.0 if dur <= 300 else max(0.25, 150.0 / dur)
    fc = (f"[0:v]scale=160:-2,fps={fps}[a];[1:v]scale=160:-2,"
          f"fps={fps}[b];[a][b]blend=all_mode=difference,"
          "signalstats,metadata=print")
    res = run(["ffmpeg", "-hide_banner", "-i", str(a), "-i", str(b),
               "-filter_complex", fc, "-f", "null", "-"])
    rows: list[dict] = []
    cur: dict | None = None
    for line in res.stderr.splitlines():
        m = re.search(r"frame:\d+\s+pts:\d+\s+pts_time:([0-9.]+)", line)
        if m:
            cur = {"t": float(m.group(1))}
            rows.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r"lavfi\.signalstats\.YAVG=([0-9.]+)", line)
        if m:
            cur["yavg"] = float(m.group(1))
    out = []
    t = 0.0
    while t < dur:
        vals = [r["yavg"] for r in rows
                if t <= r["t"] < t + 2.0 and "yavg" in r]
        mean = sum(vals) / len(vals) if vals else 0.0
        out.append({"from": round(t, 1), "to": round(min(t + 2, dur), 1),
                    "mean_change": round(mean, 2),
                    "changed": mean > 3.0})
        t += 2.0
    return out


def delta_grade(new_video: Path, new_meta: dict, new_block: dict,
                new_logo: dict | None, prev_video: Path,
                prev_work: Path, fix_lines: list[str],
                reference: Path | None) -> dict:
    """Cross-version delta grade — ClipGate's novel capability.

    Takes the previous version of a render plus the fix list ordered
    after its last pass, and grades the new version on the only two
    questions iteration actually asks: did each ordered fix land,
    and did anything that was already right regress? Neither Clipy
    (intake only) nor VibeVideoAgent (fix-confirm within one video)
    grades version against version.
    """
    prev_meta = probe(prev_video)
    prev = measure_render(prev_video, prev_work, prev_meta)
    prev_logo = _final_frame_logo(prev_video, prev_meta, prev_work,
                                  "prev", reference)
    dur = min(new_block["duration"], prev["duration"])
    changes = change_series(prev_video, new_video, dur) if dur > 0 \
        else []

    def verdict(old_ok: bool | None, new_ok: bool | None) -> str:
        if old_ok is None or new_ok is None:
            return "NOT MEASURED"
        if new_ok and not old_ok:
            return "LANDED"
        if old_ok and new_ok:
            return "HELD (was already right)"
        if old_ok and not new_ok:
            return "REGRESSED"
        return "NOT LANDED"

    def logo_ok(lg: dict | None) -> bool | None:
        return lg["pass"] if lg else None

    def loop_ok(block: dict) -> bool | None:
        sd = block["integrity"].get("seam_diff")
        return (sd <= SEAM_PASS) if sd is not None else None

    def motion_ok(block: dict) -> bool:
        gm = block.get("motion_global")
        if gm:
            return bool(gm["subject_motion"])
        return bool(block["motion"]["subject_motion"])

    fixes = []
    for raw in fix_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        item: dict = {"fix": line}
        if "logo" in low:
            item["verdict"] = verdict(logo_ok(prev_logo),
                                      logo_ok(new_logo))
            item["evidence"] = (
                f"logo match {prev_logo['score'] if prev_logo else '—'}"
                f" → {new_logo['score'] if new_logo else '—'} "
                f"(pass at {LOGO_PASS})")
        elif "lufs" in low or "loudness" in low or "peak" in low \
                or "audio" in low:
            item["verdict"] = verdict(audio_spec_ok(prev["audio_meas"]),
                                      audio_spec_ok(
                                          new_block["audio_meas"]))
            item["evidence"] = (
                f"LUFS {prev['audio_meas'] and prev['audio_meas'].get('integrated_lufs')}"
                f" → {new_block['audio_meas'] and new_block['audio_meas'].get('integrated_lufs')}, "
                f"peak {prev['audio_meas'] and prev['audio_meas'].get('true_peak_dbfs')}"
                f" → {new_block['audio_meas'] and new_block['audio_meas'].get('true_peak_dbfs')}")
        elif "move" in low or "motion" in low or "locomotion" in low:
            item["verdict"] = verdict(motion_ok(prev),
                                      motion_ok(new_block))
            item["evidence"] = (
                f"subject motion {'evidenced' if motion_ok(prev) else 'not evidenced'}"
                f" → {'evidenced' if motion_ok(new_block) else 'not evidenced'}")
        elif "loop" in low:
            item["verdict"] = verdict(loop_ok(prev),
                                      loop_ok(new_block))
            item["evidence"] = (
                f"seam diff {prev['integrity'].get('seam_diff')} → "
                f"{new_block['integrity'].get('seam_diff')} "
                f"(seamless at ≤{SEAM_PASS})")
        else:
            item["verdict"] = "AGENT JUDGEMENT"
            moved = [f"{c['from']:.0f}–{c['to']:.0f}s"
                     for c in changes if c["changed"]]
            item["evidence"] = ("pixels changed in: "
                                + (", ".join(moved) if moved
                                   else "no interval")
                                + " — judge the fix from the frames "
                                  "in those seconds")
        fixes.append(item)

    regressions = []
    for name, old_ok, new_ok in (
            ("audio spec", audio_spec_ok(prev["audio_meas"]),
             audio_spec_ok(new_block["audio_meas"])),
            ("official logo", logo_ok(prev_logo), logo_ok(new_logo)),
            ("subject motion", motion_ok(prev), motion_ok(new_block)),
            ("loop seam", loop_ok(prev), loop_ok(new_block))):
        if old_ok and not new_ok:
            regressions.append(f"{name}: was right in the previous "
                               "version, fails in this one")
    if prev["integrity"].get("decode_error_count", 0) == 0 and \
            new_block["integrity"].get("decode_error_count", 0) > 0:
        regressions.append("stream decode: clean before, "
                           "errors now")
    if len(new_block["integrity"].get("freeze_spans", [])) > \
            len(prev["integrity"].get("freeze_spans", [])):
        regressions.append(
            f"frozen spans: {len(prev['integrity'].get('freeze_spans', []))}"
            f" → {len(new_block['integrity'].get('freeze_spans', []))}")
    return {
        "previous": str(prev_video),
        "previous_sha256": sha256_file(prev_video),
        "previous_duration": prev["duration"],
        "fixes": fixes,
        "regressions": regressions,
        "change_intervals": changes,
        "duration_delta": round(new_block["duration"]
                                - prev["duration"], 2),
    }


# ---------------------------------------------------------------- transcript

def build_context_prompt(info: dict) -> tuple[str, list[str]]:
    """Context-biasing prompt for whisper (Battery fix 3).

    Built from the title, the uploader/channel, and chapter titles:
    capitalised name sequences and acronyms are collected as terms,
    and for local files (where the title is just the file stem) the
    stem tokens are title-cased so e.g. rita-pierson still offers
    whisper the spelling "Pierson". The prompt is a plain statement
    whisper conditions on; it biases token choice, it does not
    guarantee it (Battery v2 measures the difference).
    """
    title = (info.get("title") or "").strip()
    uploader = (info.get("uploader") or info.get("channel") or "").strip()
    chapter_titles = [c.get("title", "") for c in info.get("chapters") or []]
    names: list[str] = []

    def add(term: str) -> None:
        term = " ".join(term.split()).strip(" -–—:.")
        if len(term) > 1 and term.lower() not in [n.lower() for n in names]:
            names.append(term)

    for text in [uploader, title] + chapter_titles:
        for m in re.findall(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|[A-Z]{2,}",
                            text or ""):
            add(m)
    if not names:
        # local file: the stem is all we have; title-case its tokens
        for tok in re.split(r"[-_\s]+", title):
            if tok:
                add(tok.capitalize())
    head = title
    if uploader and uploader.lower() not in title.lower():
        head = f"{title} by {uploader}" if title else uploader
    parts = [head] if head else []
    if names:
        parts.append("Names and terms: " + ", ".join(names[:12]))
    return ". ".join(parts)[:400], names


def group_words(words: list[dict], flag_threshold: float) -> list[dict]:
    """Group a flat word list into transcript segments.

    Same shape the chunked helper produces: a new segment on a >1s gap
    or when the span passes 30s. Each segment carries its flagged
    low-confidence words (probability under flag_threshold).
    """
    groups: list[dict] = []
    for word in words:
        if not groups or word["start"] - groups[-1]["end"] > 1 \
                or word["end"] - groups[-1]["start"] > 30:
            groups.append({"start": word["start"], "end": word["end"],
                           "text": word["text"], "_words": [word]})
        else:
            groups[-1]["end"] = word["end"]
            groups[-1]["text"] += word["text"]
            groups[-1]["_words"].append(word)
    for g in groups:
        g["flagged"] = [
            {"word": w["text"].strip(), "probability": w["probability"],
             "start": w["start"]}
            for w in g.pop("_words")
            if w.get("probability") is not None
            and w["probability"] < flag_threshold and w["text"].strip()]
    return groups


def run_whisper_runner(audio: Path, work: Path, language: str | None,
                       prompt: str, flag_threshold: float,
                       threads: int, tag: str) -> list[dict] | None:
    """One faster-whisper pass via whisper_runner.py; None on failure."""
    if not STT_PYTHON.exists():
        print(f"whisper runner skipped: interpreter not found at "
              f"{STT_PYTHON} (set CLIPGATE_STT_PYTHON; see README "
              "Setup)", file=sys.stderr)
        return None
    work.mkdir(parents=True, exist_ok=True)
    out_json = work / f"whisper-{tag}.json"
    cmd = [str(STT_PYTHON), str(WHISPER_RUNNER),
           "--input", str(audio), "--model", str(WHISPER_MODEL),
           "--output", str(out_json), "--threads", str(threads)]
    if language:
        cmd += ["--language", language]
    if prompt:
        cmd += ["--initial-prompt", prompt]
    res = run(cmd)
    if res.returncode != 0 or not out_json.exists():
        print(f"whisper runner failed ({tag}): "
              f"{(res.stderr or '')[-300:]}", file=sys.stderr)
        return None
    payload = json.loads(out_json.read_text())
    words: list[dict] = []
    for seg in payload.get("segments", []):
        for w in seg.get("words", []):
            words.append({"start": w["start"], "end": w["end"],
                          "text": w["word"],
                          "probability": w["probability"]})
    if not words:
        # word timestamps missing: fall back to whole segments,
        # unflagged (no probabilities to judge by)
        return [{"start": s["start"], "end": s["end"], "text": s["text"],
                 "flagged": []} for s in payload.get("segments", [])]
    words.sort(key=lambda w: w["start"])
    return group_words(words, flag_threshold)


def transcribe(audio: Path, work: Path, language: str | None) -> Path:
    if TRANSCRIBE_HELPER is None or not TRANSCRIBE_HELPER.exists():
        raise fail("the whisper runner failed and no fallback "
                   "transcription helper is available: set "
                   "CLIPGATE_TRANSCRIBE_HELPER to a chunked "
                   "transcribe helper (transcribe_chunks.py "
                   "interface), or fix the whisper runner setup "
                   "(see README Setup)")
    tdir = work / "transcription"
    cmd = [str(STT_PYTHON), str(TRANSCRIBE_HELPER),
           "--input", str(audio), "--model", str(WHISPER_MODEL),
           "--output-dir", str(tdir)]
    if language:
        cmd += ["--language", language]
    res = run(cmd)
    if res.returncode != 0:
        raise fail(f"transcription failed: {(res.stderr or '')[-800:]}")
    if not (tdir / "complete.json").exists():
        raise fail("transcription ended without complete.json; "
                   "treat output as partial and rerun the same command "
                   "to resume from checkpoints")
    return tdir


def load_segments(tdir: Path) -> tuple[list[dict], bool]:
    """Merge timed segments from the helper's chunk checkpoints."""
    segments: list[dict] = []
    needs_review = False
    chunks = sorted(tdir.glob("chunk-*.json"))
    last_pending: list[dict] = []
    for chunk_file in chunks:
        chunk = json.loads(chunk_file.read_text())
        segments.extend(chunk.get("segments", []))
        last_pending = chunk.get("pending_words", [])
        if chunk.get("boundary_review"):
            needs_review = True
    if last_pending:
        # group the final chunk's leftover words into segments the same
        # way the helper does: break on a >1s gap or a >30s span
        cur: dict | None = None
        for word in last_pending:
            if (cur is None or word["start"] - cur["end"] > 1
                    or word["end"] - cur["start"] > 30):
                cur = dict(word)
                segments.append(cur)
            else:
                cur["end"] = word["end"]
                cur["text"] += word["text"]
    segments.sort(key=lambda s: s["start"])
    # drop exact overlaps left by chunk stitching
    clean: list[dict] = []
    for seg in segments:
        if clean and seg["start"] < clean[-1]["end"] - 0.05 \
                and seg["text"].strip() == clean[-1]["text"].strip():
            continue
        clean.append(seg)
    complete = json.loads((tdir / "complete.json").read_text())
    if complete.get("status") == "needs_review":
        needs_review = True
    for seg in clean:
        seg.setdefault("flagged", [])
    return clean, needs_review


def transcribe_audio(audio: Path, work: Path, language: str | None,
                     prompt: str, flag_threshold: float, threads: int,
                     tag: str) -> tuple[list[dict], bool, str]:
    """Transcribe one wav. Runner first (probabilities + biasing);
    the resumable helper is the fallback. Returns
    (segments, needs_review, route_note)."""
    segs = run_whisper_runner(audio, work, language, prompt,
                              flag_threshold, threads, tag)
    if segs is not None:
        model_label = Path(WHISPER_MODEL).name or WHISPER_MODEL
        return segs, False, "whisper runner (faster-whisper, " \
            f"model {model_label}, word probabilities kept" + \
            (", context-biased" if prompt else "") + ")"
    tdir = transcribe(audio, work / f"helper-{tag}", language)
    segs, needs_review = load_segments(tdir)
    return segs, needs_review, "chunked helper (transcribe_chunks.py " \
        "interface, fallback; no word probabilities)"


def extract_audio(video: Path, work: Path) -> Path:
    audio = work / "audio.wav"
    if not audio.exists():
        res = run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                   "-i", str(video), "-vn", "-ac", "1", "-ar",
                   "16000", str(audio)])
        if res.returncode != 0:
            raise fail(f"audio extraction failed: {res.stderr[-500:]}")
    return audio


def transcribe_region(audio: Path, work: Path, start: float, end: float,
                      language: str | None, prompt: str,
                      flag_threshold: float, threads: int,
                      tag: str) -> tuple[list[dict], bool]:
    """Transcribe one time region of the full audio, times offset back.

    Returns (segments, used_runner): used_runner says whether word
    probabilities came with the segments.
    """
    region = work / f"region-{tag}.wav"
    res = run(["ffmpeg", "-hide_banner", "-loglevel", "error",
               "-ss", f"{start:.2f}", "-to", f"{end:.2f}",
               "-i", str(audio), "-ac", "1", "-ar", "16000",
               str(region)])
    if res.returncode != 0:
        return [], False
    segs, _, note = transcribe_audio(region, work / f"region-{tag}-work",
                                     language, prompt, flag_threshold,
                                     threads, tag)
    for seg in segs:
        seg["start"] += start
        seg["end"] += start
        for fl in seg.get("flagged", []):
            fl["start"] += start
    return segs, "whisper runner" in note


# ---------------------------------------------------------------- diarization

def diarization_available() -> tuple[bool, str]:
    if not DIAR_PYTHON.exists():
        return False, f"diarization interpreter not found at " \
            f"{DIAR_PYTHON} (set CLIPGATE_DIAR_PYTHON; see README Setup)"
    if not DIAR_SEG_MODEL.exists() or not DIAR_EMB_MODEL.exists():
        return False, "diarization models missing under " \
            f"{DIAR_MODEL_DIR} (see README Setup, optional models)"
    return True, ""


def diarize(audio: Path, work: Path, threshold: float) -> dict | None:
    """Run sherpa-onnx diarization; returns the turns payload or None."""
    out_json = work / "speakers.json"
    res = run([str(DIAR_PYTHON), str(DIAR_RUNNER),
               "--input", str(audio),
               "--segmentation", str(DIAR_SEG_MODEL),
               "--embedding", str(DIAR_EMB_MODEL),
               "--output", str(out_json),
               "--threshold", str(threshold)])
    if res.returncode != 0 or not out_json.exists():
        print(f"diarization failed: {(res.stderr or '')[-300:]}",
              file=sys.stderr)
        return None
    return json.loads(out_json.read_text())


def assign_speakers(segments: list[dict], turns: list[dict]) -> None:
    """Label each segment with the speaker whose turn overlaps it most.

    Display labels are 1..N in order of first appearance in the turns.
    Segments with no overlapping turn keep speaker None.
    """
    order: dict[int, int] = {}
    for t in turns:
        if t["speaker"] not in order:
            order[t["speaker"]] = len(order) + 1
    for seg in segments:
        best_label, best_ov = None, 0.0
        for t in turns:
            ov = min(seg["end"], t["end"]) - max(seg["start"], t["start"])
            if ov > best_ov:
                best_ov, best_label = ov, order[t["speaker"]]
        seg["speaker"] = best_label


# ---------------------------------------------------------------- outputs

def write_transcript(segments: list[dict], path: Path, title: str,
                     flag_threshold: float) -> None:
    lines = [f"# Transcript: {title}", ""]
    prev_speaker = None
    for seg in segments:
        text = " ".join(seg["text"].split())
        if not text:
            continue
        label = seg.get("speaker")
        if label is not None and label != prev_speaker:
            lines.append(f"— Speaker {label} —")
            prev_speaker = label
        mark = " ⚠" if seg.get("flagged") else ""
        lines.append(f"[{fmt_time(seg['start'])}] {text}{mark}")
    flagged = [(seg, fl) for seg in segments
               for fl in seg.get("flagged", [])]
    if flagged:
        lines += ["", f"## Flagged low-confidence words "
                      f"(probability < {flag_threshold:.2f}) — "
                      "verify before quoting", ""]
        for seg, fl in flagged[:100]:
            lines.append(f"- [{fmt_time(fl['start'])}] "
                         f"\"{fl['word']}\" (p={fl['probability']:.2f})")
        if len(flagged) > 100:
            lines.append(f"- … and {len(flagged) - 100} more "
                         "(see manifest.json)")
    path.write_text("\n".join(lines) + "\n")


def write_report(pkg: Path, info: dict, meta: dict, chapters: list[dict],
                 frames: list[dict], ocr: dict[str, str],
                 needs_review: bool, gaps: list[str],
                 transcript_route: str,
                 confidence: dict | None = None,
                 diar: dict | None = None,
                 frame_stats: dict | None = None,
                 checks: dict | None = None) -> None:
    title = info.get("title") or meta.get("title") or "Untitled video"
    maker = info.get("uploader") or info.get("channel") or "not stated"
    lines = [
        "# Watch Report",
        "",
        f"**What:** {title}",
        f"**Who made it:** {maker}",
        f"**Length:** {fmt_time(meta['duration'])} "
        f"({meta['duration']:.0f} seconds)",
        f"**Source:** {info.get('webpage_url', 'local file')}",
        f"**Watched with:** Video Watcher (yt-dlp + ffmpeg scene frames)",
        f"**Transcript route:** {transcript_route}",
        "",
        "## Chapter map",
        "",
    ]
    if chapters:
        for ch in chapters:
            lines.append(
                f"- [{fmt_time(float(ch.get('start_time', 0)))}] "
                f"{ch.get('title', 'untitled chapter')}")
    else:
        lines.append(
            "No chapters in the source metadata. Use the timestamped "
            "transcript blocks (a new block at least every 30 seconds and "
            "at every pause) and the frame index as the map.")
    if frame_stats:
        lines += ["", "## Frame coverage", "",
                  f"- {frame_stats['count']} frames; worst gap between "
                  f"neighbouring frames "
                  f"{frame_stats['worst_gap_seconds']}s against a "
                  f"{frame_stats['max_gap_target']}s target "
                  f"({frame_stats['gap_fills']} gap-fill frames, "
                  f"{frame_stats['scenes_detected']} scene changes "
                  "detected)."]
    if checks:
        sp = checks["specs"]
        lines += ["", "## Verified specs (measured, not claimed)", "",
                  f"- Render SHA-256: {checks['render_sha256']}",
                  f"- Video: {sp.get('video_codec')} "
                  f"{sp.get('width')}x{sp.get('height')} "
                  f"@ {sp.get('fps')} fps, pixel format "
                  f"{sp.get('pixel_format')}, colour "
                  f"{sp.get('color_space')}/{sp.get('color_transfer')}"
                  f"/{sp.get('color_primaries')} "
                  f"({sp.get('color_range')})",
                  f"- Audio: {sp.get('audio_codec') or 'no audio track'}",
                  f"- Faststart (moov before mdat): "
                  f"{sp.get('faststart')}"]
        lines += ["", "## Audio measurements", ""]
        am = checks["audio"]
        if am is None:
            lines.append("- No audio track — loudness checks not "
                         "applicable.")
        elif am.get("all_silence"):
            lines.append("- Audio track present but measures as "
                         "silence (integrated loudness −inf LUFS); "
                         f"silence spans total "
                         f"{am['silence_seconds']}s.")
        else:
            ok = audio_spec_ok(am)
            lines.append(
                f"- Integrated loudness {am['integrated_lufs']} LUFS "
                f"(spec {LUFS_TARGET} ±{LUFS_TOL}); true peak "
                f"{am['true_peak_dbfs']} dBFS (spec ≤ {PEAK_CEILING}); "
                f"spec verdict: {'PASS' if ok else 'FAIL'}. Silence: "
                f"{am['silence_seconds']}s across "
                f"{len(am['silence_spans'])} span(s).")
        mo = checks["motion"]
        lines += ["", "## Motion evidence (measured frame difference)",
                  "",
                  f"- Frame-difference table (supporting evidence "
                  f"only — the centre/corner discriminator is not "
                  f"verdict-grade; it has certified push-ins as "
                  f"locomotion): mean frame difference "
                  f"{mo['mean_ydif']}."]
        for iv in mo["intervals"]:
            lines.append(f"- [{fmt_time(iv['from'])}–"
                         f"{fmt_time(iv['to'])}] {iv['class']} "
                         f"(frame diff {iv['mean_ydif']}, centre "
                         f"{iv['center_ydif']}, corner "
                         f"{iv.get('corner_ydif', 0)})")
        for ab in mo["abrupt_changes"]:
            lines.append(f"- Abrupt change at {fmt_time(ab['t'])} "
                         f"(frame diff {ab['ydif']}) — check for "
                         "pops, cuts or objects appearing/vanishing.")
        gm = checks.get("motion_global")
        if gm:
            lines += ["",
                      f"- Global-motion check (verdict source): "
                      f"subject motion "
                      f"{'EVIDENCED' if gm['subject_motion'] else 'not evidenced'}"
                      f" — residual outlier share "
                      f"{gm['out_share_med']} (locomotion at "
                      f">={GLOBAL_OUT_SHARE_MIN}), residual p90 "
                      f"{gm['resid_p90_med']}px (locomotion at "
                      f">={GLOBAL_RESID_P90_MIN}px), {gm['pairs']} "
                      "frame pairs, after fitting the camera "
                      "transform per pair. A camera move over stills "
                      "is explained by the transform; locomotion is "
                      "the motion it cannot explain."]
        ig = checks["integrity"]
        lines += ["", "## Stream integrity", "",
                  f"- Full decode errors: "
                  f"{ig.get('decode_error_count', 0)}"
                  + (f" (first: {ig['decode_errors'][0]})"
                     if ig.get("decode_errors") else ""),
                  f"- Frozen spans (>0.5s identical frames): "
                  f"{len(ig['freeze_spans'])}"
                  + "".join(f" [{fmt_time(s['start'])}–"
                            f"{fmt_time(s['end'])}]"
                            for s in ig["freeze_spans"][:6]),
                  f"- Loop seam (first vs final frame difference): "
                  f"{ig.get('seam_diff')} "
                  f"(seamless at ≤{SEAM_PASS})"]
        if checks.get("logo"):
            lg = checks["logo"]
            lines += ["", "## Logo authentication", "",
                      f"- Reference template match on the end-card "
                      f"window (best frame {lg.get('frame', 'n/a')}): "
                      f"score {lg['score']} "
                      f"({'PASS' if lg['pass'] else 'FAIL'} at "
                      f"{LOGO_PASS}). This compares pixels against "
                      "the reference file; it does not grade prose "
                      "descriptions of a logo."]
        if checks.get("requirements"):
            lines += ["", "## Requirements check", "",
                      f"Findings are tied to render SHA-256 "
                      f"{checks['render_sha256']}.", ""]
            for r in checks["requirements"]:
                lines.append(f"- **{r['status']}** — "
                             f"\"{r['requirement']}\" — "
                             f"{r['evidence']}")
        if checks.get("delta"):
            d = checks["delta"]
            lines += ["", "## Delta grade (vs previous version)", "",
                      f"- Previous: {d['previous']} "
                      f"(SHA-256 {d['previous_sha256'][:16]}…, "
                      f"{d['previous_duration']:.1f}s; this render "
                      f"differs in duration by {d['duration_delta']:+.2f}s)",
                      "", "### Ordered fixes", ""]
            for fx in d["fixes"]:
                lines.append(f"- **{fx['verdict']}** — \"{fx['fix']}\""
                             f" — {fx['evidence']}")
            lines += ["", "### Regressions", ""]
            if d["regressions"]:
                for rg in d["regressions"]:
                    lines.append(f"- REGRESSED — {rg}")
            else:
                lines.append("- None measured: everything that was "
                             "right in the previous version still "
                             "measures right.")
            moved = [c for c in d["change_intervals"] if c["changed"]]
            lines += ["", "### Where the pixels changed", "",
                      "- " + (", ".join(
                          f"{c['from']:.0f}–{c['to']:.0f}s"
                          for c in moved) if moved else
                          "no interval changed materially")]
    if diar:
        lines += ["", "## Speakers", "",
                  f"- Diarization: {diar['method']}. "
                  f"{diar['speakers']} speaker(s) across "
                  f"{len(diar['turns'])} turns. Speaker changes are "
                  "marked in transcript.md; turns are in "
                  "speakers.json. Labels are machine-assigned and "
                  "can split one voice or merge two similar ones."]
    if confidence is not None:
        lines += ["", "## Transcript confidence", ""]
        if confidence.get("total_words"):
            lines.append(
                f"- {confidence['flagged_count']} of "
                f"{confidence['total_words']} words fell below the "
                f"p<{confidence['threshold']:.2f} flag threshold and "
                "are listed at the end of transcript.md. A flag means "
                "the recogniser was unsure, not that the word is "
                "wrong; an unflagged word is not guaranteed right.")
        else:
            lines.append(
                "- Word probabilities are not available on this "
                "transcript route, so no low-confidence flags were "
                "produced.")
    lines += ["", "## Main claims (in the maker's own framing)", "",
              "<!-- WATCHING AGENT: fill this in from transcript.md. "
              "One line per claim, each ending with its timestamp, "
              "e.g. (04:18). Quote the maker's framing, do not "
              "editorialise. -->", "",
              "## On screen but not said in the audio", "",
              "<!-- WATCHING AGENT: read the frames in frames/ (index in "
              "frames/index.md) and list text, charts, slides or visuals "
              "the audio never mentions, each with its timestamp. -->"]
    if ocr:
        lines += ["", "### OCR text found in frames (machine read, "
                  "may contain errors)", ""]
        for fr in frames:
            if fr["file"] in ocr:
                lines.append(f"- [{fr['stamp']}] {fr['file']}: "
                             f"{ocr[fr['file']][:300]}")
    lines += ["", "## What could not be captured", ""]
    if gaps:
        for gap in gaps:
            lines.append(f"- {gap}")
    else:
        lines.append("- Nothing known. See the watching agent notes.")
    if needs_review:
        lines.append("- Transcript has disputed chunk boundaries "
                     "(helper marked needs_review); passages near chunk "
                     "joins may differ from the audio and are flagged "
                     "in the transcription checkpoints.")
    lines += ["", "## Files in this package", "",
              "- transcript.md: full timestamped transcript",
              "- frames/: key frames; frames/index.md maps time to file",
              "- speakers.json: diarization turns (when diarization ran)",
              "- manifest.json: probe data and provenance", ""]
    (pkg / "watch-report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(prog="watch.py",
                                 description="Watch one video, agent-style.")
    ap.add_argument("source", help="video URL or local file path")
    ap.add_argument("--slug", help="package name (default: derived)")
    ap.add_argument("--language", default=None,
                    help="language code, e.g. en (default: auto-detect)")
    ap.add_argument("--frame-every", type=int, default=120,
                    help="seconds between periodic frames (default 120)")
    ap.add_argument("--scene-threshold", type=float, default=0.35,
                    help="ffmpeg scene sensitivity 0-1 (default 0.35)")
    ap.add_argument("--max-frames", type=int, default=80)
    ap.add_argument("--max-frame-gap", type=int, default=40,
                    help="guaranteed maximum seconds between frames "
                         "(default 40)")
    ap.add_argument("--flag-threshold", type=float, default=0.5,
                    help="word probability below which a word is "
                         "flagged low-confidence (default 0.5)")
    ap.add_argument("--whisper-threads", type=int, default=4)
    ap.add_argument("--no-diarize", action="store_true",
                    help="skip speaker diarization")
    ap.add_argument("--diarize-threshold", type=float, default=0.7,
                    help="speaker clustering threshold; higher merges "
                         "more voices (default 0.7)")
    ap.add_argument("--requirements", default=None,
                    help="file of quoted requirements, one per line; "
                         "machine-checkable ones (logo, loudness, "
                         "motion, loop) are graded against measured "
                         "evidence (proof pass fix 5)")
    ap.add_argument("--reference", action="append", default=[],
                    help="reference asset for requirement checks "
                         "(e.g. the official logo master); repeatable")
    ap.add_argument("--delta", default=None,
                    help="previous version of this render: grade "
                         "this one against it (cross-version delta "
                         "grade; pair with --fix-list)")
    ap.add_argument("--fix-list", default=None,
                    help="file listing the fixes ordered after the "
                         "previous version's pass, one per line; "
                         "each is graded LANDED / HELD / NOT LANDED / "
                         "REGRESSED in the delta grade")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise fail(f"{tool} not found on PATH; install ffmpeg "
                       "first (see README Setup)")

    if args.source.startswith(("http://", "https://")):
        tail = re.findall(r"[A-Za-z0-9_-]{6,}", args.source.rstrip("/"))
        provisional = slugify(tail[-1] if tail else "video")
    else:
        provisional = slugify(Path(args.source).stem)
    slug = args.slug or provisional
    pkg = OUTPUT_DIR / slug
    work = pkg / "work"
    work.mkdir(parents=True, exist_ok=True)

    gaps: list[str] = []
    video, info = acquire(args.source, work)
    meta_probe = probe(video)
    duration = float(meta_probe["format"].get("duration", 0))
    if duration <= 0:
        raise fail("probe reported no duration; cannot watch this file")
    title = info.get("title") or Path(video).stem
    chapters = info.get("chapters") or []
    prompt, context_terms = build_context_prompt(info)
    # Stream probe first (proof pass fix 1): a render with no audio
    # stream is a normal case (silent-by-design reels), not a crash.
    # The old flow ran ffmpeg -vn unconditionally and hard-failed the
    # whole watch on 4 of the 6 proof renders.
    has_audio = bool(streams_of(meta_probe, "audio"))
    if not has_audio:
        gaps.append("No audio track in this render: transcript, "
                    "loudness and diarization checks are not "
                    "applicable. Frames, motion, integrity and spec "
                    "measurements ran in full.")

    # Transcript. The source's own captions first when it carries them
    # AND they cover the video (Battery fix 4): accepted whole only at
    # >=95% tail coverage with an early start; at partial coverage the
    # uncovered head/tail is transcribed from audio and merged in, so
    # no speech is silently dropped; below 40% span the captions are
    # not worth merging and the audio route takes the whole video.
    segments: list[dict] = []
    needs_review = False
    transcript_route = ""
    have_probs = False
    audio: Path | None = None
    if args.source.startswith(("http://", "https://")):
        vtt, kind = fetch_captions(args.source, info, work / "source")
        if vtt is not None:
            cap_segments = vtt_segments(vtt)
            if cap_segments:
                cap_first = cap_segments[0]["start"]
                cap_last = cap_segments[-1]["end"]
                full_cover = cap_last >= 0.95 * duration and \
                    cap_first <= max(5.0, 0.02 * duration)
                mergeable = (cap_last - cap_first) >= 0.4 * duration
                if full_cover:
                    segments = cap_segments
                    transcript_route = (f"source captions ({kind}), "
                                        f"pulled by yt-dlp from "
                                        f"{vtt.name}; coverage "
                                        f"{cap_first:.0f}-{cap_last:.0f}s "
                                        f"of {duration:.0f}s")
                elif mergeable and has_audio:
                    audio = extract_audio(video, work)
                    merged = list(cap_segments)
                    regions = []
                    if cap_first > 5:
                        regions.append((0.0, cap_first, "head"))
                    if duration - cap_last > 2:
                        regions.append((cap_last, duration, "tail"))
                    filled = []
                    for a, b, tag in regions:
                        part, used_runner = transcribe_region(
                            audio, work, a, b, args.language, prompt,
                            args.flag_threshold, args.whisper_threads,
                            tag)
                        have_probs = have_probs or used_runner
                        kept_part = [
                            s for s in part
                            if not (cap_first - 1 <=
                                    (s["start"] + s["end"]) / 2
                                    <= cap_last + 1)]
                        merged.extend(kept_part)
                        if kept_part:
                            filled.append(tag)
                    merged.sort(key=lambda s: s["start"])
                    segments = merged
                    transcript_route = (
                        f"source captions ({kind}) covering "
                        f"{cap_first:.0f}-{cap_last:.0f}s of "
                        f"{duration:.0f}s, with the uncovered "
                        f"{' and '.join(filled) or 'regions'} "
                        "transcribed from audio and merged "
                        "(coverage rule: captions alone are accepted "
                        "only at >=95%)")
                    if len(filled) < len(regions):
                        gaps.append(
                            "Part of the caption-uncovered audio could "
                            "not be transcribed; that stretch is "
                            "missing from the transcript.")
                else:
                    gaps.append(
                        "Source captions existed but covered too "
                        "little of the video to merge; fell back to "
                        "local transcription.")
    if not segments and has_audio:
        audio = extract_audio(video, work)
        segments, needs_review, route_note = transcribe_audio(
            audio, work, args.language, prompt, args.flag_threshold,
            args.whisper_threads, "full")
        have_probs = "whisper runner" in route_note
        transcript_route = f"local transcription ({route_note})"
    if not segments and not has_audio:
        transcript_route = "no audio track — nothing to transcribe"
    if not segments and has_audio:
        gaps.append("Transcription produced no segments; the audio may "
                    "be silent, music-only, or in an unsupported language.")
    for seg in segments:
        seg.setdefault("flagged", [])
        seg.setdefault("speaker", None)

    # Diarization: runs on the audio whenever the stack is present,
    # whatever route produced the transcript.
    diar: dict | None = None
    if not args.no_diarize and segments:
        ok, why = diarization_available()
        if ok:
            if audio is None:
                audio = extract_audio(video, work)
            diar = diarize(audio, work, args.diarize_threshold)
            if diar:
                (pkg / "speakers.json").write_text(
                    json.dumps(diar, indent=1))
                assign_speakers(segments, diar["turns"])
            else:
                gaps.append("Speaker diarization ran but failed; "
                            "the transcript is unattributed.")
        else:
            gaps.append(f"Speaker diarization unavailable: {why}. "
                        "The transcript is unattributed.")

    total_words = 0
    flagged_count = 0
    for seg in segments:
        total_words += len(seg["text"].split())
        flagged_count += len(seg.get("flagged", []))
    # The confidence section only quotes a denominator when the
    # segments actually carry word probabilities (runner route);
    # caption and helper segments have none, which the report
    # states plainly instead of implying a clean bill.
    confidence = {"threshold": args.flag_threshold,
                  "flagged_count": flagged_count,
                  "total_words": total_words if have_probs else 0}
    write_transcript(segments, pkg / "transcript.md", title,
                     args.flag_threshold)

    frames, frame_stats = extract_frames(
        video, pkg / "frames", duration, chapters, args.frame_every,
        args.scene_threshold, args.max_frames, work,
        max_gap=args.max_frame_gap)
    if not frames:
        gaps.append("No frames could be extracted.")
    if frame_stats["worst_gap_seconds"] and \
            frame_stats["worst_gap_seconds"] > 1.5 * args.max_frame_gap:
        gaps.append(
            f"Frame coverage: worst gap "
            f"{frame_stats['worst_gap_seconds']}s exceeds the "
            f"{args.max_frame_gap}s target (frame cap or extraction "
            "failures); see the frame index.")
    ocr = ocr_frames(frames, pkg / "frames")
    if not ocr:
        gaps.append("OCR unavailable on this box (tesseract not "
                    "installed); on-screen text must be read from the "
                    "frame images directly.")
    label_transitions(frames, pkg / "frames")

    # Measured verification blocks (proof pass fixes 2, 4, 5, 6, 7):
    # loudness, motion, stream integrity, verified specs, logo
    # authentication — numbers in the package, not adjectives.
    render_sha = sha256_file(video)
    specs = verified_specs(meta_probe, video)
    audio_meas = measure_audio(video, duration) if has_audio else None
    full_series = signalstats_series(video, duration)
    center_series = signalstats_series(video, duration, crop="center")
    corner_series = signalstats_series(video, duration, crop="corner")
    motion = summarise_motion(full_series, center_series,
                              [fr["time"] for fr in frames], duration,
                              corner=corner_series)
    motion_global = measure_motion_global(video, work)
    integrity = probe_integrity(video, work, duration)
    references = [Path(r).expanduser() for r in args.reference]
    logo = None
    if references and frames:
        # The end card occupies the final seconds; the literal last
        # frame may already be faded to black (T4: card at 15.2s
        # scores 0.95, the 17.15s final frame scores 0.0). Grade the
        # best-scoring frame in the end-card window.
        window = [fr for fr in frames
                  if fr["time"] >= duration - 3.5] or frames[-1:]
        for fr in window:
            cand = logo_match(pkg / fr["file"], references[0])
            cand["frame"] = fr["file"]
            if logo is None or cand["score"] > logo["score"]:
                logo = cand
    checks: dict = {"render_sha256": render_sha, "specs": specs,
                    "audio": audio_meas, "motion": motion,
                    "motion_global": motion_global,
                    "integrity": integrity, "logo": logo,
                    "requirements": None, "delta": None}
    if args.requirements:
        req_lines = Path(args.requirements).expanduser() \
            .read_text().splitlines()
        checks["requirements"] = check_requirements(
            req_lines, {"logo": logo, "audio_meas": audio_meas,
                        "motion": motion, "motion_global": motion_global,
                        "integrity": integrity})
        (pkg / "requirements.json").write_text(json.dumps(
            {"render_sha256": render_sha,
             "results": checks["requirements"]}, indent=2))
    if args.delta:
        prev_work = work / "delta-prev"
        prev_work.mkdir(parents=True, exist_ok=True)
        fix_lines = Path(args.fix_list).expanduser() \
            .read_text().splitlines() if args.fix_list else []
        new_block = {"duration": duration, "audio_meas": audio_meas,
                     "motion": motion, "motion_global": motion_global,
                     "integrity": integrity, "specs": specs}
        checks["delta"] = delta_grade(
            video, meta_probe, new_block, logo,
            Path(args.delta).expanduser(), prev_work, fix_lines,
            references[0] if references else None)
        (pkg / "delta-grade.json").write_text(
            json.dumps(checks["delta"], indent=2))

    idx = ["# Frame index", ""]
    for fr in frames:
        note = " [transitional frame — mid-fade/crossfade; do not " \
               "grade as content]" if fr.get("transition") else ""
        idx.append(f"- [{fr['stamp']}] {fr['file']} ({fr['reason']})"
                   f"{note}")
    (pkg / "frames" / "index.md").write_text("\n".join(idx) + "\n")

    manifest = {
        "source": args.source,
        "title": title,
        "maker": info.get("uploader") or info.get("channel"),
        "duration_seconds": duration,
        "chapters": chapters,
        "frames": frames,
        "frame_stats": frame_stats,
        "segments": len(segments),
        "transcript_route": transcript_route,
        "context_terms": context_terms,
        "low_confidence": {
            "threshold": args.flag_threshold,
            "flagged_count": flagged_count,
            "total_words": total_words,
            "words": [{"word": fl["word"],
                       "probability": fl["probability"],
                       "start": fl["start"]}
                      for seg in segments
                      for fl in seg.get("flagged", [])][:200],
        },
        "diarization": ({"method": diar["method"],
                         "speakers": diar["speakers"],
                         "turns": len(diar["turns"])} if diar else None),
        "needs_review": needs_review,
        "probe_format": meta_probe["format"],
        "render_sha256": render_sha,
        "has_audio": has_audio,
        "verified_specs": specs,
        "audio_measurements": audio_meas,
        "motion": motion,
        "motion_global": motion_global,
        "integrity": integrity,
        "logo_match": logo,
        "requirements": checks["requirements"],
        "delta": checks["delta"],
    }
    (pkg / "manifest.json").write_text(json.dumps(manifest, indent=2))

    write_report(pkg, info, {"duration": duration, "title": title},
                 chapters, frames, ocr, needs_review, gaps,
                 transcript_route, confidence=confidence, diar=diar,
                 frame_stats=frame_stats, checks=checks)
    print(f"\nWatch package ready: {pkg}")
    print(f"  transcript.md  ({len(segments)} timed segments, "
          f"{flagged_count} flagged words)")
    print(f"  frames/        ({len(frames)} frames, worst gap "
          f"{frame_stats['worst_gap_seconds']}s, see frames/index.md)")
    if diar:
        print(f"  speakers.json  ({diar['speakers']} speakers, "
              f"{len(diar['turns'])} turns)")
    print("  watch-report.md (complete the two marked sections)")


if __name__ == "__main__":
    main()
