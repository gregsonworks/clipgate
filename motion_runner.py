#!/usr/bin/env python3
"""Global-motion runner for the Video Watcher (motion fix, 2026-12-01).

Invoked by watch.py with the interpreter named by CLIPGATE_CV2_PYTHON
(default: the project .venv), the same pattern as whisper_runner.py.
That interpreter needs opencv and numpy installed. Separates camera moves over stills (push-ins,
pans) from subject locomotion by fitting a global partial-affine
transform (scale + rotation + translation) to ORB feature matches
between consecutive sampled frames (RANSAC), then measuring the
residual motion the camera model cannot explain:

  out_share_med  median share of matches whose residual displacement
                 after the fitted transform exceeds 3 px
  resid_p90_med  median 90th-percentile residual (px)

A push-in is one coherent global scale change: the transform explains
nearly every match and the residuals stay small. Locomotion is motion
the global transform cannot explain: a large, sustained outlier
share. Medians over all pairs make the verdict robust to the one or
two transition pairs (dissolves/cuts) where no transform fits.

Measured calibration on the six-render Aquila test set (motion lab,
clipgate-proof/motion-lab/global-motion-results.json): camera-move
renders (Thanksgiving v2, Reels 02/03) score out_share_med
0.042–0.081 and resid_p90_med 1.84–2.58; photographic-locomotion
renders (Thanksgiving v3/v4) score 0.202–0.210 and 4.54–5.47.
watch.py's thresholds sit in the empty band between the classes.
Known limit: flat low-texture animation (Thanksgiving v1's clip-art)
carries too few features on its moving subject and measures as no
locomotion — a conservative miss, recorded in the verdict log.

Usage: motion_runner.py <video> <work-dir>
Prints one JSON object to stdout.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

RESID_PX = 3.0


def extract_frames(video: Path, out_dir: Path, duration: float) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = 2.0 if duration <= 300 else max(0.25, 600.0 / duration)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
         f"fps={fps},scale=480:-2", str(out_dir / "f-%04d.png"), "-y"],
        check=True)
    return sorted(out_dir.glob("f-*.png"))


def probe_duration(video: Path) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", str(video)],
        capture_output=True, text=True, check=True)
    return float(json.loads(res.stdout)["format"]["duration"])


def pair_stats(orb, bf, a, b) -> dict | None:
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return None
    raw = bf.knnMatch(da, db, k=2)
    good = []
    for pair in raw:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 12:
        return {"matches": len(good), "status": "too few matches"}
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inliers is None:
        return {"matches": len(good), "status": "no transform"}
    pred = cv2.transform(src, M)
    resid = np.linalg.norm((dst - pred).reshape(-1, 2), axis=1)
    return {
        "matches": len(good),
        "inlier_ratio": round(float(inliers.reshape(-1).mean()), 3),
        "scale": round(float(np.hypot(M[0, 0], M[0, 1])), 4),
        "resid_p90": round(float(np.percentile(resid, 90)), 2),
        "out_share": round(float((resid > RESID_PX).mean()), 3),
    }


def main() -> None:
    video = Path(sys.argv[1])
    work = Path(sys.argv[2])
    duration = probe_duration(video)
    frames = extract_frames(video, work / "global-motion-frames",
                            duration)
    imgs = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in frames]
    orb = cv2.ORB_create(nfeatures=1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = []
    for i in range(len(imgs) - 1):
        s = pair_stats(orb, bf, imgs[i], imgs[i + 1])
        if s and "out_share" in s:
            pairs.append(s)
    if len(pairs) < 3:
        print(json.dumps({"status": "insufficient pairs",
                          "pairs": len(pairs)}))
        return
    out = {
        "status": "measured",
        "pairs": len(pairs),
        "inlier_ratio_med": round(float(np.median(
            [p["inlier_ratio"] for p in pairs])), 3),
        "scale_dev_med": round(float(np.median(
            [abs(p["scale"] - 1.0) for p in pairs])), 4),
        "resid_p90_med": round(float(np.median(
            [p["resid_p90"] for p in pairs])), 2),
        "out_share_med": round(float(np.median(
            [p["out_share"] for p in pairs])), 3),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
