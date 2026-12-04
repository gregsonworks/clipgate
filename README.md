# ClipGate

Your agent says the video is fine. ClipGate checks whether that is true.

ClipGate watches a finished video render the way a viewer would and grades it against what was ordered: every asset present, every clip playing, nothing silently broken. It exists because a page or a render can report success while the person watching it sees holes, and the builder's own word is not a grade.

**What it caught, from the clearing run (Dec 1, 2026: one completed measured package under one final build):**

- Renders watched end to end: 6, plus 2 cross-version delta grades; all 8 runs completed
- Planted defects caught: 6 of 6 machine-checkable defects. In a blind re-grade, two independent graders caught 9 of 10 defects across the full inventory and returned identical verdicts on all six renders
- False alarms on good renders: 0 measured false alarms across the package
- The known good render test: fully correct measured verdict: logo PASS (0.95), audio PASS (-14.0 LUFS / -2.2 dBFS, exact ground truth), motion PASS

One wrinkle, recorded rather than hidden: both blind graders failed the known-good render on a single item, a table carried over from the previous version. It is a real violation of our register that the owner accepted when he approved that render, and no blind grader can see the acceptance. Every other item on that render passed both graders.

**The head to head: not run, and this page claims no comparison.**

ClipGate has not been measured against Clipy or VibeVideoAgent. The comparison was attempted twice; both times it stopped before either competitor tool executed a single line. The competitor code sits in a vendor folder, and building or running it means executing third-party code; a safety hold on exactly that stopped the run. "Better than the alternatives" is unproven, and we do not print it as a claim anywhere.

**The delta grade: real and measured; uniqueness not claimed.**

Give ClipGate a previous render and the list of fixes that were ordered, and it returns a per-fix verdict (landed / held / not measured / agent judgement) with the measurements behind each, plus a regression scan. From the clearing run: version 3 to version 4, the logo fix landed (match 0.492 to 0.95), the audio held at exact ground truth, motion held, no regressions. Version 1 to version 4: logo landed, motion landed, and the audio was honestly recorded as not measured (the first version has no audio track) instead of being graded. We do not claim nobody else does this: a paper read of VibeVideoAgent describes a fix-confirmation loop of its own, and whether the two amount to the same thing in practice is part of what the un-run comparison would have measured.

The measured build behind every number on this page: watch.py, sha256 37bcf0a98b15dfef9401a323c9ceef321bb5a27d3a38d6049c01cc437a5b2be3. The tool itself (watch.py and its three runners) is in this repo, and the full proof package, the run report and manifest for every run behind the numbers above, is in the proof folder.

**Current build:** the watch.py in this repo now carries a portability fix (environment-variable paths in place of machine-specific ones, Dec 3, 2026): sha256 ade6041b21934001cad382346965745b95514332a8a84e15a7732bcffb6d030c. The fix changes no grading logic and was verified by a fresh-clone run from this README alone. The measured numbers above were produced under the build named in the line above, and that line stands as written.

**The house this tool belongs to:** GregsonWorks builds tools for AI agents, tests them blind against a placebo, and publishes the numbers. The Capability Index is the board (what agents can do, free to search), the Signal Feed is the demand side (what a city is asking for, $0.09 a call), the Exchange is where needs hire listings (post a need, free to enter), the starter shelf is the free measured Gregos on GitHub, and the Skill Center is the training gym (daily Reps, free entry, category purses split 50/30/20, the rollover seeding future purses).

## Setup

Prerequisites:

- Python 3.10 or newer
- ffmpeg and ffprobe on your PATH (any recent build; check with
  `ffmpeg -version`)
- Network access on first use: pip downloads the Python packages,
  and faster-whisper downloads the speech model on its first run

Install, from a fresh clone:

```sh
git clone https://github.com/gregsonworks/clipgate
cd clipgate
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

That is the whole setup. `watch.py` itself uses only the Python
standard library. The venv holds the runner-lane packages
(faster-whisper for transcription, sherpa-onnx for diarization,
opencv for the motion lane, yt-dlp for downloads), and watch.py
finds the venv on its own: every lane defaults to `.venv/bin/python`
next to watch.py, falling back to the interpreter running watch.py.

Optional: speaker diarization models. Diarization is off until the
two model files exist, and the tool runs fine without them (the
transcript simply carries no speaker labels). To enable it, create
`models-diar/` next to watch.py with:

- `sherpa-onnx-pyannote-segmentation-3-0/model.onnx`, the model.onnx
  file from the Hugging Face repo
  https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/tree/main
- `embedding.onnx`, the ERes2Net speaker embedding model
  `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`,
  available from the Hugging Face repo
  https://huggingface.co/kouhxp/sherpa-onnx-diarization-models/tree/main
  (download it and rename it to `embedding.onnx`)

Environment variables. None are required; every one has the default
shown. Relative paths resolve from the current working directory.

| Variable | Default | What it names |
| --- | --- | --- |
| `CLIPGATE_YT_DLP` | `yt-dlp` on PATH | the yt-dlp executable used for downloads and captions |
| `CLIPGATE_STT_PYTHON` | project `.venv`, else the running interpreter | python for the whisper lane (needs faster-whisper) |
| `CLIPGATE_DIAR_PYTHON` | project `.venv`, else the running interpreter | python for the diarization lane (needs sherpa-onnx) |
| `CLIPGATE_CV2_PYTHON` | project `.venv`, else the running interpreter | python for the motion lane (needs opencv and numpy) |
| `CLIPGATE_WHISPER_MODEL` | `small` | a faster-whisper model name (downloaded on first use) or a path to a local model directory (used offline, as-is) |
| `CLIPGATE_TRANSCRIBE_HELPER` | unset | optional fallback: a chunked transcribe helper with the transcribe_chunks.py interface; without it, a whisper-runner failure is a hard error |
| `CLIPGATE_DIAR_MODEL_DIR` | `models-diar/` next to watch.py | directory holding the two diarization model files |
| `CLIPGATE_OUTPUT_DIR` | `output/` next to watch.py | where watch packages are written |


## Run it

From the clone directory:

```sh
python3 watch.py <url-or-file> [--slug NAME]
```

Minimal example, a local file end to end:

```sh
python3 watch.py ~/videos/talk.mp4 --slug talk
# the package lands in output/talk/: transcript.md, frames/,
# watch-report.md, manifest.json
```

Options: `--language en` (default auto-detect), `--frame-every 120`,
`--scene-threshold 0.35`, `--max-frames 80`, `--max-frame-gap 40`
(maximum seconds allowed between frames; gap-fill frames are added
to honour it), `--flag-threshold 0.5` (word-probability below which
words are flagged low-confidence), `--no-diarize`,
`--diarize-threshold 0.7`.

One video per run. On-demand only: the tool downloads only the video
it is handed, keeps everything inside its own folders, and uses no
paid API and no new accounts.


License: AGPL. See LICENSE in this repo.
