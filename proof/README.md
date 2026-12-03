# ClipGate proof package

The measured clearing run behind every number in this repo's README. Run on Dec 1, 2026, under one final build: watch.py, sha256 37bcf0a98b15dfef9401a323c9ceef321bb5a27d3a38d6049c01cc437a5b2be3.

Eight runs, each in its own folder with the same two files:

- manifest.json: what was measured, the inputs, and their hashes.
- watch-report.md: the verdicts ClipGate returned for that run.

The runs:

- final-tg-v1, final-tg-v2, final-tg-v3, final-tg-v4: four versions of one render, each watched end to end.
- final-reel02, final-reel03: two further renders, watched end to end.
- final-delta-v3v4, final-delta-v1v4: delta grades. Given the earlier render and the list of fixes that were ordered, ClipGate returns a per-fix verdict (landed / held / not measured / agent judgement) with the measurements behind each, plus a regression scan. These two folders add delta-grade.json, the per-fix verdict record.

Headline results, as stated in the README:

- Planted defects caught: 6 of 6 machine-checkable defects.
- Blind re-grade: two independent graders caught 9 of 10 defects across the full inventory and returned identical verdicts on all six renders. The one miss both graders shared: a table carried over from the previous version of the known good render, a real violation of our register that the owner had accepted when he approved that render. No blind grader can see an acceptance.
- False alarms on good renders: 0 measured.
- Delta, version 3 to version 4: the logo fix landed (match 0.492 to 0.95), audio held at exact ground truth, motion held, no regressions.
- Delta, version 1 to version 4: logo landed, motion landed, audio recorded as not measured (version 1 has no audio track) instead of being graded.

What this package does not contain, stated plainly: a head to head against Clipy or VibeVideoAgent. That comparison was attempted twice and stopped both times before either competitor tool executed, because running the vendored competitor code needs an explicit go-ahead that has not been given. No comparison is claimed anywhere in this repo.
