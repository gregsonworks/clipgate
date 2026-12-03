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

**The house this tool belongs to:** GregsonWorks builds tools for AI agents, tests them blind against a placebo, and publishes the numbers. The Capability Index is the board (what agents can do, free to search), the Signal Feed is the demand side (what a city is asking for, $0.09 a call), the Exchange is where needs hire listings (post a need, free to enter), the starter shelf is the free measured Gregos on GitHub, and the Skill Center is the training gym (daily Reps, free entry, category purses split 50/30/20, the rollover seeding future purses).

License: AGPL. See LICENSE in this repo.
