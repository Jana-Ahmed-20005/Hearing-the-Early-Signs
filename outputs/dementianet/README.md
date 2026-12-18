# DementiaNet

Second corpus, to test whether the PROCESS-2 findings carry to another
English dementia dataset. Built with the same code: `src/data/corpus.py`
defines a recording, `transcript_features.py` counts the text, and
`src/model/train.py` scores it.

## What it is

```
293 recordings in the source package
283 used            10 dropped: confirmed non-English, all NoDementia,
                    so keeping them would let a model separate the groups
                    by language
178 participants    94 NoDementia, 84 Dementia
TEST                12 NoDementia, 13 Dementia
```

Better balanced than PROCESS-2, whose TEST set holds only 10 Dementia
participants.

## Results, HC vs impaired

| branch | features | CV on TRAIN | TEST macro F1 | AUC |
|---|---|---|---|---|
| acoustic | 160 | 0.554 ± 0.068 | 0.519 | 0.660 |
| transcript | 36 | 0.678 ± 0.075 | 0.560 | 0.654 |
| ctc | 22 | 0.618 ± 0.056 | 0.519 | 0.583 |
| wavlm | 1536 | 0.633 ± 0.039 | 0.599 | 0.660 |
| **fusion** | 1754 | **0.692 ± 0.060** | 0.477 | 0.558 |

**Fusion leads on cross-validation and loses on TEST.** TEST is 25 people.
A single participant moves macro F1 by about four points there, so the TEST
column cannot separate these branches and should not be read as a ranking.
The CV column, over 125 training participants, is the one to quote.

The ordering it gives is worth stating: **the transcript branch beats the
acoustic branch here**, which is the reverse of PROCESS-2. That is what the
confound explains — PROCESS-2's transcript features had to be cut back
because they tracked the transcriber, and DementiaNet's do not.

## The two branches not built

`asr_timing`, `asr_ling` and `text` need notebooks 2 and 3 run with
`CORPUS = "dementianet"`. They are the branches that come from ASR output
rather than from a human transcript, and on PROCESS-2 they were the ones the
whole argument rests on. Running them here is the obvious next step.

## What was checked before any feature was trusted

**Transcript availability against diagnosis** — the thing that went wrong in
PROCESS-2, in a different form:

```
Dementia    100.0% have a transcript
NoDementia   98.8%
chi-square   p = 0.57
```

No confound, so the transcript branch was built. The earlier
`DementiaNet_transcripts_completed.xlsx` covers only 158 of 293 and IS
confounded (p = 3e-45); `Merged_transcripts.xlsx` is the one to use.

**Recording conditions against diagnosis** — the expected risk in a corpus
assembled from public video:

```
duration_sec    rank-biserial +0.029
rms_energy             +0.057
silence_ratio          -0.091
clipping_ratio         +0.069
```

Largest effect 0.09, against 0.50–1.00 for the features PROCESS-2 had to
drop. Recording condition does not track diagnosis here.

## Three differences from PROCESS-2 that change what the data supports

1. **No task structure.** PROCESS-2 gives everyone the same three tasks, so
   its features are task-prefixed and comparable person to person. Here a
   participant has one to three recordings of whatever they were recorded
   doing, so features are averaged over them, with the spread kept where
   there is more than one and NaN where there is one. `n_recordings` is
   carried so a one-recording mean is not read as a three-recording one.

2. **The audio was 44.1 kHz stereo** in 292 of 293 files. Converted once to
   16 kHz mono, into a cache beside these outputs, never over the originals,
   and recorded in `validation_checks.csv`. This is the only place in the
   project where audio is modified.

3. **Different markup.** `[PAUSE 1.2s]` and `[LAUGHTER]` where PROCESS-2
   writes `(3 seconds)` and `(laughs)`. `dementianet_markup.translate()`
   converts the first into the second so one extractor counts both. Pause
   durations keep their tenths: 74 of the 644 written pauses would cross the
   one-second threshold if they were rounded.

## Rebuilding

```bash
python src/data/build_dementianet.py \
    --audio-root  datasets/DementiaNet \
    --manifest    <the package's master_manifest.csv> \
    --transcripts datasets/DementiaNet/Merged_transcripts.xlsx
python src/model/train.py dementianet
```

`audio_16k/` is gitignored: half a gigabyte, rebuilt by the first command,
and covered by the corpus licence.
