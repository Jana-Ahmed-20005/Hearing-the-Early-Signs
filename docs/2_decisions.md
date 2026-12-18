# PROCESS-2 data stage — handover to the team

**Owner:** PROCESS-2 (English, T1 classification + T3 ASR)
**Status:** data exploration, preprocessing and transcript/acoustic feature
extraction are **complete**. Embeddings (WavLM, text) are specified and
scripted but deliberately **not run** — they belong to the fusion stage and
need a GPU.

Read this first, then `1_data_standard.md`. If you own another dataset, the part
that binds you is `1_data_standard.md`; this file explains why it says what it
says.

---

## 1. What you are getting

This file records the decisions taken in the data stage and why. The map of
the repository is in the top-level `README.md`; the pieces this file is about
are:

```
docs/1_data_standard.md      the rules every dataset follows  <- binds you
docs/3_confound_report.md    the confound, measured
docs/4_annotation_types.md   every (...) form in the corpus

src/data/                    the code this file describes
src/data/run_all.py          rebuilds everything, in order

outputs/process2/            the result for PROCESS-2
  dataset_participant_level.csv   the table the models read (400 rows)
  feature_manifest.csv            which columns are usable
  quality_flags.csv               16 participants needing a caveat
  validation_checks.csv           every file-level check, PASS/FAIL
  summary.json
  evidence/                       per-recording tables and the statistics
```

Reproduce everything with one command:

```bash
python src/data/run_all.py --data-root /path/to/PROCESS-2
```

---

## 2. The one result everybody on this project needs to know

**The pause features we have been using are mostly measuring the
transcriber, not the patient.**

PROCESS-2 was transcribed under two conventions. 777 transcripts carry
`Pat:`/`Oth:` labels *and* pause durations; 423 carry neither. That looked
like a formatting detail. It is not:

| | labelled/rich | unlabelled/sparse |
|---|---|---|
| mean pauses per CTD recording | 4.46 | 0.02 |
| mean pauses per PFT recording | 9.95 | 0.06 |
| participants | 255 | 137 |

Every pause feature separates the two conventions at rank-biserial
**0.50–1.00**. At 1.00 the distributions do not overlap at all.

And the conventions are not evenly spread across diagnoses
(chi-square p = **1.8e-10**):

| diagnosis | % transcribed under the rich convention |
|---|---|
| HC | 49% |
| MCI | 83% |
| Dementia | 78% |

So the leakage test:

| what the model sees | macro-F1 |
|---|---|
| chance | 0.303 |
| **only a binary "which convention" column** | **0.399** |
| all 18 pause features | 0.446 |
| pause features, within the rich convention only | 0.373 |
| pause features, within the sparse convention only | 0.049 |

A single column carrying no speech information at all gets 0.399. The whole
pause feature set gets 0.446. Hold the convention constant and the signal
largely disappears.

**This does not mean pauses are clinically uninformative.** It means pause
features *derived from these human transcripts* cannot demonstrate that they
are. See `docs/3_confound_report.md` for the full measurement.

### And the part that fixes it

All 296 candidate predictors were tested for the same contamination:

| branch | features tested | protocol-sensitive | largest effect |
|---|---|---|---|
| transcript (timing & linguistic) | 56 | **21** (38%) | 1.00 |
| handcrafted acoustic | 240 | **3** (1%) | 0.35 |

**The acoustic branch is clean.** The three exceptions are spectral
noise-floor measures (`spec_flatness_max`, `spec_rolloff85_max`) — consistent
with the two transcription sources also being two recording setups with
slightly different background noise, which is worth a sentence in the report
but is a different order of problem.

And silence measured from the waveform answers the same question the pause
annotations claim to:

| feature set | macro-F1 | contaminated? |
|---|---|---|
| chance | 0.303 | — |
| transcript pause features | 0.446 | **yes** |
| protocol-safe transcript features | 0.408 | no |
| acoustic silence features only | 0.389 | no |
| **all protocol-safe acoustic features (237)** | **0.455** | no |

None of these are good scores. They are untuned logistic regression on 400
participants with 50 Dementia cases, and they are here to compare feature
sets on equal terms, not as results. The point is which numbers can be
**believed**.

### Why this is good news for the project

The project's thesis is that standard ASR discards disfluency information
that matters clinically, and that a disfluency-faithful pipeline recovers it.
The confound makes that argument *sharper*, not weaker:

* Human pause annotations are protocol-dependent and unusable across the
  cohort.
* Pause timings derived from ASR — forced alignment, or CTC blank runs — are
  produced by the same model for all 400 participants. No transcriber
  identity, so no confound.
* The acoustic silence diagnostics in `acoustic_features.py`
  (`timing_silence_*`) have the same property and are available **now**.

The ASR branch stops being "the thing we are testing" and becomes the only
instrument that can measure pause structure fairly. That is a result worth
putting in the report.

### What you must do on your own dataset

Run `src/data/check_transcription_confound.py` pointed at your corpus with a provenance column.
For DementiaNet the equivalent flag is **recording condition / source**
(YouTube vs clinical recordings), not transcriber. If that flag alone
predicts the label, you have the same problem and it must be reported, not
worked around.

---

## 3. Decisions taken, so nobody re-litigates them

| question | decision | why |
|---|---|---|
| float32 or PCM_16? | **PCM_16 on disk, float32 in memory.** Originals untouched. | They are not alternatives. All 1,200 WAVs are PCM_16; `soundfile.read(dtype='float32')` decodes them to float32. Re-storing 21 hours as float32 doubles the size and gains nothing. |
| the 423 unlabelled transcripts? | **Keep all 1,200.** Strip `Oth:` turns where labels exist. Ship `annotation_protocol` as provenance. | Measured, not assumed — see §4. |
| pause features? | **Excluded from the default predictor set**, kept in the table, flagged in the manifest. | §2. |
| `(buzzer sounds)`? | **Environment, not a participant vocalisation.** | It is the SFT task timer, 108 occurrences. It used to be added to `event_count`, so a participant whose task ran to the buzzer scored as more disfluent. |
| MMSE? | **Never a feature.** Not written to any output. | Recorded only for MCI and dementia participants — it leaks the label outright. |
| age / gender? | In the table, **not predictors by default**. | Age is strongly associated with the label here; a model given age scores well without listening to anything. Available as covariates. |
| row = recording or participant? | **Participant.** 400 rows. | The label belongs to a person. It also makes speaker-level split separation structural rather than remembered. |
| split? | PROCESS-2's own `Split` column, as shipped. | Do not re-draw it. |

---

## 4. The speaker-label question, answered

423 of 1,200 transcripts have no speaker labels, so we cannot *prove* from the
text that every word is the participant's. Both tempting answers are wrong:
assuming they are clean is unjustified, and dropping them removes 35% of the
corpus including **half the healthy controls**.

So instead of asking "is there contamination?", we measured **how much it
would matter if there were**. On the 777 labelled files, where ground truth
exists, every feature was computed twice: with `Oth:` turns removed (what we
do) and with them left in (the worst case for an unlabelled file).

* Other-speaker speech appears in **69 of 777** labelled files (8.9%), median
  **1 turn**.
* Across all labelled files the worst case moves lexical and disfluency
  features by a median of **0%**.
* Restricted to the 69 affected files, the median shift is **≤15%**
  (`n_words` 12%, `mattr` 1%, `repetition_rate` 15%).
* **No HC/MCI/Dementia conclusion flips** — Kruskal-Wallis gives the same
  verdict computed either way for `n_words`, `filler_rate`, `mattr`,
  `content_ratio`.
* The 423 unlabelled files contain **zero** `(Oth …)` tags, interviewer
  markers or name redactions; the labelled files do contain them.

**Policy:** keep everything, strip what we can see, ship provenance, and
re-run every headline result on the labelled subset (255 participants) as a
sensitivity check. A result that holds only on the full set is reported as
provisional.

Reproduce: `python src/data/check_speaker_labels.py --data-root ...`

Outliers are handled separately: 16 participants are listed in
`outputs/quality_flags.csv` with reasons (untranscribed Spanish,
another speaker audible, ≥5 unintelligible stretches, malformed markup, or
almost no speech transcribed).

---

## 5. The file the modelling code reads

`outputs/dataset_participant_level.csv` — **400 rows, one per participant.**

> An earlier version of this table had 1,200 rows with 66% of every row
> NaN, because each row was one *recording* while every column was prefixed
> with its task. A naive `dropna()` emptied it. That file has been removed;
> if you have a copy, delete it.

Alongside it, `outputs/feature_manifest.csv` describes every column:

| field | meaning |
|---|---|
| `family` | `lexical`, `disfluency`, `pause`, `event`, `quality`, `acoustic_*`, `provenance` |
| `branch` | `timing_linguistic`, `acoustic_handcrafted` |
| `is_predictor` | may be fed to a model at all |
| `safe_across_protocols` | survives the transcription-convention test |
| `measured_protocol_sensitive` | failed that test empirically |
| `usable_default` | **start here**: `is_predictor AND safe_across_protocols` |

```python
import pandas as pd
df  = pd.read_csv("outputs/dataset_participant_level.csv")
man = pd.read_csv("outputs/feature_manifest.csv")

X_cols = man.loc[man.usable_default, "column"]            # the safe default
y      = df["diagnosis"]
train  = df.Split == "TRAIN"
```

**Select on the manifest, never on a hard-coded column list.** When
DementiaNet emits a manifest with the same fields, the ablation code runs on
both unchanged.

---

## 6. Feature inventory

**Timing & linguistic** (`transcript_features.py`), per task × 3 tasks:

| family | features |
|---|---|
| lexical | `n_words`, `n_tokens`, `mattr`, `ttr`, `content_ratio`, `unique_words` |
| disfluency | `filler_count/rate`, `fragment_count/rate`, `repetition_count/rate`, `unintelligible` |
| pause ⚠️ | `pause_count/rate/total_s/mean_s/max_s/long_count` — **protocol-dependent** |
| event ⚠️ | `event_count` — participant vocalisations only |
| quality | `foreign_speech_count`, `uncertain_word_count`, `redaction_count`, `malformed_annotation_count`, `unknown_annotation_count` |
| provenance | `had_speaker_labels`, `other_turns`, `env_event_count`, `other_speaker_event_count`, `pause_marker_count`, `pause_seconds_are_imputed`, `annotation_protocol` |

**Handcrafted acoustic** (`acoustic_features.py`), 80 per recording:
F0 (Hz + semitones), energy/RMS dB, voice-quality proxies, spectral
centroid/bandwidth/rolloff/flatness/ZCR, MFCC 0–12 mean+std, and silence
timing. Full spec in `1_data_standard.md` §C.

Two names that must not be misreported: `voiceq_f0_ppq_proxy` and
`voiceq_amp_apq_proxy` **are not jitter and shimmer** — real ones need a
glottal-cycle-accurate tracker (Praat/parselmouth). They are frame-to-frame
relative variation and are labelled `_proxy` for that reason.

---

## 7. What is deliberately NOT done

| item | status | why |
|---|---|---|
| WavLM embeddings | done | GPU job, `notebooks/1_ctc_and_wavlm.ipynb`. Belongs to the fusion stage. |
| CTC frame timings | scripted, not run | `--mode ctc-timing`. **This is the replacement for the broken pause features** — highest-value next step. |
| text embeddings | not started | Needs the final ASR transcripts, so it waits on the ASR stage. |
| ASR-derived timing features | not started | Same dependency. |
| openSMILE / eGeMAPS | not used | Extra binary dependency on four machines; the librosa set covers the same families. Can be added as a family later without changing anything. |
| real jitter / shimmer | not computed | Needs parselmouth. Add as a family if the supervisor asks. |

---

## 8. Known issues to raise, not hide

1. **`CTD_content_ratio` is protocol-sensitive** (effect −0.60, adj. p = 4e-22)
   and should not be. Content-word ratio ought not depend on who typed the
   transcript. Most likely the rich convention transcribes short
   interviewer-prompted responses and backchannels inside `Pat:` turns, which
   are function-word heavy. Excluded from the default set; worth asking
   whoever distributed the corpus.

2. **3 transcripts have malformed markup** (`(1 seconds]`, a `(` with no
   closing bracket, `(seconds)` with no number). Counted in
   `malformed_annotation_count`, not silently dropped.

3. **8 participants have tasks transcribed under *both* conventions.**
   Labelled `annotation_protocol = mixed`, excluded from the confound
   analysis, flagged in the quality file.

4. **`event_count` values changed** on 2026-12-17 when `(buzzer sounds)` and
   `(Oth laughs)` were reclassified. Numbers in `STATUS.md` from before that
   date used the old definition and are not comparable.

5. **The class balance is poor**: 200 HC / 150 MCI / 50 Dementia, with only
   10 Dementia participants in TEST. Every result needs a confidence
   interval, and a 3-class macro-F1 from 10 test cases in the smallest class
   says very little. Consider reporting the binary task as primary.

---

## 9. Security note

`kaggle.json` in the project root contains a **live Kaggle API key**. It must
not be committed, zipped into a share, or uploaded. Revoke and regenerate it
if it has already been shared.
