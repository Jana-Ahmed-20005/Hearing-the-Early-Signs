# 0 — The standard: what every dataset must do identically

Read this before touching your corpus. Everything here is already done for
PROCESS-2 and is **not** up for renegotiation per-dataset — if a rule does
not fit your corpus, say so and we change it **everywhere**, once.

Why so strict: every number in this project is a *comparison*. Human vs ASR,
English vs Arabic, baseline vs fine-tuned. A comparison where the two sides
were prepared differently measures the preparation, not the thing.

---

## A. Audio

| step | rule | PROCESS-2 status |
|---|---|---|
| sample rate | **16 kHz** | already native ✅ |
| channels | **mono** (average, do not pick one) | already mono ✅ |
| dtype | **float32 in-memory waveform after decoding**, range approximately ±1.0 | ✅ decoded as float32; original WAV storage subtype is PCM_16 |
| loudness | **do not normalise** | ✅ |
| trimming | **do not trim silence** | ✅ |

**Never trim silence.** It is the single most common "cleaning" step in audio
pipelines and it would delete the project's main signal. Likewise no
denoising, no VAD-based cropping, no loudness normalisation — all of them
alter pause structure.

The PROCESS-2 WAV files audited on 2026-12-17 are stored as `PCM_16` (1,200/1,200), not IEEE-float WAV (`FLOAT`). This does **not** mean the in-memory signal cannot be float32: `soundfile.read(..., dtype='float32')` decodes PCM_16 samples into float32 arrays for downstream processing. Keep the original WAVs unchanged. If a future requirement explicitly demands float32 *storage*, create a separate derived copy and document the conversion; never silently overwrite the source.

Decode with `soundfile`, not by handing a path to the ASR: that path leads
through PyAV, which broke on Kaggle.

---

## B. Transcripts

| step | rule |
|---|---|
| encoding | verify **UTF-8** before anything (`open(f,'rb').read().decode('utf-8')`) |
| speaker turns | keep **participant only** where `Pat:` / `Oth:` labels are present; unlabelled files require an explicit assumption/review |
| labels | strip `Pat:` / `Oth:` markers before counting words |
| fillers | **keep**, canonicalise spellings (`erm`/`err`/`er` → `er`) |
| fragments | **keep** (`poo_`) |
| repetitions | **keep** verbatim |
| pauses | extract durations into a separate list; keep markup out of word counts |
| non-speech | classify with `transcript_annotations.py`, never with a local regex |
| punctuation | strip for WER, keep for reading |
| case | lowercase for WER only |

All of this is `src/data/text_normalizer.py` + `src/data/transcript_annotations.py`. **Call them — do
not reimplement them.** Two normalisers means two rulers, and that is not a
hypothetical: before 2026-12-17 the event regex existed in three files which
disagreed, so `event_count` depended on which file you asked.

### B2. Parenthetical annotations — the ten categories

`src/data/transcript_annotations.py` is the single source of truth. Every `(...)` in a
transcript lands in exactly one category, and `unknown` must stay empty. The
inventory was built by reading every distinct form present in PROCESS-2
(`docs/4_annotation_types.md`); nothing in it is speculative.

| category | example | counts as |
|---|---|---|
| `duration_pause` | `(3 seconds)` | a timed pause |
| `pause_marker` | `(pause)` `(long pause)` | a pause with **no** duration — ASR only; humans never write these in PROCESS-2 (0/1200) |
| `non_speech_event` | `(sighs)` `(hums)` `(clicks tongue)` | the participant's own vocalisation |
| `environment_event` | `(buzzer sounds)` `(phone ringing)` `(dog barking)` | **not** the participant |
| `other_speaker_event` | `(Oth laughs)` | somebody else entirely |
| `redaction` | `(wife name)` | **one spoken word** — a name was said |
| `foreign_speech` | `(speaking in Spanish)` | speech that exists but was not transcribed |
| `unintelligible` | `(?)` `(unclear)` | speech that could not be recovered |
| `uncertain_word` | `(kinga?)` | **one spoken word**, transcriber unsure |
| `malformed` | `(1 seconds]` | broken markup, counted so it is not hidden |

Three of these were being handled wrongly before:

* **`(buzzer sounds)` is the SFT task timer**, not a noise the participant
  made. It occurs 108 times and used to be added to `event_count`, so a
  participant whose task ran to the buzzer looked more disfluent.
* **`(Oth laughs)`** was counted as one of our participant's events.
* **`(wife name)` and `(kinga?)` used to vanish entirely**, silently
  deflating the word count of the recordings that contain them.

`event_count` now means *participant vocalisations only*. Its values differ
from any run before 2026-12-17.

### The one that bit us — now measured

PROCESS-2 is transcribed under **two conventions**: `labelled_rich` writes
turn labels *and* pause durations; `unlabelled_sparse` writes neither. The
full measurement is in `docs/3_confound_report.md`. The three numbers that
decide the policy:

* Every one of the 18 pause features separates the two conventions with
  **rank-biserial 0.50–1.00** — at 1.00 the two groups do not overlap at all.
* Convention is associated with diagnosis at **p = 1.8e-10** (HC 49% rich,
  MCI 83% rich).
* A model given **only** a binary "which convention" column scores
  **macro-F1 0.399**. The whole pause feature set scores **0.446**. Within a
  single convention it falls to **0.049–0.373**.

So most of the apparent pause signal was the transcriber, not the patient.

All 296 candidate predictors were tested, not a shortlist:

| branch | tested | protocol-sensitive | largest effect |
|---|---|---|---|
| transcript (timing & linguistic) | 56 | **21** (38%) | 1.00 |
| handcrafted acoustic | 240 | **3** (1%) | 0.35 |

The acoustic branch survives almost intact, and silence measured from the
waveform (`timing_silence_*`) answers the same question the pause
annotations claim to, with no transcriber identity to leak. That is where
the pause question has to be answered from.

**Policy:** transcript-derived `pause` and `event` features are marked
`safe_across_protocols = False` in `outputs/feature_manifest.csv` and are
**excluded from the default predictor set**. They may be used only inside an
explicitly protocol-controlled analysis. Lexical and disfluency features are
kept — the same test shows they do not differ between conventions. One
exception, `CTD_content_ratio`, failed the test unexpectedly and is excluded
with them.

**Every dataset must record provenance the same way**: who transcribed it,
under what convention, and any flag that differs across the corpus. Then run
`src/data/check_transcription_confound.py` and check whether that flag alone predicts the
label. For DementiaNet the equivalent flag is **recording condition /
source**, not transcriber.

### Speaker attribution — resolved

423 of 1200 transcripts carry no `Pat:`/`Oth:` labels, so their speaker
attribution cannot be proved from text. Rather than guess, the *cost* of
being wrong was measured on the 777 files where ground truth exists, by
computing every feature twice — Oth turns removed, and Oth turns left in
(`src/data/check_speaker_labels.py`).

* Other-speaker speech appears in **8.9%** of labelled files (69 of 777),
  median 1 turn.
* In those files the worst case shifts lexical/disfluency features by a
  median of **≤15%**; across all labelled files the median shift is **0%**.
* No HC/MCI/Dementia conclusion flips either way.
* The 423 unlabelled files contain **zero** `(Oth …)` tags, interviewer
  markers or name redactions, while the labelled files do.

**Policy:** keep all 1200 recordings; strip Oth turns wherever labels exist;
ship `annotation_protocol` and `other_turns` as provenance; re-run every
headline result on the labelled subset as a sensitivity check. Dropping the
423 would remove half the healthy controls to avoid a risk this size.

---

## C. Features — two types, both shared

**Type 1 — timing & disfluency** (`transcript_features.py`), 5 families:

| family | examples |
|---|---|
| disfluency | `filler_rate`, `fragment_rate`, `repetition_rate` |
| pause | `pause_rate`, `pause_mean_s`, `pause_max_s`, `pause_long_count` |
| lexical | `mattr`, `ttr`, `unique_words`, `content_ratio` |
| event | laughs / coughs counts |
| **provenance** | **never a model input** — used only to detect confounds |

Pause threshold **1.0 s**, long-pause threshold **3.0 s**. Same numbers for
every corpus, or the counts are not comparable.

A sixth family, **quality**, was added: `foreign_speech_count`,
`uncertain_word_count`, `redaction_count`, `malformed_annotation_count`,
`unknown_annotation_count`. These measure *speech we could not read*. They
are not predictors; they decide whether a recording's lexical features are
trustworthy, and they feed `outputs/quality_flags.csv`.

**Type 1b — handcrafted acoustic features** (`src/data/acoustic_features.py`),
80 features per recording, computed with librosa only (no openSMILE
dependency for the other three datasets to install):

| family | what it is |
|---|---|
| `acoustic_f0` | pYIN F0 in Hz and semitones: mean/std/min/max/p20/p50/p80/range, voiced-frame ratio |
| `acoustic_energy` | RMS contour in dB, same summary statistics |
| `acoustic_voice_quality` | `f0_ppq_proxy`, `amp_apq_proxy`, `hnr_db_proxy` |
| `acoustic_spectral` | centroid, bandwidth, 85% rolloff, flatness, ZCR |
| `acoustic_mfcc` | MFCC 0–12, mean and std |
| `acoustic_timing` | duration, near-silence frame ratio, silence-run count/max/mean, runs ≥1 s, runs ≥3 s |

Frame settings are **fixed for every corpus**: 1024-sample window (64 ms),
320-sample hop (20 ms), F0 search 60–400 Hz, silence diagnostic threshold
−45 dBFS. Change them in one place or the numbers stop being comparable.

Two warnings that must survive into the write-up:

* **`voiceq_f0_ppq_proxy` and `voiceq_amp_apq_proxy` are NOT jitter and
  shimmer.** Real jitter/shimmer need a glottal-cycle-accurate tracker
  (Praat). These are frame-to-frame relative variation. Do not rename them.
* **The silence threshold is a diagnostic, not voice-activity detection.**
  Nothing is ever removed on the strength of it.

`acoustic_timing` is the branch that matters most here: unlike the
transcript's pause annotations it is produced identically for all 400
participants, so it is **not** subject to the transcription-protocol
confound.

**Type 2 — embeddings** (for the fusion stage): WavLM acoustic, and text
embeddings of the ASR transcript. Frozen, mean-pooled, PCA fitted on TRAIN
only.

---

## C2. The model-facing table

One file, `outputs/dataset_participant_level.csv`, built by
`src/data/build_dataset.py`. **The modelling code reads this and nothing else.**

* **400 rows — one per participant, not per recording.** The label is
  attached to a person, so the row is a person. The three tasks sit side by
  side as `CTD_*`, `PFT_*`, `SFT_*` columns.
* Because a participant is one row, a speaker cannot straddle the train/test
  split. Leakage protection is structural rather than remembered.
* `Split` is PROCESS-2's own TRAIN/TEST column, used as shipped.
* No MMSE, no raw text, no audio, no file paths.
* `age` and `gender` are present but **not predictors by default** — age is
  strongly associated with the label in this cohort, so a model given age can
  score well without listening to anything.

Every column is described in `outputs/feature_manifest.csv`:

| column | meaning |
|---|---|
| `family` | which of the feature families above |
| `branch` | `timing_linguistic`, `acoustic_handcrafted`, or none |
| `is_predictor` | may be fed to a model at all |
| `safe_across_protocols` | survives the transcription-convention test |
| `measured_protocol_sensitive` | failed that test empirically |
| `usable_default` | `is_predictor AND safe_across_protocols` — **start here** |

**Select on the manifest, never on a hard-coded column list.** When
DementiaNet produces its own manifest with the same columns, the ablation
code runs on both without edits.

---

## D. Splits and leakage

- split **by speaker**, never by recording — the same person must not appear
  in train and test
- use the corpus's official split where one exists (PROCESS-2 has `Split`)
- where it does not, or is unusable (**DementiaNet ships 2 test speakers**),
  build a new speaker-grouped stratified split and document the seed
- **the test set is opened once**, at the end of a stage
- feature set and hyperparameters chosen by **CV on TRAIN only**
- fit every scaler, imputer and PCA **inside the training fold**
- **MMSE is never a feature** — it is recorded only for MCI and dementia
  participants, so it leaks the label
- report **95% confidence intervals** on everything

---

## E. Reporting

Every number carries: n, the split it came from, the model that produced it,
and a CI. A bare point estimate from 47 test participants overstates what we
know, and someone will ask.

---

## PROCESS-2 — stage status (2026-12-17)

### Verified by running the pipeline on the real data

| check | result |
|---|---|
| source WAV sample rate 16 kHz | ✅ 1200/1200 |
| source WAV channels mono | ✅ 1200/1200 |
| decoded in-memory waveform float32 | ✅ 1200/1200 |
| original WAV storage subtype PCM_16 (not float32 storage) | ℹ️ by design |
| transcript encoding UTF-8 | ✅ 1200/1200 |
| audio/transcript pairs complete | ✅ 0 missing |
| every parenthetical annotation classified | ✅ 7281/7281, `unknown` = 0 |
| participant-level table built | ✅ 400 rows, 0 duplicates, no MMSE |
| every participant has all 3 tasks | ✅ 400/400 |
| transcription-protocol confound | ✅ measured — `docs/3_confound_report.md` |
| speaker-attribution risk | ✅ bounded — `src/data/check_speaker_labels.py` |
| handcrafted acoustic features | ✅ 80 features × 1200 recordings |
| transcript timing/linguistic features | ✅ |
| quality flags raised | ⚠️ 16 participants, with reasons |

### Resolved, previously open

| was | now |
|---|---|
| 69 unrecognised parenthetical annotations | ✅ all classified; 10 categories in `transcript_annotations.py`; `unknown` = 0 |
| 423 unlabelled transcripts — "attribution assumption" | ✅ risk measured and bounded; policy in §B |
| protocol confound "found" | ✅ quantified; pause + event features excluded from the default predictor set |
| feature table unusable (1200 sparse rows) | ✅ replaced by 400-row participant table |
| `event_count` counted buzzers and other speakers | ✅ fixed; values differ from pre-2026-12-17 runs |

### Still open, by design

| item | owner / stage |
|---|---|
| WavLM embeddings | fusion stage — scripted, needs GPU |
| CTC frame timings | **next** — the replacement for the broken pause features |
| text embeddings | waits on the final ASR transcripts |
| ASR-derived timing features | waits on the ASR stage |
| fine-tune run, fusion | ASR / fusion stages |

Downstream numbers produced before 2026-12-17 (`STATUS.md`, the A/B/C
comparison reports) were computed with the old `event_count` definition and
with pause features that are now known to be protocol-contaminated. They are
not comparable to anything produced after this date and should be regenerated
before being reported.

If your corpus needs something not on this list, raise it — do not solve it
privately.
