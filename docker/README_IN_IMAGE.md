# Hearing the Early Signs

Disfluency-faithful speech recognition for early Alzheimer's detection,
on the PROCESS-2 corpus (400 participants, 1200 recordings, ~21 h).

## Run it

    docker run --rm -v "$PWD/out":/out <image>

No arguments, no network, no GPU. Finishes in well under a minute on four
cores. Everything lands in `/out`.

`/data` is read if it holds the corpus but is **not required**: PROCESS-2 is
under a Data Use Agreement that forbids redistributing audio or transcripts,
so this image carries computed features, never recordings. An empty `/data`
is reported and the run continues.

## What it does

Loads the frozen models and the held-out participants, scores them, and
writes metrics, figures and a per-participant error table. It does not train:
training needs a GPU and ran separately (`src/train.py`).

## What lands in /out

    metrics.json                 every number, machine-readable
    report_binary.txt            HC vs MCI+Dementia
    report_three_class.txt       HC / MCI / Dementia
    errors_*.csv                 one row per held-out participant
    branch_results_train.csv     cross-validated scores per branch
    figures/branches_*.png       CV beside TEST, per branch
    figures/confusion_*.png
    figures/roc_binary.png
    figures/training_curve.png

## The six branches

| branch | what it is | n |
|---|---|---|
| `acoustic` | handcrafted F0, energy, spectrum, MFCC, voice quality | 237 |
| `ctc` | pause structure from wav2vec2 CTC blank runs | 33 |
| `wavlm` | frozen WavLM-base-plus embedding, mean-pooled | 2304 |
| `asr_timing` | pauses, rates and prolongation from Whisper word timestamps | 54 |
| `asr_ling` | disfluency and lexical counts from the ASR text | 48 |
| `text` | MiniLM sentence embedding of the ASR text | 1152 |

## The thing to read first

PROCESS-2 was transcribed under two conventions. Which convention a
participant got predicts their diagnosis (chi-square p = 1.8e-10), and all 18
annotated-pause features separated the conventions at rank-biserial
0.50–1.00. They measured the transcriber, not the patient, so they were
dropped and the whole pause signal had to be rebuilt from audio.

That is what the `ctc` and `asr_timing` branches are. Both were re-tested:
0 of 33 and 0 of 54 columns are protocol-sensitive, and they agree with each
other at Spearman 0.77 despite coming from two unrelated models.

Human-transcript linguistic features are deliberately **not** a branch.

## Honest limits

* TEST holds 10 Dementia participants. Any per-class number from ten people
  moves by several points on noise, which is why the binary task is primary
  and why the reported model is the one TRAIN cross-validation picked, not
  the one that wins on TEST.
* `ctc_speech_ratio` is emission density, not the fraction of time spent
  speaking. CTC is peaky: most frames are blank even mid-word. It ranks
  participants consistently; its absolute value means nothing.
* `*_dur_per_char_*` is a proxy for sound prolongation. It says a word was
  stretched, not which sound was stretched. Phoneme-level forced alignment
  would be needed for that.
* 177 of 1200 recordings needed their word timestamps repaired, because
  Whisper's chunked pipeline restarts its clock at a chunk boundary. The
  repair refuses to measure across the break rather than guessing.

## Reproducing

    python src/train.py      # needs the corpus outputs; writes artifacts/
    python src/run.py        # what the container runs

Seed 20261218, fixed in both. Library versions pinned in requirements.txt;
scikit-learn must match the version that wrote `models.joblib`.
