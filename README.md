# Hearing the Early Signs

Disfluency-faithful speech recognition for early Alzheimer's detection.

> Standard ASR deletes the "um", the repetition and the long silence —
> exactly the things that signal cognitive decline. We measure what that
> deletion costs, and we build a transcriber that keeps them.

---

## Where everything is

```
docs/        read these in order, 1 to 5
src/         the code, grouped by what it does
notebooks/   the five Kaggle notebooks, in run order (these need a GPU)
outputs/     one folder per dataset — the results
models/      the trained LoRA adapter
docker/      what gets graded
```

Every folder has its own README. Start with `docs/1_data_standard.md`, then
`docs/3_confound_report.md` — the second one explains why this project looks
the way it does.

## Run the graded container

```bash
docker build --platform linux/amd64 --provenance=false --sbom=false \
  -f docker/Dockerfile -t <image> .

docker run --rm -v "$PWD/out":/out <image>
```

Twelve seconds, CPU only, no network. Build from the **repository root**, not
from inside `docker/`.

## Reproduce the numbers without Docker

```bash
pip install -r requirements.txt
python src/model/train.py          # fits every model, writes docker/artifacts
python src/model/run.py            # scores the held-out participants
```

Rebuilding features from audio needs the corpus and a GPU — see
`src/data/README.md` and `notebooks/README.md`.

---

## The one thing to understand before reading any result

PROCESS-2 was transcribed under **two different conventions**. 255
participants got rich transcripts with speaker labels and written pause
durations; 137 got sparse ones with neither.

Which convention a participant received **predicts their diagnosis**
(chi-square p = 1.8e-10). And all 18 annotated-pause features separated the
two conventions at rank-biserial 0.50 to 1.00 — far more strongly than they
separated patients from controls.

Those features were measuring the transcriber. They were dropped, and the
whole pause signal had to be rebuilt from audio. That is what the `ctc` and
`asr_timing` branches are for, and neither carries a protocol-sensitive
column.

**Any new dataset must be checked the same way before its features are
trusted.** `src/data/check_transcription_confound.py` does it.

---

## Where the project stands

| stage | status |
|---|---|
| PROCESS-2 data stage | done — 400 participants, 275 usable predictors |
| Whisper fine-tune (LoRA) | done — WER 0.198, filler recall 0.786 |
| Decode all 1200 recordings | done — with word timestamps |
| CTC + WavLM + ASR features | done — six branches, 3822 columns |
| Fusion and classification | done — see `outputs/process2/` |
| Docker submission | done — see `docker/` |
| **DementiaNet** | **not started** — see `outputs/README.md` |
| **Arabic (ARZen, MOCA)** | **not started** — needs an Arabic ASR and its own evaluation |

## Results so far, PROCESS-2

ASR, on the recordings whose reference carries pause markup:

| condition | n | WER | CER | filler recall |
|---|---|---|---|---|
| whisper large-v3 | 1200 | 0.240 | 0.156 | 0.085 |
| large-v3 + prompt | 1200 | 0.222 | 0.141 | 0.354 |
| **whisper-small + LoRA** | 240 | **0.198** | **0.115** | **0.786** |

A 244M model beats a 1.55B one on both, because it was trained to keep the
disfluencies rather than tidy them away. It writes pause markers at 1.10x the
human rate.

Classification, HC vs impaired, 80 held-out participants:

| branch | CV on TRAIN | TEST macro F1 |
|---|---|---|
| acoustic | 0.624 | 0.662 |
| ctc | 0.623 | 0.787 |
| wavlm | 0.610 | 0.737 |
| asr_timing | 0.617 | 0.700 |
| asr_ling | 0.652 | 0.700 |
| text | 0.644 | 0.712 |
| fusion | 0.639 | 0.737 |

**Read that as a group, not a ranking.** The best branch leads the next by
0.008 and the fold-to-fold spread is up to 0.070. With 320 training
participants these are not separable. What the table shows is that every
branch reaches the same level *without reading the transcriber*.

TEST holds **10** Dementia participants. The three-class task is reported,
but no per-class number from ten people is stable, which is why the binary
task is primary.

## What is not committed

The corpus. PROCESS-2 is under a Data Use Agreement: no audio, no transcript
text, no MMSE leaves the machine it was downloaded to. `datasets/` is in
`.gitignore` and the repository ships computed features only.

`kaggle.json` is also ignored — it holds a live API token.
