# Hearing the Early Signs

**Keeping the "um" in: disfluency-faithful speech recognition for early
Alzheimer's detection.**

---

When someone is in the early stages of cognitive decline, the diagnosis is
often audible before it is sayable. They hesitate. They circle a word they
cannot reach. They pause in the middle of a sentence for three seconds.

Automatic speech recognition is built to remove exactly those things. It is
trained to produce clean, readable sentences — so it quietly deletes the
hesitation, tidies the repetition, and closes the silence.

**This project measures what that deletion costs, and builds a transcriber
that refuses to do it.**

---

## Submission

```
ghcr.io/nour1512/proj-g08:submission
```

| | |
|---|---|
| Group | g08 |
| GitHub owner | nour1512 |
| Project kind | web |
| Port | 7860 |
| Health path | `/` |
| Login required | no |
| GPU required | no |

```bash
docker pull ghcr.io/nour1512/proj-g08:submission
docker run --rm -p 7860:7860 ghcr.io/nour1512/proj-g08:submission
```

Then open <http://127.0.0.1:7860>.

---

## What we actually found

### 1. A 244M model beat a 1.55B one, because we trained it to listen

We fine-tuned Whisper-small with a LoRA adapter whose target was not fluent
English but *faithful* English: write the fillers, keep the repetitions, and
mark the silence with a token so it can be counted.

| | WER ↓ | CER ↓ | filler recall ↑ |
|---|---|---|---|
| Whisper large-v3 | 0.240 | 0.156 | 0.084 |
| large-v3 + prompt | 0.222 | 0.141 | 0.354 |
| **Whisper-small + our LoRA** | **0.198** | **0.115** | **0.786** |

The big model transcribes well and hears almost none of the disfluency. Ours
catches **79% of the fillers** and writes pause markers at 1.10× the human
rate — on a model one sixth the size.

### 2. Half our pause features were measuring the transcriber, not the patient

PROCESS-2 was transcribed under two conventions. Some participants got rich
transcripts with speaker labels and written pause durations; others got
sparse ones with neither.

**Which convention a participant got predicts their diagnosis**
(χ², p = 3.4e-10). Every one of the 18 annotated-pause features separated the
two conventions more strongly than it separated patients from controls.

So we dropped all of them and rebuilt the pause signal from audio instead.

### 3. So we measured how far the confound reached

Dropping the obvious features is not the same as removing the problem, so we
went looking for what was left.

**Within a single convention the confound cannot help at all** — every
participant in the group received the same one, so it carries no information
by construction. That is the clean place to measure, and it is where the
fusion shows what it is really worth:

| measured on | n | fusion AUC | what the protocol alone gets |
|---|---|---|---|
| all 400, mixed | 400 | 0.647 | 0.621 |
| **labelled_rich only** | 255 | **0.748** | 0.500 — it is constant here |
| unlabelled_sparse only | 137 | 0.554 | 0.500 — it is constant here |

On the rich half the fusion reaches **0.748 against a floor of 0.500**. That
is the honest measure of the model, and it is a real result.

The first row is the one to be careful with. Pooled across both conventions,
a classifier handed *only* the convention — one column, no audio — scores
0.621, because the two groups have different diagnosis mixes. That number
says something about how the corpus was assembled, not about a competing
model, and it is why we do not treat the pooled column as the headline.

Per branch, inside each convention:

| branch | all 400 | rich only | sparse only |
|---|---|---|---|
| acoustic | 0.649 | 0.729 | 0.529 |
| wavlm | 0.702 | 0.751 | 0.530 |
| asr_timing | 0.699 | 0.690 | 0.551 |
| asr_ling | 0.714 | 0.750 | 0.597 |
| **ctc** | 0.701 | 0.719 | **0.648** |
| **text** | 0.668 | 0.675 | **0.661** |

*(diagnosis AUC, cross-validated)*

**The CTC timings and the text embeddings are the two that hold up on both
halves** — and they are the two branches this project built specifically so
that nothing would be reading the transcriber. The sparse group has only 36
impaired participants, so the direction is clear and the exact figures are
not.

### 4. Early detection is a harder question than it looks

"Early" means catching **MCI**, not dementia. Pooling MCI with dementia lets
the obvious cases carry the score, so we ran HC vs MCI on its own:

| branch | HC vs MCI+Dem | HC vs MCI |
|---|---|---|
| wavlm | 0.848 | **0.850** |
| ctc | 0.838 | 0.802 |
| asr_timing | 0.786 | 0.698 |

*(test AUC)*

**WavLM holds; the timing features fall away.** Pauses and slow speech are
late signs. In MCI they have not arrived yet. That is a clinical finding, not
a tuning problem.

### 5. It generalises — to a second corpus with a different problem

We ran the same code on **DementiaNet**: 178 participants, assembled from
public video. Its risks are the opposite of PROCESS-2's. No clinical
protocol, recordings from anywhere, 44.1 kHz stereo.

So we checked for the equivalent confound before trusting anything:

```
transcript availability vs diagnosis    p = 0.57     no confound
recording conditions vs diagnosis       |effect| <= 0.09
```

Four branches, fusion at **0.692** cross-validated. And the ordering flips:
the transcript branch beats the acoustic one, which is exactly what the
PROCESS-2 confound predicts — there the transcript features had to be cut
back, here they did not.

**One thing DementiaNet cannot do is test early detection.** It has
`Dementia` and `NoDementia` and no prodromal class at all, so there is no MCI
to catch. It tests whether the signal carries to a second corpus, which is a
different and also necessary question. Early detection is measured on
PROCESS-2, where MCI exists.

### 6. And the Arabic half of the problem

Almost all of this literature is English. A screening tool that only works in
English is not a screening tool for most of the world, so two of us took the
Arabic side.

**ArzEn** — Egyptian Arabic–English code-switching, 38 speakers, 11.4 hours
across a leak-free recording-level split. 6,216 utterances with linguistic
features: hesitation tags, repetitions, language switches, code-switching
share, speaker-level MATTR. 176 utterances manually reviewed against the
audio. Most utterances are Arabic-dominant code-switching rather than either
language alone, which is the point: people with cognitive decline reach for
whichever language gives them the word.

**MoCA** — Arabic clinical recordings. 473 recordings from 24 participants,
909 features across transcript timing, eGeMAPS and WavLM.

**Neither can train a classifier yet, and we would rather say so.** ArzEn is
a code-switching corpus with no cognitive labels at all. The MoCA set has
features and splits but no diagnosis column — and inferring one from file
names would be inventing the thing we are supposed to be measuring. The ArzEn
timestamp unit is also unconfirmed in the corpus paper, so speech rate and
pause duration are deliberately not produced; the gate stays closed until
someone verifies it.

What they give us now is a validated Arabic pipeline, and the honest scope
statement to go with it: the modelling result in this repository is English.
The Arabic work is the groundwork for the version that is not.

---

## What is in here

```
docs/        read 1 → 5; start with 3_confound_report.md
src/data/    corpus to feature table — runs on CPU
src/asr/     Whisper: fine-tune, decode, evaluate
src/model/   six branches, fusion, the graded run
notebooks/   the GPU steps, in order; one CORPUS switch at the top
outputs/     one folder per dataset: process2/, dementianet/, ArzEn_Final.zip
models/      the LoRA adapter, 18 MB
docker/      the submission image
```

Every folder has its own README.

## Running it

The submitted image is the web one above. `docker/` in this repository holds
the batch build, which scores the held-out participants and writes the
figures and per-participant errors to `/out`:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile -t <image> .
docker run --rm -v "$PWD/out":/out <image>
```

Twelve seconds, CPU only, no network. Or without Docker:

```bash
pip install -r requirements.txt
python src/model/train.py              # or: train.py dementianet
python src/model/run.py
```

Rebuilding features from audio needs the corpus and a GPU — see
`notebooks/README.md`.

## Adding a dataset

`outputs/README.md` lists the file names a dataset folder must use, and the
order to build them in. The notebooks take one `CORPUS` line; there is no
second copy of anything per corpus, on purpose. Two copies of a measurement
is how two corpora end up measured by two slightly different rules.

**Run `src/data/check_transcription_confound.py` before trusting a single
feature.** That is the lesson of this repository.

---

## What we would tell you not to quote

- **TEST is 80 participants, 10 of them with dementia.** Per-class numbers
  from ten people move by several points on noise. The binary task is the
  primary result; the three-class one is reported, not relied on.
- **Fusion does not beat its best branch** on early detection — WavLM alone
  gets 0.850, fusion 0.717. With 280 training participants and 3,822
  features, combining everything adds more noise than signal. We report it
  as it came out.
- **CTC blank runs are not silence.** A blank frame means the model emitted
  no token, which is usually but not always a pause. The features rank
  participants consistently and agree with Whisper's word timestamps at
  ρ = 0.77; their absolute values mean nothing.
- **`dur_per_char` is a proxy for sound prolongation.** It says a word was
  stretched, not which sound was stretched.
- **The acoustic branch still carries the confound** (AUC 0.715 for
  predicting the transcription convention), even after per-column filtering.
  Filtering one column at a time does not remove a signal spread across many.
  This is why we report within-convention figures alongside the pooled ones.

## The data

PROCESS-2 and DementiaNet are under data use agreements. **No audio, no
transcript text, and no MMSE is in this repository** — only computed
features, which are numbers. `datasets/` is gitignored and stays on the
machine it was downloaded to.

---

## The team

Four of us. Jana on the PROCESS-2 data stage, the ASR fine-tune and the
fusion; Dana on DementiaNet; Malak on ArzEn; Nour on the Arabic MoCA
pipeline and the container.

---

*Zewail City · Speech Recognition course project*
