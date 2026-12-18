# src — the code

Three groups, in the order the pipeline runs.

## `data/` — corpus to feature table

Runs on CPU. Everything a new dataset needs.

| file | what it does |
|---|---|
| `run_all.py` | runs the eight steps below in order |
| `check_audio_and_text.py` | every WAV and transcript against the standard |
| `transcript_annotations.py` | classifies every `(...)` form — the single source of truth |
| `text_normalizer.py` | cleaning for WER; keeps fillers, drops markup |
| `transcript_features.py` | disfluency, lexical and pause counts from text |
| `acoustic_features.py` | 80 features from one waveform |
| `extract_acoustic_features.py` | runs the above over a corpus |
| `build_dataset.py` | folds recordings into one row per participant |
| `check_transcription_confound.py` | **run this before trusting any feature** |
| `check_speaker_labels.py` | how much non-patient speech is in the transcripts |
| `list_annotation_types.py` | inventory of every annotation form found |
| `paths.py` | where results go — `outputs/<dataset>/`, defined once |
| `test_preprocessing.py` | 52 policy tests on synthetic text; needs no corpus |

```bash
python src/data/run_all.py --data-root datasets/PROCESS-2
python src/data/test_preprocessing.py          # safe to share: no real data
```

## `asr/` — Whisper

| file | what it does |
|---|---|
| `build_finetune_data.py` | turns transcripts into 30-second training windows |
| `finetune_lora.py` | the LoRA fine-tune (GPU) |
| `run_whisper.py` | decode a corpus |
| `compare_asr.py` | WER, CER, filler recall, pause markers, per condition |
| `metrics.py` | the metric definitions |
| `loop_guard.py` | cuts Whisper's degeneration loops without cutting real stammering |

Notebook 2 imports `loop_guard` rather than repeating it, so the rule that
cuts a transcript is the same rule the evaluation scores it by.

`loop_guard` matters more than it looks. Whisper repeats a token forever on
long or quiet audio. The thresholds (12 / 8 / 6 for 1-, 2- and 3-word spans)
are measured, not guessed: the longest genuine repetition in 1200 human
transcripts is nine, and degenerate output starts at seventeen. Nothing falls
between. A blanket `no_repeat_ngram_size` would delete the stammering we are
paying GPU hours to keep.

## `model/` — branches, fusion, the graded run

| file | what it does |
|---|---|
| `branches.py` | assembles the six branches; drops protocol-sensitive columns |
| `train.py` | fits every model, writes `docker/artifacts/` |
| `run.py` | what the container runs: loads, scores, writes `/out` |

```bash
python src/model/train.py              # process2 by default
python src/model/train.py <dataset>    # any folder under outputs/
python src/model/run.py
```

`run.py` is copied into the image as `/app/src/run.py` and imports nothing
from `data/` or `asr/`, so the image stays small and installs no torch.
