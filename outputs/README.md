# outputs — one folder per dataset

`process2/` is the finished example. **Copy its file names exactly** for a new
dataset: `src/model/train.py` and the whole fusion stage look for these names
and nothing else.

```bash
python src/model/train.py dementianet      # reads outputs/dementianet/
```

## What a dataset folder must contain

| file | written by | what it is |
|---|---|---|
| `dataset_participant_level.csv` | `src/data/build_dataset.py` | one row per participant: label, Split, acoustic features |
| `feature_manifest.csv` | same | one row per column: family, branch, whether it is usable |
| `validation_checks.csv` | `src/data/check_audio_and_text.py` | file-level checks, all must PASS |
| `quality_flags.csv` | `src/data/build_dataset.py` | participants worth a second look |
| `summary.json` | same | counts and shapes |
| `evidence/` | the check scripts | the tables behind every number |

Then, from the notebooks:

| file | from |
|---|---|
| `ctc_timing_by_recording.csv` | notebook 1 |
| `wavlm_embeddings_by_recording.csv.gz` | notebook 1 |
| `asr_features_participant_level.csv` | notebook 3 |
| `text_embeddings_participant_level.csv.gz` | notebook 3 |
| `pause_crosscheck_by_recording.csv` | notebook 3 |
| `asr_comparison.csv` | `src/asr/compare_asr.py` |

Large tables are stored gzipped. pandas reads `.csv.gz` with no extra step.

## Adding a dataset: the order to do it in

1. **Read `docs/1_data_standard.md`.** It is the contract every dataset
   follows: 16 kHz mono, audio never modified, no label leakage, fillers kept.
2. Put the corpus under `datasets/<name>/` — it is gitignored and stays on
   your machine.
3. Point `src/data/build_dataset.py` at it. Six scripts currently hard-code
   PROCESS-2's filename pattern (`PROCESS-2_rec__*`); each has a `--pattern`
   argument waiting to be used, or grep for the string.
4. **Run `src/data/check_transcription_confound.py` before you trust a single
   feature.** On PROCESS-2 this found that 18 pause features were measuring
   the transcriber rather than the patient. On DementiaNet the likely
   confound is different — YouTube recordings against clinical ones, so the
   acoustic branch is the one at risk, not the transcript branch.
   `docs/3_confound_report.md` shows what the output looks like.
5. Run notebooks 1 to 3 on Kaggle for that dataset, drop the outputs here.
6. `python src/model/train.py <name>`.

## Arabic (ARZen, MOCA)

Not started. It needs more than a new folder:

* an Arabic ASR — the Whisper LoRA here was trained on English disfluency
  markup and does not transfer
* its own normalizer: `src/data/text_normalizer.py` canonicalises English
  fillers (`umm`, `uhm` → `um`) and knows nothing about Arabic ones
* a separate WER/CER evaluation, because Arabic orthography makes CER behave
  differently from English

The branch structure and the confound check carry over unchanged. The
language-specific parts do not.
