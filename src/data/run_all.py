"""Rebuild the whole PROCESS-2 data stage from the raw corpus, in order.

    python src/data/run_all.py --data-root /path/to/PROCESS-2

Takes about 25 minutes, almost all of it step 3.

  1. test_preprocessing            are the preprocessing rules actually holding?
  2. check_audio_and_text          every WAV and transcript, against the standard
  3. extract_acoustic_features     80 acoustic features x 1200 recordings (slow)
  4. list_annotation_types         every bracket in the corpus is classified
  5. build_dataset                 the 400-row table the models read
  6. check_transcription_confound  which features the two transcription
                                   conventions contaminate
  7. build_dataset (again)         folds step 6's findings into the manifest
  8. check_speaker_labels          bounds the risk from unlabelled transcripts

Steps 5 and 7 are the same script run twice on purpose: the manifest cannot
know which features are contaminated until the confound check has measured
it, and the confound check needs a dataset to measure. Running build twice is
cheaper and more honest than hard-coding the answer.

Not included: WavLM embeddings and CTC timings. They need a GPU and belong to the
fusion stage; run it on Kaggle.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOTAL = 8


def step(n, title, cmd):
    print(f"\n{'=' * 72}\n[{n}/{TOTAL}] {title}\n{'=' * 72}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-u", *cmd])
    if r.returncode != 0:
        sys.exit(f"\nFAILED at step {n}: {title}")
    print(f"-- done in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-acoustic", action="store_true",
                    help="reuse the acoustic table instead of recomputing it")
    args = ap.parse_args()

    root = Path(args.data_root).resolve()
    if not (root / "meta-info.csv").exists():
        sys.exit(f"meta-info.csv not found under {root}. "
                 "Point --data-root at the PROCESS-2 folder itself.")

    s = lambda name: str(HERE / name)  # noqa: E731
    dr = ["--data-root", str(root)]

    step(1, "Preprocessing policy tests", [s("test_preprocessing.py")])
    step(2, "Check every audio and transcript file", [s("check_audio_and_text.py"), *dr])
    if args.skip_acoustic:
        print(f"\n[3/{TOTAL}] Acoustic extraction skipped (--skip-acoustic)")
    else:
        step(3, "Extract acoustic features (slow)",
             [s("extract_acoustic_features.py"), *dr, "--workers", str(args.workers)])
    step(4, "List annotation types", [s("list_annotation_types.py"), *dr])
    step(5, "Build participant-level dataset", [s("build_dataset.py"), *dr])
    step(6, "Check the transcription-convention confound",
         [s("check_transcription_confound.py")])
    step(7, "Rebuild dataset, confound-aware", [s("build_dataset.py"), *dr])
    step(8, "Check speaker labels", [s("check_speaker_labels.py"), *dr])

    print(f"""
{'=' * 72}
DONE. Read, in this order:
  docs/3_confound_report.md             what the data will and will not support
  docs/2_decisions.md                    the decisions and why
  outputs/dataset_participant_level.csv 400 rows, the table the models read
  outputs/feature_manifest.csv          which columns are usable
{'=' * 72}""")


if __name__ == "__main__":
    main()
