"""Run handcrafted acoustic extraction over every PROCESS-2 recording.

    python src/data/extract_acoustic_features.py --data-root <PROCESS-2 dir> [--workers 8]

Writes outputs/evidence/acoustic_features_by_recording.csv -- one row per
(speaker_id, task), no participant identifiers beyond the recording id that is
already the folder name, and no audio.

Resumable: if the output file already exists, recordings already in it are
skipped, so a run that is interrupted picks up where it stopped.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acoustic_features  # noqa: E402


def _one(path_str):
    """Worker: one WAV -> one feature dict. Returns (row, error_or_None)."""
    p = Path(path_str)
    speaker_id = p.parent.name
    task = p.stem.split("__")[-1]
    try:
        y, sr = sf.read(str(p), dtype="float32", always_2d=False)
        feats = acoustic_features.extract(y, sr, task=None)
        feats.update({"speaker_id": speaker_id, "task": task})
        return feats, None
    except Exception as exc:                      # noqa: BLE001
        return ({"speaker_id": speaker_id, "task": task}, f"{type(exc).__name__}: {exc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default=None)
    # 4 by default, not cpu_count: every worker holds a full STFT of its own
    # recording in memory and the longest here are ~9 minutes, so 8 workers
    # starting on long files at once ran this machine out of RAM. The script
    # is resumable, so a failure is recoverable, but keep the default modest.
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: only N files")
    args = ap.parse_args()

    root = Path(args.data_root)
    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent / "outputs" / "acoustic_features_by_recording.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wavs = sorted(root.glob("PROCESS-2_rec__*/*.wav"))
    if args.limit:
        wavs = wavs[:args.limit]
    print(f"Found {len(wavs)} WAV files under {root}")

    done = set()
    if out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev["speaker_id"], prev["task"]))
        print(f"Resuming: {len(done)} recordings already extracted")
    todo = [p for p in wavs if (p.parent.name, p.stem.split("__")[-1]) not in done]
    print(f"To extract: {len(todo)} with {args.workers} workers")
    if not todo:
        print("Nothing to do.")
        return

    rows, errors = [], []
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_one, str(p)): p for p in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            row, err = fut.result()
            rows.append(row)
            if err:
                errors.append({"speaker_id": row["speaker_id"], "task": row["task"], "error": err})
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el:6.0f}s elapsed  "
                      f"~{el / i * (len(todo) - i):6.0f}s left", flush=True)

    new = pd.DataFrame(rows)
    if out_path.exists():
        new = pd.concat([pd.read_csv(out_path), new], ignore_index=True)
    lead = ["speaker_id", "task"]
    new = new[lead + [c for c in new.columns if c not in lead]]
    new = new.sort_values(lead).reset_index(drop=True)
    new.to_csv(out_path, index=False)
    print(f"Wrote {out_path}  shape={new.shape}")

    if errors:
        err_path = out_path.with_name("acoustic_extraction_errors.csv")
        pd.DataFrame(errors).to_csv(err_path, index=False)
        print(f"{len(errors)} failures -> {err_path}")
    else:
        print("No extraction failures.")

    nan_rate = new.drop(columns=lead).isna().mean()
    bad = nan_rate[nan_rate > 0.05]
    if len(bad):
        print("Columns with >5% missing (inspect before using as predictors):")
        print(bad.round(3).to_string())


if __name__ == "__main__":
    main()
