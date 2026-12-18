"""Package a corpus as one flat folder plus a manifest, ready for Kaggle.

    python src/data/prepare_corpus.py dementianet

Reads outputs/<dataset>/ -- the participant table for who each recording
belongs to, and the 16 kHz cache build_<dataset>.py already wrote -- and
leaves a folder the notebooks can read through src/data/corpus.py:

    kaggle/<dataset>/audio/<audio_id>.wav
    kaggle/<dataset>/manifest.csv       audio_id, speaker_id[, task]

Nothing is converted here. The conversion happened once, in the build script,
where it was recorded in validation_checks.csv; doing it again in a second
place is how two versions of the same audio start to exist.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import REPO                                        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default=None)
    ap.add_argument("--copy", action="store_true",
                    help="copy the WAVs instead of leaving them where they are")
    a = ap.parse_args()

    src = REPO / "outputs" / a.dataset
    cache = src / "audio_16k"
    if not cache.is_dir():
        raise SystemExit(f"{cache} not found. Run the build script first.")

    inv = pd.read_csv(src / "evidence" / "audio_file_inventory.csv")
    man = inv[["audio_id", "speaker_id"]].copy()
    if "task" in inv.columns:
        man["task"] = inv["task"]

    out = Path(a.out) if a.out else REPO / "kaggle" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "manifest.csv", index=False)

    if a.copy:
        dst = out / "audio"
        dst.mkdir(exist_ok=True)
        for r in man.itertuples():
            shutil.copy2(cache / f"{r.audio_id}.wav", dst / f"{r.audio_id}.wav")
    else:
        print(f"  audio stays at {cache}")
        print("  upload that folder as 'audio/' beside the manifest, or rerun "
              "with --copy")

    total = sum((cache / f"{r.audio_id}.wav").stat().st_size
                for r in man.itertuples()) / 1e6
    print(f"\n{len(man)} recordings, {total:.0f} MB")
    print(f"participants: {man.speaker_id.nunique()}")
    print(f"manifest: {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
