"""Check every audio and transcript file against the standard.

    python src/data/check_audio_and_text.py --data-root <PROCESS-2 dir>

Answers the questions docs/1_data_standard.md asks about the raw files, by reading
them -- not by trusting the corpus description:

  * is every WAV 16 kHz, mono and readable?
  * how is it actually stored on disk (PCM_16 vs FLOAT), as opposed to what
    dtype we decode it into?
  * is every transcript valid UTF-8?
  * does every participant have all three tasks, audio and text?
  * how much near-silence is in each recording?

Nothing is modified. The silence numbers are DIAGNOSTIC: they describe the
recordings, they are not voice-activity detection, and no sample is ever
dropped on the strength of them.

Writes outputs/evidence/audio_file_inventory.csv,
outputs/evidence/transcript_file_inventory.csv, and the file-level rows of
outputs/validation_checks.csv.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]          # src/data/ -> src/ -> repository root


def default_outputs(dataset="process2"):
    # Results live in outputs/<dataset>/, one folder per corpus, never beside
    # the code. See outputs/README.md for the file names a dataset must use.
    return REPO / "outputs" / dataset

TASKS = ("CTD", "PFT", "SFT")

EXPECTED_SR = 16_000
EXPECTED_CHANNELS = 1
EXPECTED_DECODED_DTYPE = "float32"
#: Amplitude at or below which a sample counts as near-silent. Diagnostic only.
SILENCE_AMPLITUDE = 1e-4
#: A silent stretch this long is worth reporting (the standard's pause floor).
SILENCE_MIN_S = 1.0

NAME_RE = re.compile(r"(PROCESS-2_rec__\d+)__(CTD|SFT|PFT)", re.I)


def parse_name(path: Path):
    m = NAME_RE.search(path.stem)
    return (m.group(1), m.group(2).upper()) if m else (None, None)


def silence_diagnostics(path: Path, samplerate: int, chunk=262_144):
    """Near-silence statistics, read in bounded chunks so memory stays flat."""
    total = near_zero = longest = current = finite_count = 0
    peak = 0.0
    dtypes = set()
    with sf.SoundFile(str(path)) as f:
        while True:
            block = f.read(frames=chunk, dtype=EXPECTED_DECODED_DTYPE, always_2d=True)
            if block.size == 0:
                break
            dtypes.add(block.dtype.name)
            finite = np.isfinite(block)
            finite_count += int(finite.sum())
            vals = np.abs(block[finite])
            if vals.size:
                peak = max(peak, float(vals.max()))
            mask = finite & (np.abs(block) <= SILENCE_AMPLITUDE)
            near_zero += int(mask.sum())
            total += int(mask.size)
            for is_silent in mask.all(axis=1):      # a frame is silent only if
                if is_silent:                        # every channel is
                    current += 1
                    longest = max(longest, current)
                else:
                    current = 0
    return {
        "decoded_samples": total,
        "decoded_dtype": ",".join(sorted(dtypes)) if dtypes else None,
        "finite_fraction": finite_count / total if total else np.nan,
        "peak_abs": peak if finite_count else np.nan,
        "near_zero_sample_fraction": near_zero / total if total else np.nan,
        "longest_near_zero_run_s": longest / samplerate if samplerate else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--outputs", default=str(default_outputs()))
    args = ap.parse_args()

    root = Path(args.data_root)
    out = Path(args.outputs)
    (out / "evidence").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- audio
    rows = []
    wavs = sorted(root.rglob("*.wav"))
    print(f"Reading {len(wavs)} WAV files ...")
    for i, p in enumerate(wavs, 1):
        sid, task = parse_name(p)
        row = {"file": f"{p.parent.name}/{p.name}", "speaker_id": sid, "task": task,
               "read_ok": False, "error": None}
        try:
            info = sf.info(str(p))
            row.update(samplerate=info.samplerate, channels=info.channels,
                       frames=info.frames, duration_s=info.duration,
                       storage_subtype=info.subtype, format=info.format,
                       read_ok=True, **silence_diagnostics(p, info.samplerate))
        except Exception as exc:                            # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        if i % 200 == 0:
            print(f"  {i}/{len(wavs)}", flush=True)
    audio = pd.DataFrame(rows)
    audio.to_csv(out / "evidence" / "audio_file_inventory.csv", index=False)

    # -------------------------------------------------------- transcripts
    rows = []
    txts = sorted(root.rglob("*.txt"))
    for p in txts:
        sid, task = parse_name(p)
        row = {"file": f"{p.parent.name}/{p.name}", "speaker_id": sid,
               "task": task, "utf8_ok": False, "chars": np.nan, "error": None}
        try:
            text = p.read_bytes().decode("utf-8")           # strict, no fallback
            row.update(utf8_ok=True, chars=len(text))
        except Exception as exc:                            # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    text = pd.DataFrame(rows)
    text.to_csv(out / "evidence" / "transcript_file_inventory.csv", index=False)

    # ---------------------------------------------------------- checks
    meta = pd.read_csv(root / "meta-info.csv").rename(columns={"IDs": "speaker_id"})
    expected = {(str(s), t) for s in meta["speaker_id"] for t in TASKS}
    keys = lambda df: {(str(r.speaker_id), r.task) for r in df.itertuples()   # noqa: E731
                       if pd.notna(r.speaker_id) and pd.notna(r.task)}

    n = len(audio)
    checks = [
        ("audio sample rate 16 kHz", int(audio.samplerate.eq(EXPECTED_SR).sum()), n,
         "read from the WAV header"),
        ("audio mono", int(audio.channels.eq(EXPECTED_CHANNELS).sum()), n,
         "read from the WAV header"),
        ("audio readable", int(audio.read_ok.sum()), n, "decoded in chunks, no writes"),
        ("audio samples all finite", int(audio.finite_fraction.eq(1.0).sum()), n,
         "no NaN or inf in any decoded sample"),
        ("decoded waveform is float32", int(audio.decoded_dtype.eq(EXPECTED_DECODED_DTYPE).sum()),
         n, "in-memory dtype; storage subtype is reported separately and is PCM_16"),
        ("transcript valid UTF-8", int(text.utf8_ok.sum()), len(text),
         "strict decoding, no error handler"),
        ("audio present for every participant x task",
         len(expected) - len(expected - keys(audio)), len(expected), ""),
        ("transcript present for every participant x task",
         len(expected) - len(expected - keys(text)), len(expected), ""),
    ]
    df = pd.DataFrame(checks, columns=["check", "passed", "total", "note"])
    df["status"] = np.where(df.passed == df.total, "PASS", "FAIL")
    df = df[["check", "status", "passed", "total", "note"]]
    df.to_csv(out / "validation_checks.csv", index=False)

    print()
    print(df.to_string(index=False))
    print()
    print("Storage subtype on disk (NOT the decoded dtype):")
    print(audio.storage_subtype.value_counts().to_string())
    print()
    print("Silence diagnostics (descriptive only; nothing was removed):")
    print(audio[["duration_s", "near_zero_sample_fraction",
                 "longest_near_zero_run_s"]].describe().round(3).to_string())
    print(f"\nRecordings with a silent stretch >= {SILENCE_MIN_S}s: "
          f"{int(audio.longest_near_zero_run_s.ge(SILENCE_MIN_S).sum())}")

    if (df.status == "FAIL").any():
        print("\nSOME CHECKS FAILED - see outputs/validation_checks.csv")
    else:
        print("\nAll file-level checks passed.")


if __name__ == "__main__":
    main()
