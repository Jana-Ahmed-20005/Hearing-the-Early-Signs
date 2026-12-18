"""What counts as a recording, for any corpus. One definition.

The notebooks used to glob `PROCESS-2_rec__*` directly. That worked for one
corpus and broke for the second, and a second copy of the rule in a second
notebook is how two corpora end up measured by two slightly different ideas
of what a recording is.

Two layouts are understood:

  nested   PROCESS-2: one folder per participant, one file per task.
               PROCESS-2_rec__001/PROCESS-2_rec__001__CTD.wav
           The participant is the folder, the task is the stem's suffix.

  flat     Everything else: one folder of 16 kHz mono WAVs plus a manifest
           CSV that says who each one belongs to.
               audio/<audio_id>.wav
               manifest.csv  with columns audio_id, speaker_id[, task]
           A corpus with no task structure leaves `task` out, and every
           recording is then its own unit.

`prepare_corpus.py` writes the flat form, so any dataset can be carried to
Kaggle as one folder and a small CSV.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd

SR = 16_000
PROCESS2_TASKS = ("CTD", "PFT", "SFT")


def audio_dir(root):
    """The folder holding this corpus's WAVs, or None.

    Not a fixed name: what a dataset's audio folder ends up called depends
    on how it was zipped and uploaded -- "audio", "audio_16k", or the
    manifest's own folder. Looked for rather than assumed, so nobody has to
    rename a folder to match a string in here.
    """
    root = Path(root)
    if list(root.glob("*.wav")):
        return root
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if d.is_dir() and any(d.glob("*.wav")):
            return d
    return None


def find(name="process2", base="/kaggle/input"):
    """Locate a corpus by what it contains, not by the dataset's name.

    Kaggle's mount path depends on how the dataset was zipped, so a
    hard-coded path breaks the first time it is re-uploaded.
    """
    patterns = {
        "process2": os.path.join(base, "**", "PROCESS-2_rec__*", "*.wav"),
    }
    if name in patterns:
        hits = glob.glob(patterns[name], recursive=True)
        if hits:
            return Path(os.path.dirname(os.path.dirname(hits[0]))), "nested"

    # Flat: a manifest with audio beside it. Take the first manifest that
    # actually HAS audio, not simply the first manifest: the repository
    # ships one of its own with no WAVs next to it, and picking that would
    # fail with a message about the wrong folder.
    for mf in sorted(glob.glob(os.path.join(base, "**", "manifest.csv"),
                               recursive=True)):
        root = Path(mf).parent
        if audio_dir(root) is not None:
            return root, "flat"

    # Say what IS there, deep enough to be useful. The first version of this
    # stopped at two levels and showed three empty directories, which told
    # nobody anything: Kaggle nests a dataset several levels down.
    lines, wavs, csvs = [], 0, []
    for r, _, f in os.walk(base):
        depth = r[len(base):].count(os.sep)
        n_wav = sum(1 for x in f if x.lower().endswith(".wav"))
        wavs += n_wav
        csvs += [os.path.join(r, x) for x in f if x.lower().endswith(".csv")]
        if depth <= 4 and (f or depth <= 2):
            shown = ", ".join(sorted(f)[:4]) + ("..." if len(f) > 4 else "")
            lines.append(f"   {r}  ({len(f)} files"
                         + (f", {n_wav} wav" if n_wav else "") + ")"
                         + (f"  {shown}" if shown else ""))
    raise SystemExit(
        f"Could not find the '{name}' audio under {base}.\n"
        f"  .wav files found anywhere: {wavs}\n"
        f"  .csv files found anywhere: {len(csvs)}"
        + ("\n    " + "\n    ".join(csvs[:8]) if csvs else "")
        + "\n\nA flat corpus needs manifest.csv somewhere under /kaggle/input,\n"
        "with its WAVs in an 'audio' folder beside it or in the same folder.\n"
        "If the counts above are 0, the dataset is uploaded but not ATTACHED\n"
        "to this notebook: right panel -> Input -> Add Input.\n\n"
        "What is mounted:\n" + "\n".join(lines[:40]))


def recordings(root, layout="nested"):
    """[(wav path, speaker_id, task_or_None), ...] in a stable order.

    For PROCESS-2 the three tasks are ordered CTD, PFT, SFT: CTD is the
    richest speech, so a run that dies early still leaves one task complete
    and analysable.
    """
    root = Path(root)
    if layout == "nested":
        out = []
        for wav in sorted(root.glob("PROCESS-2_rec__*/*.wav")):
            task = wav.stem.split("__")[-1]
            if task in PROCESS2_TASKS:
                out.append((wav, wav.parent.name, task))
        order = {t: i for i, t in enumerate(PROCESS2_TASKS)}
        return sorted(out, key=lambda r: (order[r[2]], r[1]))

    man = pd.read_csv(root / "manifest.csv")
    audio = audio_dir(root)
    if audio is None:
        raise SystemExit(f"no WAVs under {root}.")
    out = []
    for r in man.itertuples():
        wav = audio / f"{r.audio_id}.wav"
        if wav.exists():
            # Without a task the recording id IS the unit: a participant can
            # have three recordings, and keying on the speaker alone would
            # let the third overwrite the first without a word.
            out.append((wav, r.speaker_id,
                        getattr(r, "task", None) or r.audio_id))
    missing = len(man) - len(out)
    if missing:
        raise SystemExit(f"{missing} of {len(man)} manifest rows have no WAV "
                         f"under {audio}.")
    return sorted(out, key=lambda r: str(r[1]))


def key(speaker_id, unit):
    """The name one recording's outputs are filed under. Always unique."""
    return f"{speaker_id}__{unit}" if unit else str(speaker_id)


def shares_units(recs):
    """True when every speaker has the same set of units.

    PROCESS-2 gives everyone CTD, PFT and SFT, so a unit is comparable across
    people and the per-recording table can be pivoted into task-prefixed
    columns. A corpus where each person has their own recording ids cannot be
    pivoted that way -- it would make one column per recording -- so those
    are averaged over a speaker's recordings instead.
    """
    by = {}
    for _, spk, unit in recs:
        by.setdefault(spk, set()).add(unit)
    sets = list(by.values())
    return len(sets) > 1 and all(x == sets[0] for x in sets)


def load_audio(wav, sr_expected=SR):
    import soundfile as sf
    y, sr = sf.read(str(wav), dtype="float32", always_2d=False)
    if sr != sr_expected:
        raise ValueError(
            f"{Path(wav).name}: {sr} Hz, expected {sr_expected}. Resampling "
            "silently would corrupt every timing feature downstream, so this "
            "stops instead. Run src/data/prepare_corpus.py on the corpus "
            "first -- it converts once, on the record.")
    return y.mean(axis=1) if y.ndim > 1 else y
