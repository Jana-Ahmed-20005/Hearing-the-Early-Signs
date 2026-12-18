"""Assemble the six feature branches into one participant-level table.

One module, used by both the training script and the container, so the
container cannot drift from what was trained.

The branches, and why each exists:

  acoustic   240 handcrafted columns from the waveform: F0, energy, spectrum,
             MFCC, voice quality. Measured protocol-sensitivity: 3 of 240.
  ctc        audio-measured pause structure from wav2vec2 blank runs. This is
             what replaced the 18 annotated-pause features the transcription
             confound forced out of the data stage.
  wavlm      768-dim self-supervised speech embedding per recording.
  asr_timing pause and rate features from Whisper word timestamps, plus the
             per-letter duration proxy for sound prolongation.
  asr_ling   disfluency and lexical counts from the ASR text, produced by the
             project's own extractor so they are directly comparable with the
             human-transcript columns.
  text       384-dim sentence embedding of the ASR text per task.

Human-transcript linguistic features are deliberately NOT a branch. They come
from a transcript whose convention predicts diagnosis (chi-square p=1.8e-10),
so a model that uses them is partly reading the transcriber. The whole point
of the ASR branches is to measure the same thing without that channel.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ("CTD", "PFT", "SFT")


def _wide(df: pd.DataFrame, drop=("speaker_id", "task")) -> pd.DataFrame:
    """One row per recording -> one row per participant, task-prefixed."""
    cols = [c for c in df.columns if c not in drop]
    w = df.pivot(index="speaker_id", columns="task", values=cols)
    w.columns = [f"{task}_{col}" for col, task in w.columns]
    return w.reset_index()


def load(outputs, ctc_csv, wavlm_csv, asr_csv, text_csv):
    """Return (table, branch_map, meta, dropped). Every argument is a path.

    `outputs` is one dataset's folder under outputs/, e.g. outputs/process2.
    """
    out = Path(outputs)

    def read(name):
        for p in (out / name, out / (name + ".gz")):
            if p.exists():
                return pd.read_csv(p)
        raise SystemExit(f"{name} not found in {out}.")

    ds = read("dataset_participant_level.csv")
    man = read("feature_manifest.csv")

    # The data stage already measured which columns separate the two
    # transcription conventions. Honour that verdict instead of re-deciding.
    usable = set(man.loc[man.usable_default, "column"])
    acoustic = [c for c in ds.columns
                if c in usable and man.set_index("column").loc[c, "family"]
                .startswith("acoustic")]

    meta = ds[["speaker_id", "diagnosis", "Split", "age", "gender",
               "annotation_protocol"]].copy()

    tab = meta.copy()
    branches: dict[str, list[str]] = {}

    tab = tab.merge(ds[["speaker_id"] + acoustic], on="speaker_id")
    branches["acoustic"] = acoustic

    ctc = _wide(pd.read_csv(ctc_csv))
    tab = tab.merge(ctc, on="speaker_id", how="left")
    branches["ctc"] = [c for c in ctc.columns if c != "speaker_id"]

    wav = _wide(pd.read_csv(wavlm_csv))
    tab = tab.merge(wav, on="speaker_id", how="left")
    branches["wavlm"] = [c for c in wav.columns if c != "speaker_id"]

    asr = pd.read_csv(asr_csv)
    # _timestamp_runs records how badly a recording's timestamps needed
    # repairing. That is provenance about our own pipeline, not something
    # about the patient, so it must never become a predictor.
    asr = asr.drop(columns=[c for c in asr.columns
                            if "timestamp_runs" in c or "loop_truncated" in c])
    timing = [c for c in asr.columns if "_asr_" in c]
    # The linguistic columns come out of the SAME extractor the data stage
    # runs on human transcripts, so they arrive with the same names:
    # CTD_pause_count from the ASR text, CTD_pause_count from the human
    # transcript. The two mean different things and the human one is held
    # back as protocol-sensitive, so leaving the names identical invites
    # exactly the mix-up this project exists to avoid. Renamed on the way in.
    ling_raw = [c for c in asr.columns if c != "speaker_id" and c not in timing]
    rename = {}
    for c in ling_raw:
        task, rest = c.split("_", 1)
        rename[c] = f"{task}_asrtext_{rest}" if task in TASKS else c
    asr = asr.rename(columns=rename)
    ling = [rename[c] for c in ling_raw]
    tab = tab.merge(asr, on="speaker_id", how="left")
    branches["asr_timing"] = timing
    branches["asr_ling"] = ling

    txt = pd.read_csv(text_csv)
    tab = tab.merge(txt, on="speaker_id", how="left")
    branches["text"] = [c for c in txt.columns if c != "speaker_id"]

    # Keep only numeric columns, and drop any that are constant on TRAIN:
    # a column with no variance cannot inform a split and only adds noise to
    # the scaler.
    tr = tab.Split == "TRAIN"
    for name, cols in branches.items():
        keep = []
        for c in cols:
            if not pd.api.types.is_numeric_dtype(tab[c]):
                continue
            v = tab.loc[tr, c]
            if v.notna().sum() < 10 or v.nunique(dropna=True) < 2:
                continue
            keep.append(c)
        branches[name] = keep

    dropped = drop_protocol_sensitive(tab, branches)
    return tab, branches, meta, dropped


def drop_protocol_sensitive(tab, branches, alpha=0.05):
    """Remove columns that separate the two transcription conventions.

    The data stage ran this test over the human-transcript and acoustic
    columns together. The new branches were never tested, and the correction
    for multiple testing depends on how many columns are tested at once, so
    the verdict is re-derived here over the columns actually in use.

    Measured on TRAIN participants only. The test uses no diagnosis label --
    it asks which transcriber a participant got, not what is wrong with them
    -- but running it on all 400 would still let the held-out participants
    influence which columns exist, and the TEST score has to mean something.
    """
    from scipy.stats import mannwhitneyu

    tr = tab.Split == "TRAIN"
    sub = tab[tr & tab.annotation_protocol.isin(
        ["labelled_rich", "unlabelled_sparse"])]
    rich = sub.annotation_protocol == "labelled_rich"

    cols, pvals = [], []
    for name in branches:
        for c in branches[name]:
            a = sub.loc[rich, c].dropna()
            b = sub.loc[~rich, c].dropna()
            if len(a) < 5 or len(b) < 5 or pd.concat([a, b]).nunique() < 2:
                continue
            cols.append((name, c))
            pvals.append(mannwhitneyu(a, b).pvalue)

    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.minimum.accumulate(
        (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    padj = np.empty(len(p))
    padj[order] = np.minimum(adj, 1.0)

    dropped = {}
    for (name, c), q in zip(cols, padj):
        if q < alpha:
            dropped.setdefault(name, []).append(c)
    for name, bad in dropped.items():
        branches[name] = [c for c in branches[name] if c not in bad]
    return dropped
