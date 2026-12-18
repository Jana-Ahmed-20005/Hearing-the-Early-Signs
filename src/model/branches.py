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
    """One row per recording -> one row per participant.

    PROCESS-2 gives every participant the same three tasks, so a task is
    comparable across people and the table pivots into task-prefixed columns.
    DementiaNet gives each person one to three recordings of their own, and
    pivoting those would make one column per recording -- empty for everyone
    else, so every column is constant and the whole branch is then dropped as
    unusable. Those are averaged over a person's recordings instead, with the
    spread where there is more than one and NaN (never 0) where there is one:
    zero would claim their speech did not vary.
    """
    cols = [c for c in df.columns if c not in drop]
    units = df.groupby("speaker_id")["task"].apply(lambda s: frozenset(s))
    shared = units.nunique() == 1 and len(units) > 1

    if shared:
        w = df.pivot(index="speaker_id", columns="task", values=cols)
        w.columns = [f"{task}_{col}" for col, task in w.columns]
        return w.reset_index()

    g = df.groupby("speaker_id")
    w = g[cols].mean()
    sd = g[cols].std()
    sd.columns = [f"{c}_sd" for c in cols]
    return w.join(sd).reset_index()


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

    # speaker_id, diagnosis and Split are what every dataset must carry.
    # The rest is context PROCESS-2 happens to have: demographics, and the
    # transcription convention the confound check needs. A corpus without
    # them is not broken, so they are taken when present.
    need = ["speaker_id", "diagnosis", "Split"]
    extra = [c for c in ("age", "gender", "annotation_protocol")
             if c in ds.columns]
    missing = [c for c in need if c not in ds.columns]
    if missing:
        raise SystemExit(
            f"{Path(outputs).name}: dataset_participant_level.csv is missing "
            f"{missing}. outputs/README.md says what a dataset folder holds.")
    meta = ds[need + extra].copy()
    if "annotation_protocol" not in meta.columns:
        # One transcription convention, so the convention cannot predict
        # anything. The confound test below sees a single group and skips.
        meta["annotation_protocol"] = "single"

    tab = meta.copy()
    branches: dict[str, list[str]] = {}

    tab = tab.merge(ds[["speaker_id"] + acoustic], on="speaker_id")
    branches["acoustic"] = acoustic

    # The acoustic branch always comes from the stage table. The other four
    # come from notebook outputs, and a dataset may not have run them yet;
    # a branch whose input is missing is skipped and said so, because a
    # silently empty branch would show up as a zero score and read as a
    # finding.
    def optional(path, what):
        p = Path(path) if path else None
        if p is None or not p.exists():
            print(f"  [skip] {what}: {p} not found")
            return None
        return pd.read_csv(p)

    # Any transcript features already folded into the stage table (a corpus
    # with no task structure writes them there) form their own branch.
    stage_transcript = [c for c in ds.columns
                        if c in usable
                        and man.set_index("column").loc[c, "branch"]
                        == "transcript"]
    if stage_transcript:
        tab = tab.merge(ds[["speaker_id"] + stage_transcript], on="speaker_id")
        branches["transcript"] = stage_transcript

    ctc = optional(ctc_csv, "CTC timings (notebook 1)")
    if ctc is not None:
        ctc = _wide(ctc)
        tab = tab.merge(ctc, on="speaker_id", how="left")
        branches["ctc"] = [c for c in ctc.columns if c != "speaker_id"]

    wav = optional(wavlm_csv, "WavLM embeddings (notebook 1)")
    if wav is not None:
        wav = _wide(wav)
        tab = tab.merge(wav, on="speaker_id", how="left")
        branches["wavlm"] = [c for c in wav.columns if c != "speaker_id"]

    asr = optional(asr_csv, "ASR features (notebook 3)")
    if asr is None:
        asr = pd.DataFrame({"speaker_id": []})
    # _timestamp_runs records how badly a recording's timestamps needed
    # repairing. That is provenance about our own pipeline, not something
    # about the patient, so it must never become a predictor.
    asr = asr.drop(columns=[c for c in asr.columns
                            if "timestamp_runs" in c or "loop_truncated" in c])
    timing = [c for c in asr.columns if "_asr_" in c]
    if asr.empty:
        ling_raw, rename, ling, timing = [], {}, [], []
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
    if not asr.empty:
        tab = tab.merge(asr, on="speaker_id", how="left")
        branches["asr_timing"] = timing
        branches["asr_ling"] = ling

    txt = optional(text_csv, "text embeddings (notebook 3)")
    if txt is not None:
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

    for name in [k for k, v in branches.items() if not v]:
        print(f"  [skip] {name}: no usable columns")
        branches.pop(name)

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
