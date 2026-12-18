"""Assemble the model-ready PROCESS-2 dataset: ONE ROW PER PARTICIPANT.

    python src/data/build_dataset.py --data-root <PROCESS-2 dir>

WHY THIS FILE EXISTS
--------------------
An earlier version of this stage produced one row per *recording*: 1200
rows, every feature name prefixed with its task (CTD_/PFT_/SFT_), so two
thirds of every row were NaN -- the CTD row had CTD_* filled and PFT_*/SFT_*
empty, and so on.  Handed to a classifier that is 400 participants' worth of
information spread over 1200 rows with 66% missing cells, and a naive
`dropna()` empties the table.

The unit of analysis in this project is the PARTICIPANT (the label - HC / MCI /
Dementia - is attached to a person, not to a recording), so the model-facing
table has 400 rows, each carrying all three tasks side by side.

WHAT IT WRITES
--------------
outputs/dataset_participant_level.csv
    400 rows x (transcript features + acoustic features + metadata).
    The one file the modelling code should read.  Contains NO MMSE, no raw
    text and no audio.

outputs/feature_manifest.csv
    One row per column, saying: which family it belongs to, whether it is a
    predictor at all, whether it is safe to use across transcription
    protocols, and which modality branch it feeds.  This is what the ablation
    study selects on, and what the teammate on DementiaNet has to reproduce.

outputs/quality_flags.csv
    Participants whose features should be treated with caution and why.

SPLIT POLICY
------------
The `Split` column (TRAIN/TEST) ships with PROCESS-2 and is used as given --
it is not re-drawn here.  Because one participant has exactly three
recordings and the row is the participant, there is no way for the same
speaker to appear on both sides of the split; speaker-level separation is
structural rather than something to remember to do.  Any scaler, PCA or
feature selection is fitted on TRAIN only -- that happens in the modelling
code, not here, and this file deliberately does not scale anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]          # src/data/ -> src/ -> repository root


def default_outputs(dataset="process2"):
    # Results live in outputs/<dataset>/, one folder per corpus, never beside
    # the code. See outputs/README.md for the file names a dataset must use.
    return REPO / "outputs" / dataset

sys.path.insert(0, str(HERE))
import acoustic_features  # noqa: E402
import transcript_features  # noqa: E402

TASKS = ("CTD", "PFT", "SFT")

#: Columns that identify a participant or describe the study design rather
#: than the speech.  Never predictors.
KEY_COLS = ["speaker_id"]
LABEL_COLS = ["diagnosis"]
DESIGN_COLS = ["Split"]
#: Demographics. Available, but NOT predictors by default: age is strongly
#: associated with the label in this cohort, so a model given age can score
#: well without listening to anything.  Kept so they can be used as covariates
#: in the statistical analysis, and so age-matched subgroup checks are possible.
DEMOGRAPHIC_COLS = ["age", "gender"]
#: MMSE is the clinical score the diagnosis is partly derived from.  Using it
#: as a feature is circular. It is dropped here and never written out.
FORBIDDEN_COLS = ["MMSE", "IDs"]


def build_transcript_features(data_root: Path):
    """Transcript features, per participant AND per recording.

    Returns (wide, long): `wide` is one row per participant with CTD_/PFT_/SFT_
    columns side by side -- what the models read. `long` is one row per
    recording, kept as evidence so a surprising participant value can be
    traced back to the task it came from.
    """
    rows = {}
    long_rows = []
    protocols = {}
    for txt in sorted(data_root.glob("PROCESS-2_rec__*/*.txt")):
        speaker_id = txt.parent.name
        task = txt.stem.split("__")[-1]
        if task not in TASKS:
            continue
        feats = transcript_features.extract(
            txt.read_text(encoding="utf-8"), task)
        protocol = feats.pop(f"{task}_annotation_protocol")
        protocols.setdefault(speaker_id, []).append(protocol)
        rows.setdefault(speaker_id, {"speaker_id": speaker_id}).update(feats)
        long_rows.append({"speaker_id": speaker_id, "task": task,
                          "annotation_protocol": protocol,
                          **{k[4:]: v for k, v in feats.items()
                             if k.startswith(f"{task}_")}})

    df = pd.DataFrame(list(rows.values()))
    # One protocol label for the participant.  392 of 400 participants are
    # internally consistent; the 8 that are not get 'mixed' and a quality flag.
    df["annotation_protocol"] = df["speaker_id"].map(
        lambda s: protocols[s][0] if len(set(protocols[s])) == 1 else "mixed")
    return df, pd.DataFrame(long_rows)


def load_acoustic_features(path: Path) -> pd.DataFrame:
    """Pivot the per-recording acoustic table to one row per participant."""
    if not path.exists():
        print(f"  [skip] {path.name} not found -- acoustic branch omitted. "
              f"Run src/data/extract_acoustic_features.py first.")
        return pd.DataFrame(columns=["speaker_id"])
    long = pd.read_csv(path)
    feat_cols = [c for c in long.columns if c not in ("speaker_id", "task")]
    wide = long.pivot(index="speaker_id", columns="task", values=feat_cols)
    wide.columns = [f"{task}_{feat}" for feat, task in wide.columns]
    return wide.reset_index()


def build_manifest(columns, protocol_sensitive=frozenset()) -> pd.DataFrame:
    """Describe every column: family, branch, and whether it may be a predictor.

    `protocol_sensitive` is the empirically measured list written by
    src/data/check_transcription_confound.py.  Two things mark a column unsafe: belonging to a
    family we expect to be convention-dependent (pause, event), and being
    *measured* to differ between the conventions.  The second catches what the
    first does not -- CTD_content_ratio was not expected to fail and does.
    """
    recs = []
    for col in columns:
        if col in KEY_COLS:
            fam, branch, pred, safe = "key", "none", False, True
        elif col in LABEL_COLS:
            fam, branch, pred, safe = "label", "none", False, True
        elif col in DESIGN_COLS:
            fam, branch, pred, safe = "design", "none", False, True
        elif col in DEMOGRAPHIC_COLS:
            fam, branch, pred, safe = "demographic", "none", False, True
        elif col == "annotation_protocol":
            fam, branch, pred, safe = "provenance", "none", False, True
        elif col.startswith(("CTD_", "PFT_", "SFT_")) and acoustic_features.family_of(col) != "acoustic_other":
            fam = acoustic_features.family_of(col)
            branch, pred, safe = "acoustic_handcrafted", True, True
        else:
            fam = transcript_features.group_of(col)
            branch = "timing_linguistic"
            pred = fam not in transcript_features.EXCLUDED_GROUPS and fam != "quality"
            safe = not transcript_features.is_protocol_dependent(col)
        if col in protocol_sensitive:
            safe = False
        recs.append({
            "column": col,
            "family": fam,
            "branch": branch,
            "is_predictor": pred,
            "safe_across_protocols": safe,
            "measured_protocol_sensitive": col in protocol_sensitive,
        })
    man = pd.DataFrame(recs)
    # A protocol-dependent feature is a predictor only inside a
    # protocol-controlled analysis.  Make that explicit rather than implied.
    man["usable_default"] = man["is_predictor"] & man["safe_across_protocols"]
    return man


def quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Participants whose features need a caveat, with the reason."""
    flags = []
    for row in df.itertuples():
        reasons = []
        if getattr(row, "annotation_protocol", "") == "mixed":
            reasons.append("tasks transcribed under different conventions")
        for task in TASKS:
            if getattr(row, f"{task}_foreign_speech_count", 0) > 0:
                reasons.append(f"{task}: untranscribed non-English speech")
            if getattr(row, f"{task}_other_speaker_event_count", 0) > 0:
                reasons.append(f"{task}: another speaker audible")
            if getattr(row, f"{task}_unintelligible", 0) >= 5:
                reasons.append(f"{task}: >=5 unintelligible stretches")
            if getattr(row, f"{task}_malformed_annotation_count", 0) > 0:
                reasons.append(f"{task}: malformed annotation markup")
            n_words = getattr(row, f"{task}_n_words", np.nan)
            if pd.notna(n_words) and n_words <= 3:
                reasons.append(f"{task}: almost no speech transcribed")
        if reasons:
            flags.append({"speaker_id": row.speaker_id,
                          "n_reasons": len(reasons),
                          "reasons": "; ".join(reasons)})
    return pd.DataFrame(flags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--outputs", default=str(default_outputs()))
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out = Path(args.outputs)
    out.mkdir(parents=True, exist_ok=True)

    print("Transcript features ...")
    tdf, long_tf = build_transcript_features(data_root)
    print(f"  {tdf.shape[0]} participants x {tdf.shape[1]} columns")

    print("Acoustic features ...")
    adf = load_acoustic_features(out / "evidence" / "acoustic_features_by_recording.csv")
    if not adf.empty:
        print(f"  {adf.shape[0]} participants x {adf.shape[1]} columns")

    print("Metadata ...")
    meta = pd.read_csv(data_root / "meta-info.csv").rename(
        columns={"IDs": "speaker_id"})
    meta = meta.drop(columns=[c for c in FORBIDDEN_COLS if c in meta.columns],
                     errors="ignore")

    df = tdf
    if not adf.empty:
        df = df.merge(adf, on="speaker_id", how="left", validate="one_to_one")
    df = df.merge(meta, on="speaker_id", how="left", validate="one_to_one")

    # --- integrity checks that must hold before anything downstream runs ---
    problems = []
    if len(df) != 400:
        problems.append(f"expected 400 participants, got {len(df)}")
    if df["speaker_id"].duplicated().any():
        problems.append("duplicate speaker_id")
    if df["diagnosis"].isna().any():
        problems.append(f"{int(df['diagnosis'].isna().sum())} rows without a diagnosis")
    for task in TASKS:
        miss = df[f"{task}_n_words"].isna().sum()
        if miss:
            problems.append(f"{miss} participants missing {task} transcript features")
    if any(c in df.columns for c in FORBIDDEN_COLS):
        problems.append("MMSE or raw IDs leaked into the model table")
    if problems:
        print("\nINTEGRITY PROBLEMS:")
        for p in problems:
            print("  FAIL", p)
    else:
        print("\nIntegrity checks: all passed "
              "(400 unique participants, every task present, no MMSE).")

    # column order: keys, label, design, demographics, then features
    lead = KEY_COLS + LABEL_COLS + DESIGN_COLS + DEMOGRAPHIC_COLS + ["annotation_protocol"]
    lead = [c for c in lead if c in df.columns]
    df = df[lead + sorted(c for c in df.columns if c not in lead)]

    # Fold in the measured confound list from the previous confound_report run,
    # if there is one.  First ever run has none: build the dataset, run
    # src/data/check_transcription_confound.py, then re-run this to pick up its findings.
    sens_path = out / "evidence/confound_sensitive_features.csv"
    protocol_sensitive = set()
    if sens_path.exists():
        protocol_sensitive = set(pd.read_csv(sens_path)["column"])
        print(f"  using {len(protocol_sensitive)} measured protocol-sensitive "
              f"columns from {sens_path.name}")
    else:
        print("  [note] no protocol_sensitive_features.csv yet -- run "
              "src/data/check_transcription_confound.py then re-run this script")

    man = build_manifest(df.columns, protocol_sensitive)
    flags = quality_flags(df)

    (out / "evidence").mkdir(parents=True, exist_ok=True)
    long_tf.to_csv(out / "evidence" / "transcript_features_by_recording.csv", index=False)
    df.to_csv(out / "dataset_participant_level.csv", index=False)
    man.to_csv(out / "feature_manifest.csv", index=False)
    flags.to_csv(out / "quality_flags.csv", index=False)

    print(f"\nWrote {out / 'dataset_participant_level.csv'}  shape={df.shape}")
    print(f"Wrote {out / 'feature_manifest.csv'}")
    print(f"Wrote {out / 'quality_flags.csv'}  "
          f"({len(flags)} participants flagged)")

    print("\nPredictor columns by branch and family:")
    print(man[man.is_predictor].groupby(["branch", "family"]).size()
          .rename("n").to_frame().to_string())
    print(f"\nUsable by default (predictor AND protocol-safe): "
          f"{int(man.usable_default.sum())} of {len(man)} columns")
    print(f"Predictors held back as protocol-dependent: "
          f"{int((man.is_predictor & ~man.safe_across_protocols).sum())}")

    print("\nLabel distribution:")
    print(pd.crosstab(df["diagnosis"], df["Split"]).to_string())
    print("\nTranscription protocol x diagnosis "
          "(the confound -- see docs/3_confound_report.md):")
    print(pd.crosstab(df["diagnosis"], df["annotation_protocol"]).to_string())

    summary = {
        "participants": int(len(df)),
        "columns": int(df.shape[1]),
        "predictors_total": int(man.is_predictor.sum()),
        "predictors_usable_by_default": int(man.usable_default.sum()),
        "predictors_protocol_dependent":
            int((man.is_predictor & ~man.safe_across_protocols).sum()),
        "predictors_measured_protocol_sensitive":
            int(man.measured_protocol_sensitive.sum()),
        "acoustic_branch_present": bool(not adf.empty),
        "flagged_participants": int(len(flags)),
        "label_counts": df["diagnosis"].value_counts().to_dict(),
        "split_counts": df["Split"].value_counts().to_dict(),
        "protocol_counts": df["annotation_protocol"].value_counts().to_dict(),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
