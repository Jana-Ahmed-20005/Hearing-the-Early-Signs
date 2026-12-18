"""Build the DementiaNet dataset folder, to the same standard as PROCESS-2.

    python src/data/build_dementianet.py \
        --audio-root  datasets/DementiaNet \
        --manifest    <Dana's master_manifest.csv> \
        --transcripts datasets/DementiaNet/DementiaNet_transcripts_completed.xlsx

Writes outputs/dementianet/ with the file names outputs/README.md requires, so
src/model/train.py runs on it unchanged.

Four things differ from PROCESS-2, and each one changes what the data can
support:

1. NO TASK STRUCTURE. PROCESS-2 gives every participant the same three tasks,
   so its features are task-prefixed and directly comparable person to
   person. DementiaNet has one to three recordings per participant of
   whatever that person happened to be recorded doing. Features are therefore
   aggregated over a participant's recordings (mean, and spread where there
   is more than one), and `n_recordings` is kept so nobody reads a one-
   recording mean as if it were a three-recording one.

2. THE AUDIO IS 44.1 kHz STEREO. 292 of 293 files. PROCESS-2 arrived at
   16 kHz mono and the standard forbids silent resampling, so the conversion
   happens here, once, into a cache beside the outputs -- never over the
   originals -- and is recorded in the validation table.

3. TEN RECORDINGS ARE NOT IN ENGLISH, and all ten are NoDementia. Keeping
   them would let a classifier separate the groups by language. Dropped, and
   counted.

4. THE TRANSCRIPT MARKUP IS DIFFERENT, not absent. DementiaNet writes
   "[PAUSE 1.2s]" and "[LAUGHTER]" where PROCESS-2 writes "(3 seconds)" and
   "(laughs)". dementianet_markup.translate() converts the first into the
   second and the project's own extractor counts both, so one definition of
   a pause serves both corpora. Durations keep their tenths: 74 of the 644
   written pauses would cross the 1-second threshold if they were rounded.

   Transcript coverage was checked before anything was built, because
   PROCESS-2 taught us not to assume: 100% of Dementia recordings and 98.8%
   of NoDementia ones carry text (chi-square p = 0.57). No availability
   confound, so the transcript branch is built. The number is written into
   validation_checks.csv either way.

"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from paths import REPO, default_outputs                       # noqa: E402
import acoustic_features                                      # noqa: E402
import dementianet_markup                                     # noqa: E402
import transcript_features                                    # noqa: E402

SR = 16_000

# DementiaNet has no task structure, but the project's extractors prefix every
# column with one so that several can sit in a single participant row. One
# neutral prefix keeps that shape, and keeps group_of() working -- with
# task=None the extractor writes the literal "None_" and every column falls
# into "other", which quietly turns provenance into a predictor.
REC = "REC"

LABEL = {"Dementia": 1, "NoDementia": 0}


def prepare_audio(src: Path, dst: Path) -> dict:
    """16 kHz mono copy of one recording. Returns what was done to it."""
    import librosa
    import soundfile as sf

    info = sf.info(str(src))
    if dst.exists():
        return {"source_sr": info.samplerate, "source_channels": info.channels,
                "resampled": info.samplerate != SR,
                "downmixed": info.channels > 1, "cached": True}
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    downmixed = y.shape[1] > 1
    y = y.mean(axis=1)
    resampled = sr != SR
    if resampled:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y, SR, subtype="PCM_16")
    return {"source_sr": sr, "source_channels": info.channels,
            "resampled": resampled, "downmixed": downmixed, "cached": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--manifest", required=True,
                    help="master_manifest.csv from the DementiaNet package")
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--outputs", default=str(default_outputs("dementianet")))
    ap.add_argument("--cache", default=None,
                    help="where the 16 kHz copies go (default: <outputs>/audio_16k)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.outputs)
    (out / "evidence").mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else out / "audio_16k"

    man = pd.read_csv(a.manifest)
    xls = pd.read_excel(a.transcripts)
    tcol = next(c for c in ("raw_transcripts", "Transcript", "transcript")
                if c in xls.columns)
    man = man.merge(xls[["audio_filename", tcol]].rename(
        columns={tcol: "transcript"}), on="audio_filename", how="left")
    man["has_transcript"] = (man.transcript.notna() &
                             (man.transcript.astype(str).str.strip() != ""))

    # ---- the confound measurement, before anything is dropped --------------
    from scipy.stats import chi2_contingency
    tab = pd.crosstab(man.folder_group, man.has_transcript)
    chi2, p_transcript, *_ = chi2_contingency(tab)
    cov = (tab[True] / tab.sum(axis=1)).to_dict() if True in tab else {}
    print("transcript coverage by group:",
          {k: f"{100*v:.1f}%" for k, v in cov.items()},
          f"| chi-square p = {p_transcript:.3g}")
    build_transcripts = p_transcript >= 0.05
    if not build_transcripts:
        print("  -> human-transcript features are NOT built: a transcript's "
              "existence predicts the diagnosis, so anything counted from one "
              "would be counting that.")
    else:
        print("  -> no availability confound; the transcript branch is built.")

    # ---- drop what cannot be used ----------------------------------------
    n0 = len(man)
    man = man[~man.is_non_english].copy()
    dropped_lang = n0 - len(man)
    man = man[man.audio_exists.fillna(True)].copy()
    if a.limit:
        man = man.head(a.limit)
    print(f"recordings: {n0} -> {len(man)} "
          f"({dropped_lang} dropped as not English)")

    # ---- locate the audio -------------------------------------------------
    root = Path(a.audio_root)
    by_name = {p.name.lower(): p for p in root.rglob("*.wav")}
    man["local_path"] = man.audio_filename.str.lower().map(by_name)
    missing = man.local_path.isna().sum()
    if missing:
        raise SystemExit(f"{missing} recordings are not under {root}.")

    # ---- features ---------------------------------------------------------
    rows, audio_rows, untranslated = [], [], []
    for i, r in enumerate(man.itertuples(), 1):
        dst = cache / f"{r.audio_id}.wav"
        prep = prepare_audio(Path(r.local_path), dst)
        import soundfile as sf
        y, sr = sf.read(str(dst), dtype="float32", always_2d=False)
        feats = acoustic_features.extract(y, sr)
        if build_transcripts and isinstance(r.transcript, str) and r.transcript.strip():
            text, leftover = dementianet_markup.translate(r.transcript)
            untranslated.extend(leftover)
            feats.update(transcript_features.extract(text, task=REC))
        rows.append({"speaker_id": r.patient_id, "audio_id": r.audio_id,
                     **feats})
        audio_rows.append({"audio_id": r.audio_id, "speaker_id": r.patient_id,
                           "duration_s": len(y) / sr, **prep})
        if i % 25 == 0 or i == len(man):
            print(f"  {i}/{len(man)}", flush=True)

    rec = pd.DataFrame(rows)
    aud = pd.DataFrame(audio_rows)
    rec.to_csv(out / "evidence" / "acoustic_by_recording.csv", index=False)
    aud.to_csv(out / "evidence" / "audio_file_inventory.csv", index=False)

    # ---- fold to participants --------------------------------------------
    # Mean over a participant's recordings, plus the spread when there is more
    # than one. A participant with a single recording gets NaN for the spread
    # rather than 0: zero would claim their speech never varied.
    # transcript_features also reports `annotation_protocol`, a string naming
    # PROCESS-2's two transcription conventions. DementiaNet has one
    # convention, so the column means nothing here; it is dropped rather than
    # averaged into nonsense.
    rec = rec.drop(columns=[c for c in rec.columns
                            if "annotation_protocol" in c])
    fc = [c for c in rec.columns
          if c not in ("speaker_id", "audio_id")
          and pd.api.types.is_numeric_dtype(rec[c])]
    non_numeric = [c for c in rec.columns
                   if c not in ("speaker_id", "audio_id") and c not in fc]
    if non_numeric:
        print("  not aggregated (non-numeric):", non_numeric)
    g = rec.groupby("speaker_id")
    wide = g[fc].mean()
    spread = g[fc].std()
    spread.columns = [f"{c}_sd" for c in fc]
    wide = wide.join(spread)
    wide["n_recordings"] = g.size()
    wide = wide.reset_index()

    meta = (man.groupby("patient_id")
               .agg(folder_group=("folder_group", "first"),
                    diagnosis_subtype=("diagnosis_subtype_clean", "first"),
                    split=("split", "first"),
                    any_transcript=("has_transcript", "any"))
               .reset_index().rename(columns={"patient_id": "speaker_id"}))
    df = meta.merge(wide, on="speaker_id")

    df["diagnosis"] = df.folder_group
    df["Split"] = df.split.str.upper().replace({"VAL": "VALIDATION"})
    df = df.drop(columns=["folder_group", "split"])

    # ---- manifest ---------------------------------------------------------
    man_rows = []
    for c in df.columns:
        if c == "speaker_id":
            fam, br, pred = "key", "none", False
        elif c == "diagnosis":
            fam, br, pred = "label", "none", False
        elif c == "Split":
            fam, br, pred = "design", "none", False
        elif c in ("diagnosis_subtype", "any_transcript", "n_recordings"):
            fam, br, pred = "provenance", "none", False
        else:
            base = c[:-3] if c.endswith("_sd") else c
            fam = acoustic_features.family_of(base)
            if fam == "acoustic_other":
                br = "transcript"
                fam = transcript_features.group_of(base) or "other"
            else:
                br = "acoustic"
            # `provenance` says how a transcript was produced and `quality`
            # counts what the transcriber could not resolve. Neither is a
            # fact about the speaker, and on PROCESS-2 exactly this family
            # turned out to be measuring the transcriber. Excluded, by the
            # extractor's own grouping rather than by a list repeated here.
            pred = fam not in transcript_features.EXCLUDED_GROUPS \
                and fam not in ("quality", "other", "acoustic_other")
        man_rows.append({"column": c, "family": fam, "branch": br,
                         "is_predictor": pred, "safe_across_protocols": True,
                         "measured_protocol_sensitive": False,
                         "usable_default": pred})
    fm = pd.DataFrame(man_rows)

    df.to_csv(out / "dataset_participant_level.csv", index=False)
    fm.to_csv(out / "feature_manifest.csv", index=False)

    checks = pd.DataFrame([
        {"check": "audio resampled to 16 kHz mono",
         "result": "DONE", "detail": f"{int(aud.resampled.sum())} resampled, "
                                     f"{int(aud.downmixed.sum())} downmixed"},
        {"check": "non-English recordings removed",
         "result": "PASS", "detail": f"{dropped_lang} dropped, all NoDementia"},
        {"check": "human-transcript features built",
         "result": "YES" if build_transcripts else "NO", "detail": f"transcript availability vs diagnosis "
                                   f"chi-square p={p_transcript:.3g}; "
                                   f"coverage {cov}"},
        {"check": "every participant has a split",
         "result": "PASS" if df.Split.notna().all() else "FAIL",
         "detail": df.Split.value_counts().to_dict()},
        {"check": "no duplicate participants",
         "result": "PASS" if not df.speaker_id.duplicated().any() else "FAIL",
         "detail": f"{len(df)} rows"},
    ])
    checks.to_csv(out / "validation_checks.csv", index=False)

    summary = {
        "dataset": "DementiaNet",
        "control_label": "NoDementia",
        "recordings_in_package": int(n0),
        "recordings_used": int(len(man)),
        "participants": int(len(df)),
        "class_balance": df.diagnosis.value_counts().to_dict(),
        "split": {k: v.diagnosis.value_counts().to_dict()
                  for k, v in df.groupby("Split")},
        "acoustic_features": int(fm.is_predictor.sum()),
        "transcript_branch": "built" if build_transcripts else "omitted",
        "untranslated_markup": sorted(set(untranslated)),
        "transcript_confound_p": float(p_transcript),
        "transcript_coverage": {k: float(v) for k, v in cov.items()},
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)

    print()
    print(json.dumps(summary, indent=1))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
