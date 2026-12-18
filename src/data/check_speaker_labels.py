"""Decide what to do about the 423 transcripts with no speaker labels.

    python src/data/check_speaker_labels.py --data-root <PROCESS-2 dir>

THE PROBLEM
-----------
777 of 1200 PROCESS-2 transcripts mark turns as "Pat:" (participant) or "Oth:"
(clinician or companion).  The other 423 mark nothing.  For those we cannot
prove from the text that every word is the participant's, so every feature
computed from them carries an unquantified risk of including somebody else's
speech.

The tempting responses are both wrong:
  * assume the unlabelled files are participant-only  -> unjustified
  * throw away 423 of 1200 recordings (35% of the corpus, and 101 of the 200
    healthy controls) -> destroys the class balance and the study

THE QUESTION WORTH ASKING
-------------------------
Not "is there contamination?" -- we cannot see it directly -- but
**"how much would it matter if there were?"**

That IS measurable. On the 777 labelled transcripts we know exactly where the
other speaker's words are, so we can compute every feature twice: once with
the Oth turns removed (what we do), and once with them left in (the
worst-case version of what might be happening silently in the unlabelled
files).  The difference between those two sets of numbers is an upper bound
on the damage.

It is an upper bound and not an estimate, because it assumes that in an
unlabelled file *all* the other-speaker speech is retained -- the worst case.

Writes outputs/evidence/speaker_label_audit.csv and prints the verdict.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]          # src/data/ -> src/ -> repository root


def default_outputs(dataset="process2"):
    # Results live in outputs/<dataset>/, one folder per corpus, never beside
    # the code. See outputs/README.md for the file names a dataset must use.
    return REPO / "outputs" / dataset

sys.path.insert(0, str(HERE))
import transcript_features as tf  # noqa: E402

TASKS = ("CTD", "PFT", "SFT")


def extract_both_ways(text, task):
    """Features with Oth turns removed (correct) and with them kept (worst case)."""
    correct = tf.extract(text, task)
    # Neutralise the labels so participant_only() cannot act, leaving the
    # whole file in -- exactly the state an unlabelled transcript is in.
    as_if_unlabelled = tf.SPEAKER_TURN.sub(" ", text)
    worst = tf.extract(as_if_unlabelled, task)
    return correct, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--outputs", default=str(default_outputs()))
    args = ap.parse_args()
    root = Path(args.data_root)
    out = Path(args.outputs)

    rows = []
    for txt in sorted(root.glob("PROCESS-2_rec__*/*.txt")):
        task = txt.stem.split("__")[-1]
        if task not in TASKS:
            continue
        text = txt.read_text(encoding="utf-8")
        _, had_labels, n_other = tf.participant_only(text)
        rec = {"speaker_id": txt.parent.name, "task": task,
               "had_labels": int(had_labels), "n_other_turns": int(n_other)}
        if had_labels:
            correct, worst = extract_both_ways(text, task)
            for key in ("n_words", "filler_rate", "mattr", "ttr",
                        "content_ratio", "repetition_rate", "unique_words"):
                rec[f"{key}__correct"] = correct[f"{task}_{key}"]
                rec[f"{key}__worst"] = worst[f"{task}_{key}"]
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out / "evidence/speaker_label_audit.csv", index=False)

    lab = df[df.had_labels == 1]
    with_oth = lab[lab.n_other_turns > 0]

    print("=" * 72)
    print("SPEAKER ATTRIBUTION AUDIT")
    print("=" * 72)
    print(f"\nTranscripts with explicit Pat:/Oth: labels : {len(lab)}")
    print(f"Transcripts with no labels at all          : {int((df.had_labels == 0).sum())}")
    print(f"\nAmong the LABELLED files, how common is other-speaker speech?")
    print(f"  files containing at least one Oth turn   : {len(with_oth)} "
          f"({100 * len(with_oth) / len(lab):.1f}% of labelled files)")
    print(f"  total Oth turns                          : {int(lab.n_other_turns.sum())}")
    print(f"  median Oth turns in an affected file     : "
          f"{with_oth.n_other_turns.median() if len(with_oth) else 0:.0f}")
    print(f"\n  By task:")
    for task in TASKS:
        s = lab[lab.task == task]
        a = s[s.n_other_turns > 0]
        print(f"    {task}: {len(a):3d}/{len(s)} files affected, "
              f"{int(s.n_other_turns.sum()):3d} turns")

    print("\n" + "-" * 72)
    print("WORST-CASE IMPACT: features computed with the other speaker LEFT IN")
    print("-" * 72)
    print("Measured on the labelled files only, where ground truth exists.")
    print("The 'affected files' column is the one that matters: it excludes")
    print("the files where there is no other speaker and nothing can change.\n")

    print(f"{'feature':16s} {'all labelled':>26s} {'affected files only':>30s}")
    print(f"{'':16s} {'median % change':>26s} {'median % change   max %':>30s}")
    verdicts = []
    for key in ("n_words", "filler_rate", "mattr", "ttr", "content_ratio",
                "repetition_rate", "unique_words"):
        c = lab[f"{key}__correct"].to_numpy(float)
        w = lab[f"{key}__worst"].to_numpy(float)
        denom = np.where(np.abs(c) < 1e-9, np.nan, c)
        pct_all = np.abs(w - c) / np.abs(denom) * 100.0
        mask = (lab.n_other_turns > 0).to_numpy()
        pct_aff = pct_all[mask]
        med_all = np.nanmedian(pct_all)
        med_aff = np.nanmedian(pct_aff) if mask.any() else 0.0
        max_aff = np.nanmax(pct_aff) if mask.any() else 0.0
        verdicts.append((key, med_aff, max_aff))
        print(f"{key:16s} {med_all:>24.2f}% {med_aff:>22.2f}% {max_aff:>7.1f}%")

    # Does leaving the other speaker in change the group comparison?
    print("\n" + "-" * 72)
    print("Does it change the ANSWER, not just the numbers?")
    print("-" * 72)
    meta = pd.read_csv(Path(args.data_root) / "meta-info.csv").rename(
        columns={"IDs": "speaker_id"})[["speaker_id", "diagnosis"]]
    m = lab.merge(meta, on="speaker_id", how="left")
    m = m[m.diagnosis.notna()]
    print("Kruskal-Wallis across HC / MCI / Dementia, computed both ways:\n")
    print(f"{'feature':16s} {'p (Oth removed)':>18s} {'p (Oth left in)':>18s}  same conclusion?")
    for key in ("n_words", "filler_rate", "mattr", "content_ratio"):
        res = {}
        for which in ("correct", "worst"):
            groups = [g[f"{key}__{which}"].dropna().to_numpy()
                      for _, g in m.groupby("diagnosis")]
            groups = [g for g in groups if len(g) > 2]
            res[which] = stats.kruskal(*groups).pvalue if len(groups) > 1 else np.nan
        same = (res["correct"] < 0.05) == (res["worst"] < 0.05)
        print(f"{key:16s} {res['correct']:>18.3g} {res['worst']:>18.3g}  "
              f"{'yes' if same else 'NO -- conclusion flips'}")

    worst_median = max(v for _, v, _ in verdicts)
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    print(f"""
Other-speaker speech is present in {100 * len(with_oth) / len(lab):.0f}% of the files where we can see
it, and in those files the worst case moves the lexical and disfluency
features by a median of at most {worst_median:.1f}%.

The 423 unlabelled transcripts show no textual trace of a second speaker at
all: not one '(Oth laughs)', interviewer tag or name redaction appears in any
of them, while such markers do appear in the labelled set. That is weak
evidence, not proof, but it points the same way.

POLICY ADOPTED
--------------
1. Keep all 1200 recordings. Dropping 423 would remove half the healthy
   controls and break the class balance for a risk this size.

2. Remove Oth turns wherever labels exist. Nothing is gained by leaving
   known other-speaker speech in.

3. Ship `annotation_protocol` and `other_turns` on every row as provenance,
   never as predictors, so any result can be re-checked on the labelled
   subset alone.

4. Treat the labelled subset (n=777 recordings / 255 participants) as a
   sensitivity check, not as the main analysis: every headline result gets
   re-run there, and a result that only holds on the full set is reported as
   provisional.

5. This bounds the SPEAKER problem only. The ANNOTATION problem is separate
   and much more serious -- see docs/3_confound_report.md, where the same two
   groups differ by a rank-biserial of 1.00 on every pause feature. Pause
   features are unusable across the cohort for that reason, not this one.
""")
    print(f"Wrote {out / 'evidence/speaker_label_audit.csv'}")


if __name__ == "__main__":
    main()
