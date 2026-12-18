"""Train the fusion classifiers and freeze everything the container needs.

Run once, on a machine with the corpus outputs. The container never trains:
it loads what this writes and evaluates it.

Design choices that matter, and the reasons:

* The split is the corpus's own TRAIN/TEST. TEST holds 10 Dementia
  participants. Ten. Any per-class number from it is unstable, which is why
  the binary task (HC vs impaired) is reported as the primary result and the
  three-class task as secondary.
* Model selection uses 5-fold stratified CV **on TRAIN only**, including the
  regularisation strength C: it is searched, never hand-picked, because a C
  chosen by looking at TEST would make the TEST number meaningless. TEST is
  touched once, at the end, by the already-chosen model.
* Every branch is scaled and imputed inside the pipeline, so the fold's
  statistics come from the fold's training part and never leak.
* Branch scores come first, fusion second. A fusion that cannot beat its own
  best branch is not fusion, and the table should show that plainly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import branches as B                                        # noqa: E402

SEED = 20261218
ROOT = Path(__file__).resolve().parents[2]

#: The dataset whose models are the graded submission. Only that one writes
#: into docker/artifacts; every other dataset writes beside its own outputs.
#: Without this, training a second corpus silently replaced the models the
#: container ships.
SUBMISSION_DATASET = "process2"


def artifacts_for(dataset):
    return (ROOT / "docker" / "artifacts" if dataset == SUBMISSION_DATASET
            else ROOT / "outputs" / dataset / "model")


def make_pipe(n_features: int, wide: bool) -> Pipeline:
    # A 768-dim embedding on 320 training participants is far more columns
    # than rows. PCA first, so the classifier sees components estimated from
    # the training fold rather than one weight per raw dimension.
    steps = [("impute", SimpleImputer(strategy="median")),
             ("scale", StandardScaler())]
    if wide:
        steps.append(("pca", PCA(n_components=min(32, n_features - 1),
                                 random_state=SEED)))
    steps.append(("clf", LogisticRegression(max_iter=5000,
                                            class_weight="balanced",
                                            random_state=SEED)))
    return Pipeline(steps)


# 320 training participants against hundreds of columns: the useful range of C
# is low and the best value differs by branch, so it is searched rather than
# assumed. Searched on TRAIN folds only.
C_GRID = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0]}


def tune(pipe, X, y, seed=None):
    gs = GridSearchCV(pipe, C_GRID, scoring="f1_macro",
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                      n_jobs=-1)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_["clf__C"], gs.best_score_


def evaluate(tab, cols, y_col, name, wide):
    tr, te = tab.Split == "TRAIN", tab.Split == "TEST"
    Xtr, ytr = tab.loc[tr, cols], tab.loc[tr, y_col]
    Xte, yte = tab.loc[te, cols], tab.loc[te, y_col]
    pipe, best_c, best_cv = tune(make_pipe(len(cols), wide), Xtr, ytr)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_f1 = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="f1_macro")
    pred = pipe.predict(Xte)
    row = {"branch": name, "n_features": len(cols), "C": best_c,
           "cv_macro_f1_mean": float(cv_f1.mean()),
           "cv_macro_f1_std": float(cv_f1.std()),
           "test_macro_f1": float(f1_score(yte, pred, average="macro")),
           "test_accuracy": float(accuracy_score(yte, pred))}
    if ytr.nunique() == 2:
        proba = pipe.predict_proba(Xte)[:, 1]
        row["test_auc"] = float(roc_auc_score(yte, proba))
    return row, pipe, pred, yte


def main():
    # Which corpus to train on. Pass another folder under outputs/ to train
    # the same six branches on a second dataset -- see outputs/README.md.
    name = sys.argv[1] if len(sys.argv) > 1 else SUBMISSION_DATASET
    OUTS = ROOT / "outputs" / name
    OUT = artifacts_for(name)
    print(f"dataset: {name}  ->  {OUT}")

    def table(name):
        # The big tables are stored gzipped in this repository and written
        # plain by the notebooks. Take whichever is there rather than making
        # anyone rename a file; pandas reads both.
        #
        # Returning None for a missing one is deliberate: a dataset that has
        # not had the GPU notebooks run on it yet still has an acoustic and a
        # transcript branch worth scoring. branches.load() names what it
        # skipped, so a missing input is reported rather than assumed.
        for p in (OUTS / (name + ".gz"), OUTS / name):
            if p.exists():
                return p
        return None

    tab, br, _, dropped = B.load(
        OUTS,
        table("ctc_timing_by_recording.csv"),
        table("wavlm_embeddings_by_recording.csv"),
        table("asr_features_participant_level.csv"),
        table("text_embeddings_participant_level.csv"),
    )
    # Which label means "not impaired" is a property of the corpus, not
    # something to guess: PROCESS-2 says HC, DementiaNet says NoDementia, and
    # guessing wrong makes every participant positive and every fit fail.
    summary = OUTS / "summary.json"
    control = "HC"
    if summary.exists():
        control = json.load(open(summary)).get("control_label", control)
    if control not in set(tab.diagnosis):
        raise SystemExit(
            f"control label {control!r} is not among the diagnoses "
            f"{sorted(set(tab.diagnosis))}. Set \"control_label\" in "
            f"{summary}.")
    print(f"control label: {control}")
    tab["impaired"] = (tab.diagnosis != control).astype(int)
    print(f"participants {len(tab)}   TRAIN {(tab.Split=='TRAIN').sum()}"
          f"   TEST {(tab.Split=='TEST').sum()}")
    for k, v in br.items():
        print(f"  {k:12s} {len(v):5d} features")
    if dropped:
        print("\ndropped as protocol-sensitive (measured on TRAIN only):")
        for k, v in dropped.items():
            print(f"  {k:12s} {len(v):4d}  e.g. {', '.join(v[:3])}")

    WIDE = {"wavlm", "text"}
    OUT.mkdir(parents=True, exist_ok=True)
    results, models = [], {}

    tasks = [("binary", "impaired")]
    if tab.diagnosis.nunique() > 2:
        tasks.append(("three_class", "diagnosis"))
    else:
        print(f"only {tab.diagnosis.nunique()} diagnoses "
              f"({sorted(set(tab.diagnosis))}): the multi-class task is the "
              "binary one, so it is not run twice.")

    for task, y_col in tasks:
        for name, cols in br.items():
            if not cols:
                continue
            row, pipe, _, _ = evaluate(tab, cols, y_col, name, name in WIDE)
            row["task"] = task
            results.append(row)
            models[f"{task}__{name}"] = pipe
            print(f"  [{task}] {name:12s} cv {row['cv_macro_f1_mean']:.3f}"
                  f"  test {row['test_macro_f1']:.3f}")

        # Fusion. Each branch keeps its own preprocessing, which is what
        # ColumnTransformer is for: scaling 768 embedding dimensions and 9
        # pause counts with one shared scaler would let the embedding dominate.
        parts = []
        for name, cols in br.items():
            if not cols:
                continue
            steps = [("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())]
            if name in WIDE:
                steps.append(("pca", PCA(n_components=min(32, len(cols) - 1),
                                         random_state=SEED)))
            parts.append((name, Pipeline(steps), cols))
        fus = Pipeline([("branches", ColumnTransformer(parts)),
                        ("clf", LogisticRegression(max_iter=5000,
                                                   class_weight="balanced",
                                                   random_state=SEED))])
        allc = [c for cols in br.values() for c in cols]
        tr, te = tab.Split == "TRAIN", tab.Split == "TEST"
        fus, best_c, _ = tune(fus, tab.loc[tr, allc], tab.loc[tr, y_col])
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        cvf = cross_val_score(fus, tab.loc[tr, allc], tab.loc[tr, y_col],
                              cv=cv, scoring="f1_macro")
        pred = fus.predict(tab.loc[te, allc])
        yte = tab.loc[te, y_col]
        row = {"task": task, "branch": "FUSION", "n_features": len(allc),
               "C": best_c,
               "cv_macro_f1_mean": float(cvf.mean()),
               "cv_macro_f1_std": float(cvf.std()),
               "test_macro_f1": float(f1_score(yte, pred, average="macro")),
               "test_accuracy": float(accuracy_score(yte, pred))}
        if yte.nunique() == 2:
            row["test_auc"] = float(
                roc_auc_score(yte, fus.predict_proba(tab.loc[te, allc])[:, 1]))
        results.append(row)
        models[f"{task}__FUSION"] = fus
        print(f"  [{task}] {'FUSION':12s} cv {row['cv_macro_f1_mean']:.3f}"
              f"  test {row['test_macro_f1']:.3f}")

        # The per-task reports and predictions are NOT written here. run.py
        # regenerates them into /out on every run; a second copy baked into
        # the image is a copy that can fall out of step with the models.
        print(classification_report(yte, pred, zero_division=0))
        print(confusion_matrix(yte, pred))

    res = pd.DataFrame(results)
    res.to_csv(OUT / "branch_results.csv", index=False)
    joblib.dump(models, OUT / "models.joblib", compress=3)

    # The container must score the very same participants. Ship the feature
    # table rather than recomputing it from audio, which needs a GPU.
    keep = ["speaker_id", "diagnosis", "Split", "impaired"] + \
           [c for cols in br.values() for c in cols]
    tab[keep].to_csv(OUT / "features.csv.gz", index=False, compression="gzip")
    json.dump({"branches": {k: v for k, v in br.items()}, "seed": SEED,
               "dropped_protocol_sensitive": dropped},
              open(OUT / "branches.json", "w"), indent=1)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
