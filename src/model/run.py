"""Container entrypoint: load the frozen models, evaluate, write /out.

Nothing is trained here. The grading machine has four cores, eight gigabytes
and no GPU, so every model and every feature was computed in advance by
train.py and baked into the image; this script loads them and scores the
held-out participants.

Input: /data is read if it holds the corpus, but is NOT required. The
PROCESS-2 corpus is under a Data Use Agreement that forbids redistributing
audio or transcripts, so the image carries features, not recordings, and the
evaluation runs whether or not /data has anything in it. An empty /data is
reported and the run continues.

Output: everything lands in /out.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402

from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, learning_curve

# Inside the image this file is /app/src/run.py, so APP is /app and the
# artifacts sit beside it. In the repository it is src/model/run.py, so APP
# is src/ and the same artifacts live at docker/artifacts. One lookup covers
# both, and it fails loudly rather than loading nothing.
APP = Path(__file__).resolve().parent.parent
_CANDIDATES = (APP / "artifacts", APP.parent / "docker" / "artifacts")
try:
    ART = next(d for d in _CANDIDATES if (d / "models.joblib").exists())
except StopIteration:
    raise SystemExit(
        "models.joblib not found. Looked in:\n  "
        + "\n  ".join(str(d) for d in _CANDIDATES)
        + "\nRun src/model/train.py first, or rebuild the image.")
DATA = Path(os.environ.get("DATA_DIR", "/data"))
SEED = 20261218


def say(*a):
    print(*a, flush=True)


def pick_out() -> Path:
    # Two sets of submission instructions, two ways this gets started:
    #
    #   docker run ... -v out:/out ...        /out is mounted and writable
    #   docker run --rm <image>               nothing is mounted at all
    #
    # /out is created in the Dockerfile and owned by the runner user, so the
    # second form works too. If something still makes /out unwritable, fall
    # back to /tmp/out rather than dying: every number is on stdout as well,
    # so a run that cannot write files is degraded, not lost.
    for cand in (Path(os.environ.get("OUT_DIR", "/out")), Path("/tmp/out")):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return cand
        except OSError:
            continue
    return Path("/tmp")


OUT = pick_out()


def check_data():
    # Tolerating an empty /data is a submission requirement. It is also the
    # honest state of affairs here: the graders may not hold the corpus, and
    # we may not ship it to them.
    if not DATA.exists():
        return "/data is not mounted"
    wavs = list(DATA.rglob("*.wav"))[:1]
    if not wavs:
        return "/data is empty or holds no .wav"
    return f"/data holds audio ({len(list(DATA.rglob('*.wav')))} wav files)"


def plot_confusion(cm, labels, path, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    t0 = time.time()
    (OUT / "figures").mkdir(exist_ok=True)

    say("=" * 70)
    say("Hearing the Early Signs")
    say("Disfluency-faithful speech recognition for early Alzheimer's detection")
    say("=" * 70)
    say(f"python {platform.python_version()}  |  {platform.machine()}")
    say(f"data   : {check_data()}")
    say(f"output : {OUT}")
    say("")

    # Stored gzipped: 27 MB of CSV is 12 MB compressed, and pandas reads
    # it without anyone having to unpack it first.
    feats = pd.read_csv(ART / "features.csv.gz")
    models = joblib.load(ART / "models.joblib")
    branches = json.load(open(ART / "branches.json"))["branches"]
    res = pd.read_csv(ART / "branch_results.csv")

    te = feats.Split == "TEST"
    tr = feats.Split == "TRAIN"
    say(f"participants {len(feats)}   TRAIN {tr.sum()}   TEST {te.sum()}")
    say(f"features     {sum(len(v) for v in branches.values())} "
        f"across {len(branches)} branches")
    for k, v in branches.items():
        say(f"   {k:11s} {len(v):5d}")
    say("")

    summary = {"seed": SEED, "n_participants": int(len(feats)),
               "n_test": int(te.sum()), "branches": {k: len(v) for k, v
                                                     in branches.items()},
               "tasks": {}}

    for task, y_col in (("binary", "impaired"), ("three_class", "diagnosis")):
        say("-" * 70)
        say(f"TASK: {task}" + ("   (HC vs MCI+Dementia)" if task == "binary"
                               else "   (HC / MCI / Dementia)"))
        say("-" * 70)
        yte = feats.loc[te, y_col]
        rows = []
        for name in list(branches) + ["FUSION"]:
            key = f"{task}__{name}"
            if key not in models:
                continue
            cols = ([c for v in branches.values() for c in v]
                    if name == "FUSION" else branches[name])
            pred = models[key].predict(feats.loc[te, cols])
            r = {"branch": name,
                 "macro_f1": f1_score(yte, pred, average="macro"),
                 "accuracy": accuracy_score(yte, pred)}
            if yte.nunique() == 2:
                p = models[key].predict_proba(feats.loc[te, cols])[:, 1]
                r["auc"] = roc_auc_score(yte, p)
            cvr = res[(res.task == task) & (res.branch == name)]
            r["cv_macro_f1"] = float(cvr.cv_macro_f1_mean.iloc[0]) if len(cvr) else np.nan
            r["cv_sd"] = float(cvr.cv_macro_f1_std.iloc[0]) if len(cvr) else np.nan
            rows.append(r)
        t = pd.DataFrame(rows).set_index("branch")
        say(t.round(3).to_string())

        # Say plainly how far apart these numbers really are. 320 training
        # participants over 5 folds leaves a fold-to-fold spread wider than
        # the gaps between most branches, so a branch that leads by 0.01 is
        # not ahead of anything.
        spread = t.cv_sd.max()
        lead = t.cv_macro_f1.max() - t.cv_macro_f1.sort_values().iloc[-2]
        say(f"\nbest branch leads the next by {lead:.3f} macro F1;"
            f" the widest fold-to-fold spread is {spread:.3f}.")
        if lead < spread:
            say("  The lead is smaller than the spread: on this much data"
                " these branches are not separable. Read the table as a"
                " group, not a ranking.")
        say("")

        # The headline model is the one CV picked on TRAIN, not the one that
        # happens to win on TEST. With 80 test participants (10 of them
        # Dementia) the TEST column moves by several points on noise alone,
        # so letting it choose would be choosing noise.
        best = t.cv_macro_f1.idxmax()
        say(f"model selected by TRAIN cross-validation: {best}")
        cols = ([c for v in branches.values() for c in v]
                if best == "FUSION" else branches[best])
        pred = models[f"{task}__{best}"].predict(feats.loc[te, cols])
        rep = classification_report(yte, pred, zero_division=0)
        say(rep)
        labels = sorted(yte.unique().astype(str))
        cm = confusion_matrix(yte, pred)
        say("confusion matrix (rows = truth)")
        say(str(cm))
        say("")

        plot_confusion(cm, labels, OUT / "figures" / f"confusion_{task}.png",
                       f"{task}: {best}")

        # Branch comparison figure: CV beside TEST, so the gap between them
        # is visible rather than buried in a table.
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        x = np.arange(len(t))
        ax.bar(x - 0.2, t.cv_macro_f1, 0.4, label="CV on TRAIN")
        ax.bar(x + 0.2, t.macro_f1, 0.4, label="TEST")
        ax.set_xticks(x, t.index, rotation=25, ha="right")
        ax.set_ylabel("macro F1")
        ax.set_title(f"{task}: every branch, cross-validated and held out",
                     fontsize=10)
        ax.axhline(1 / yte.nunique(), ls=":", c="grey", lw=1)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "figures" / f"branches_{task}.png", dpi=140)
        plt.close(fig)

        if yte.nunique() == 2:
            proba = models[f"{task}__{best}"].predict_proba(
                feats.loc[te, cols])[:, 1]
            fpr, tpr, _ = roc_curve(yte, proba)
            fig, ax = plt.subplots(figsize=(4, 3.8))
            ax.plot(fpr, tpr, lw=2,
                    label=f"AUC {roc_auc_score(yte, proba):.3f}")
            ax.plot([0, 1], [0, 1], ls=":", c="grey")
            ax.set_xlabel("false positive rate")
            ax.set_ylabel("true positive rate")
            ax.set_title("HC vs impaired, held-out", fontsize=10)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(OUT / "figures" / "roc_binary.png", dpi=140)
            plt.close(fig)

            # Training curve: how the score moves as training data grows.
            # A curve still climbing at 320 says the ceiling here is the
            # number of participants, not the model.
            sizes, trs, vas = learning_curve(
                models[f"{task}__{best}"], feats.loc[tr, cols],
                feats.loc[tr, y_col], cv=StratifiedKFold(
                    5, shuffle=True, random_state=SEED),
                train_sizes=np.linspace(0.2, 1.0, 5),
                scoring="f1_macro", n_jobs=1)
            fig, ax = plt.subplots(figsize=(4.6, 3.4))
            ax.plot(sizes, trs.mean(1), "o-", label="train")
            ax.plot(sizes, vas.mean(1), "s-", label="validation")
            ax.fill_between(sizes, vas.mean(1) - vas.std(1),
                            vas.mean(1) + vas.std(1), alpha=.2)
            ax.set_xlabel("training participants")
            ax.set_ylabel("macro F1")
            ax.set_title("Training curve, binary task", fontsize=10)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(OUT / "figures" / "training_curve.png", dpi=140)
            plt.close(fig)

        # Error analysis: who was got wrong, and is it one group.
        err = feats.loc[te, ["speaker_id", "diagnosis"]].copy()
        err["predicted"] = pred
        err["correct"] = (pred == yte.values)
        err.to_csv(OUT / f"errors_{task}.csv", index=False)
        say("errors by true diagnosis:")
        say(err.groupby("diagnosis").correct
               .agg(["size", "sum"])
               .rename(columns={"size": "n", "sum": "correct"})
               .assign(wrong=lambda d: d.n - d.correct).to_string())
        say("")

        summary["tasks"][task] = {
            "selected_by_cv": best,
            "per_branch": t.round(4).reset_index().to_dict("records"),
            "report": rep,
            "confusion_matrix": cm.tolist(),
            "labels": labels,
        }
        (OUT / f"report_{task}.txt").write_text(
            rep + "\nconfusion matrix (rows = truth)\n" + str(cm),
            encoding="utf-8")

    summary["runtime_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(OUT / "metrics.json", "w"), indent=1)
    res.to_csv(OUT / "branch_results_train.csv", index=False)

    say("=" * 70)
    say(f"done in {summary['runtime_s']}s. /out holds:")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            say(f"   {p.relative_to(OUT)}  ({p.stat().st_size} bytes)")
    say("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
