"""Where results go.

Code lives in src/data/; results live in outputs/<dataset>/, one folder per
corpus. Every script here agreed on that separately until they stopped
agreeing, so the rule is written once, in this file.

outputs/README.md lists the file names a dataset folder must use.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def default_outputs(dataset="process2"):
    return REPO / "outputs" / dataset
