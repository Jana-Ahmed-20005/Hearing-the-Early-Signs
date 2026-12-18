# Metadata form — fill the bracketed rows and submit

Both sets of instructions are satisfied by **one** image. The differences
between them are listed at the bottom.

| Field | Your answer |
| --- | --- |
| Group number | `<g__>` |
| Team members (name, ID) | `<four names + IDs>` |
| Project title | Hearing the Early Signs: disfluency-faithful speech recognition for early Alzheimer's detection |
| Image owner (GitHub username) | `<lowercase github username>` |
| Full image name | `ghcr.io/<username>/proj-<g__>:submission` |
| Digest | `sha256:…` (printed by `docker push`) |
| Project kind | **batch** |
| Port | n/a |
| Health path | n/a |
| Login credentials | n/a |
| GPU needed | no — the container only loads frozen scikit-learn pipelines and scores 80 held-out participants |
| Expected runtime | about 12 seconds on 4 cores |
| `batch-net` justification | n/a — the container runs with no network |
| Hardware used for training | Kaggle T4 16 GB: Whisper-small LoRA fine-tune ~4 h, WavLM + CTC extraction ~45 min, Whisper decode of 1200 recordings ~3 h. The classifiers themselves train on CPU in seconds. |
| What to look at, and what lands in /out | The container loads six frozen feature branches and scores the corpus's own 80 held-out participants on two tasks. `/out/metrics.json` holds every number; `report_binary.txt` and `report_three_class.txt` hold the per-class reports; `errors_*.csv` has one row per held-out participant with the prediction and whether it was right; `branch_results_train.csv` has the cross-validated score of each branch. `figures/` holds the per-branch comparison, the confusion matrices, the ROC curve and the training curve. On HC vs impaired the branches run from 0.662 to 0.787 macro F1 on the held-out set, but their TRAIN cross-validation scores sit between 0.610 and 0.652 with a fold-to-fold spread of up to 0.070 — wider than the gaps between them — so the reported model is the one cross-validation selected, not the one that happens to win on TEST. The point of the work is upstream: PROCESS-2 was transcribed under two conventions, which convention a participant received predicts their diagnosis (chi-square p = 1.8e-10), and all 18 annotated-pause features separated the conventions at rank-biserial 0.50 to 1.00. They were measuring the transcriber. The CTC and ASR-timing branches rebuild that pause signal from audio instead, and neither carries any protocol-sensitive column. |
| What to try | n/a (batch) |
| AI assistance disclosure | `<per the course policy — see the note below>` |

## Docker Hub variant (the DSAI456 instructions)

The same image, pushed to a second place under a second name:

```powershell
docker tag ghcr.io/<username>/proj-<g__>:submission <dockerhub-user>/dsai456-2627-<team>:final
```

```powershell
docker push <dockerhub-user>/dsai456-2627-<team>:final
```

Default command for that document (no mounts; everything also prints to stdout):

```powershell
docker run --rm <dockerhub-user>/dsai456-2627-<team>:final
```

## Where the two documents differ

| | GHCR document | Docker Hub document |
| --- | --- | --- |
| registry | `ghcr.io` | Docker Hub |
| name | `proj-<g__>` | `dsai456-2627-<team>` |
| tag | `submission` | `final` |
| run command | mounts `/data` and `/out` | no mounts at all |
| access | GitHub teaching account, Read | three Docker Hub collaborators |

The image handles both run commands: `/out` exists inside it and is owned by
the runner, so a bare `docker run --rm <image>` writes there; and every number
is printed to stdout as well, so a run that cannot write files still shows its
results.

Both repositories must be **private**, and both must stay in place until
marks are published.
