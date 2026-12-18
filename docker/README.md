# docker — the graded image

## Build and test

Build from the **repository root**, not from here:

```bash
docker build --platform linux/amd64 --provenance=false --sbom=false \
  -f docker/Dockerfile -t ghcr.io/<username>/proj-<g__>:submission .
```

Then run it exactly as the graders will:

```bash
mkdir -p out && chmod 777 out
docker run --rm --network none \
  --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges \
  --memory 8g --cpus 4 \
  -v "$PWD/sample_data":/data:ro -v "$PWD/out":/out:rw \
  ghcr.io/<username>/proj-<g__>:submission
echo "exit code: $?"
```

Expect exit 0, about 12 seconds, and 12 files under `out/`.

The other set of instructions uses a bare `docker run --rm <image>` with
nothing mounted. That works too: `/out` exists inside the image and is owned
by the runner, and every number is printed to stdout regardless.

## What is inside

```
/app/README.md          what the graders read
/app/src/               run.py and branches.py only
/app/artifacts/         features.csv.gz, models.joblib, branches.json
```

1.33 GB, almost all of it scikit-learn, pandas and matplotlib wheels.

## Why the container does not run the pipeline

It evaluates; it does not transcribe. Whisper, WavLM and wav2vec2 together
are about 2 GB of weights and could not finish 1200 recordings in five
minutes on four CPU cores. The features were computed on a GPU in advance and
frozen, which is also what *"no training at demo time"* asks for.

It also settles the Data Use Agreement: the image carries numbers, never
audio or transcript text.

## Rebuilding the artifacts

```bash
python src/model/train.py
```

Writes `artifacts/` here. Rebuild the image afterwards — the registry copy is
what gets graded, not the one in your cache.

## Before you submit

`docs/5_submission_form.md` has the filled metadata table and the list of
where the two sets of instructions disagree. The parts only you can do:
create the token, push, set the package to **private**, and grant the
teaching account **Read**. A private package nobody can pull is a
non-submission.
