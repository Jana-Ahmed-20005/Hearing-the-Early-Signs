# Hearing the Early Signs — web demo

This image is a **web** project. It starts a Gradio interface on port `7860`
and binds to `0.0.0.0`. Open `http://localhost:7860` after running it.

## Build and run

From the repository root:

```bash
docker build --platform linux/amd64 --provenance=false --sbom=false \
  -f docker/Dockerfile -t hearing-the-early-signs:web .

docker run --rm -p 7860:7860 \
  --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges \
  --memory 8g --cpus 4 \
  -v "$PWD/sample_out":/out:rw \
  hearing-the-early-signs:web
```

The app loads the saved scikit-learn models and evaluates the held-out test
participants once at startup (no model fitting or training),
then serves the interface. The `/` path is the health path. No login, GPU,
network access, or interactive terminal input is required. The image is
built for Linux `amd64`.

For the lab's web grading setup, publish port 7860 and mount `/out` read/write.
The app writes the same reproducible evaluation reports and figures produced
by `src/model/run.py` into `/out`. `/data` may be mounted read-only and empty;
the current PROCESS-2 test features are baked into the image because the
dataset's data-use agreement prohibits redistributing audio and transcripts.

## Interface tabs

- **Project overview:** cohort-level PROCESS-2 evaluation summary and scope.
- **Analyze a recording:** upload/record an audio file for coarse energy-based
  silence estimates; optionally paste a manually verified transcript to
  calculate filler, repetition and lexical descriptors.
- **Model evaluation:** held-out binary and three-class branch comparisons and
  classification reports.
- **Error analysis and curves:** misclassified held-out participants and
  generated learning curve.

## Important ASR limitation — do not overclaim

The image contains the trained Whisper-small LoRA adapter, but it does
**not** contain the matching base `openai/whisper-small` checkpoint. The
adapter alone cannot transcribe new audio. The offline image therefore does
not pretend to run ASR on uploads and does not generate a per-recording
cognitive-risk score. The upload tab exposes only a simple signal-energy
pause estimate, explicitly labelled as such. The classifier was trained on
participant-level PROCESS-2 feature vectors and is evaluated on the held-out
cohort; it is not a calibrated individual diagnostic tool.

To enable true upload-to-transcript inference later, the team must obtain and
legally package the exact base Whisper-small checkpoint, install and pin the
matching `transformers` and `peft` versions, wire the existing
`models/pause_adapter/` adapter into an inference function, and benchmark CPU
latency/memory under the lab limits. Do not silently download model weights
at container runtime.

## Output files

`/out/metrics.json`, `report_binary.txt`, `report_three_class.txt`,
`errors_binary.csv`, `errors_three_class.csv`, `branch_results_train.csv`,
and `figures/` are produced at startup.

## Reproducibility

The evaluation uses the committed frozen model weights and feature table,
scikit-learn `1.6.1`, and seed `20261218`. No fitting or model training occurs
when the web app starts; it only loads and evaluates the frozen pipelines.
