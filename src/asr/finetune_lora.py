"""Kaggle GPU - LoRA fine-tune Whisper to transcribe disfluency faithfully.

WHAT THIS IS FOR
----------------
Stage 5 and 6 measured exactly what the baseline destroys:

  * fillers      - 91.5% deleted, but a decode-time prompt already recovers
                   them 4.2x for free, so they are NOT the target here
  * pauses       - only 40% are noticed.  Duration, when a pause IS noticed,
                   is near perfect (1.714 s vs the human 1.727 s).

So the model is not bad at timing silence - it is bad at registering that
silence happened.  Timestamps are produced by aligning audio to the tokens
the decoder emits, so a silence with no token cannot be measured.  The fix
is to teach the decoder to emit a token for it.

Targets therefore keep every disfluency the human wrote - fillers, fragments
(`poo_`), repetitions - and mark pauses explicitly as `(pause)` and
`(long pause)` (>= 3 s, the threshold the feature set already uses).

RUN ORDER
---------
  MODE = "baseline"  -> decode TEST with the stock model   (this is B)
  MODE = "train"     -> LoRA fine-tune on TRAIN windows
  MODE = "evaluate"  -> decode TEST with the adapter       (this is C)

Compare B and C with src/compare_asr.py.  The TEST split is never trained on.
"""

# ============================================================== CONFIG =====
MODE = "baseline"            # "baseline" -> "train" -> "evaluate"

# whisper-small is the sane default on a 16 GB T4: it trains in well under an
# hour and leaves room for a real batch.  "openai/whisper-medium" fits with
# batch 1-2; large-v3 does not train comfortably here.
BASE_MODEL = "openai/whisper-small"

EPOCHS = 3
BATCH = 4
GRAD_ACCUM = 2
LR = 1e-3                    # LoRA tolerates a far higher LR than full FT
LORA_R = 32
LORA_ALPHA = 64

ADAPTER_DIR = "/kaggle/working/adapter"
DECODE_SPLIT = "all"         # "test" | "train" | "all" - which split to decode
# "all" is what the classifier needs: it fits on TRAIN and opens TEST once.
LIMIT = 0                    # small number = smoke test
# ===========================================================================

import os, io, sys, json, time, glob, zipfile, subprocess, re


def _pip(*a):
    print("pip install", *a, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], check=True)


try:
    import peft, transformers, datasets  # noqa: F401
except ImportError:
    _pip("-U", "transformers", "peft", "accelerate", "datasets", "soundfile",
         "librosa", "evaluate", "jiwer")

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (WhisperProcessor, WhisperForConditionalGeneration,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)
from peft import LoraConfig, get_peft_model, PeftModel


def _neutralise_peft_torchao():
    """Kaggle ships torchao 0.10, peft demands >= 0.16.

    peft asks every dispatcher in turn whether it handles a layer.  The
    torchao dispatcher does not merely answer "no" when the version is too
    old - it raises ImportError, which kills get_peft_model() even though
    we are not quantising anything.  We only need plain fp32/fp16 LoRA, so
    we tell peft that torchao is simply absent.

    The flag is imported by value into several peft modules, so patching
    peft.import_utils alone is not enough: every module that already holds
    a reference has to be patched too.
    """
    import sys as _sys
    try:
        import peft.import_utils as _iu
    except Exception:
        return
    _iu.is_torchao_available = lambda: False
    n = 0
    for mod in list(_sys.modules.values()):
        if mod is None:
            continue
        name = getattr(mod, "__name__", "")
        if not name.startswith("peft"):
            continue
        if getattr(mod, "is_torchao_available", None) is not None:
            mod.is_torchao_available = lambda: False
            n += 1
    print(f"[patch] torchao dispatcher disabled in {n} peft module(s)",
          flush=True)


_neutralise_peft_torchao()

SR = 16000


def find(pattern, base="/kaggle/input"):
    hits = glob.glob(os.path.join(base, "**", pattern), recursive=True)
    if not hits:
        raise SystemExit(f"could not find {pattern} under {base}")
    return hits[0]


def load_audio(path, start=None, end=None):
    import soundfile as sf
    info = sf.info(path)
    a = int((start or 0) * info.samplerate)
    b = int((end or info.duration) * info.samplerate)
    x, sr = sf.read(path, start=a, stop=b, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype("float32")


class Windows(Dataset):
    """One 30 s window with its aligned verbatim target."""

    def __init__(self, manifest, root, processor, limit=0):
        self.rows = [json.loads(l) for l in io.open(manifest, encoding="utf-8")]
        if limit:
            self.rows = self.rows[:limit]
        self.root, self.p = root, processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = load_audio(os.path.join(self.root, r["audio"]),
                       r.get("start"), r.get("end"))
        feats = self.p.feature_extractor(x, sampling_rate=SR,
                                         return_tensors="pt").input_features[0]
        ids = self.p.tokenizer(r["text"]).input_ids
        return {"input_features": feats, "labels": ids}


class Collate:
    def __init__(self, processor):
        self.p = processor

    def __call__(self, batch):
        feats = torch.stack([b["input_features"] for b in batch])
        labs = self.p.tokenizer.pad(
            [{"input_ids": b["labels"]} for b in batch], return_tensors="pt")
        ids = labs["input_ids"].masked_fill(labs.attention_mask.ne(1), -100)
        # the decoder prepends BOS itself
        if (ids[:, 0] == self.p.tokenizer.bos_token_id).all():
            ids = ids[:, 1:]
        return {"input_features": feats, "labels": ids}


def build_processor():
    return WhisperProcessor.from_pretrained(BASE_MODEL, language="english",
                                            task="transcribe")


def unsuppress(m):
    """Let the model say "(pause)".

    Whisper ships a suppress list of 88 token ids whose logits generate()
    sets to -inf.  "(" (id 7), " (" (522) and ")" (8) are all on it: the
    list exists so the stock model never emits bracketed stage directions
    like (coughs).  That is the exact behaviour the adapter is trained to
    undo, so with the list in place the marker is unreachable no matter
    how well it was learned.

    Setting model.config.suppress_tokens does nothing here: generate()
    reads model.generation_config, which is loaded separately from the
    checkpoint and keeps its own copy.  Both have to be cleared, and
    begin_suppress_tokens with them.
    """
    for holder in (getattr(m, "generation_config", None), m.config):
        if holder is None:
            continue
        holder.suppress_tokens = []
        holder.begin_suppress_tokens = []
        holder.forced_decoder_ids = None
    gc = getattr(m, "generation_config", None)
    print("[decode] suppress list cleared"
          f" (generation_config={'yes' if gc is not None else 'MISSING'})",
          flush=True)


DECODE_VERSION = "2-unsuppressed"   # bump whenever decoding changes


def _check_resume(out, tag):
    """Keep a half-finished run, throw away one made by older settings.

    Skipping files that already exist is what lets a 9 h Kaggle session be
    continued by simply running again.  But /kaggle/working survives a
    re-run, so the same rule silently preserved output decoded under the
    old suppress list: the fixed decoder found all 240 files present,
    decoded nothing, and re-zipped the stale text.  "decoded 0" was the
    only sign.

    So the settings that shaped the output are written beside it, and a
    mismatch wipes the directory instead of resuming into it.
    """
    # DECODE_SPLIT is deliberately NOT part of the stamp: it changes
    # which files are decoded, not how, so widening "test" to "all"
    # must keep the files already finished rather than redo them.
    stamp = {"tag": tag, "version": DECODE_VERSION}
    path = os.path.join(out, "_decode_stamp.json")
    old = None
    if os.path.exists(path):
        try:
            old = json.load(io.open(path, encoding="utf-8"))
        except Exception:
            old = {}
    n = len(glob.glob(os.path.join(out, "*.json"))) - (1 if old else 0)
    if old != stamp and n > 0:
        # no stamp at all means output from before this check existed,
        # which is exactly the stale case that caused "decoded 0"
        print(f"[decode] {out} holds {n} file(s) from "
              f"{old if old else 'an earlier, unrecorded run'} - "
              f"settings are now {stamp}, discarding them", flush=True)
        for f in glob.glob(os.path.join(out, "*.json")):
            os.remove(f)
    elif n > 0:
        print(f"[decode] resuming: {n} file(s) already done", flush=True)
    json.dump(stamp, io.open(path, "w", encoding="utf-8"))


def decode_split(model, processor, root, out, ids_tasks, tag):
    """Write one JSON per recording, in the schema the analysis code reads."""
    os.makedirs(out, exist_ok=True)
    _check_resume(out, tag)
    model.eval()
    # transformers moved language/task out of generate()'s forced_decoder_ids
    # and then removed the argument; try the modern call and fall back, so
    # this works whichever version Kaggle happens to ship today
    def _gen(feats):
        with torch.no_grad():
            try:
                return model.generate(feats, language="en", task="transcribe",
                                      max_new_tokens=400, num_beams=5)
            except TypeError:
                forced = processor.get_decoder_prompt_ids(
                    language="english", task="transcribe")
                return model.generate(feats, forced_decoder_ids=forced,
                                      max_new_tokens=400, num_beams=5)
    t0 = time.time()
    done = 0
    for pid, task in ids_tasks:
        dst = os.path.join(out, f"{pid}__{task}.json")
        if os.path.exists(dst):
            continue
        wav = os.path.join(root, pid, f"{pid}__{task}.wav")
        if not os.path.exists(wav):
            continue
        x = load_audio(wav)
        dur = len(x) / SR
        parts = []
        # 30 s windows, same chunking the training data used
        for s in range(0, max(1, int(np.ceil(dur / 30.0)))):
            chunk = x[s * 30 * SR:(s + 1) * 30 * SR]
            if len(chunk) < SR // 2:
                continue
            f = processor.feature_extractor(
                chunk, sampling_rate=SR,
                return_tensors="pt").input_features.to(model.device,
                                                       torch.float16)
            g = _gen(f)
            parts.append(processor.tokenizer.decode(g[0],
                                                    skip_special_tokens=True))
        text = " ".join(p.strip() for p in parts).strip()
        json.dump({"id": pid, "task": task, "model": tag, "prompted": False,
                   "text": text, "words": [], "segments": [],
                   "audio_duration": round(dur, 3),
                   "decode_seconds": None, "language": "en"},
                  io.open(dst, "w", encoding="utf-8"), ensure_ascii=False)
        done += 1
        if done % 25 == 0:
            r = (time.time() - t0) / done
            print(f"  [{done}/{len(ids_tasks)}] {r:.1f}s/file "
                  f"| eta {(len(ids_tasks)-done)*r/60:.0f} min", flush=True)
    print(f"decoded {done} recordings into {out}", flush=True)


def split_ids(root, which="test"):
    """Recordings to decode.  which: "test", "train" or "all".

    The classifier needs ASR text for the TRAIN split too: it fits the
    model on TRAIN and opens TEST once, so a TEST-only decode leaves it
    with nothing to learn from.  Decoding TRAIN does not leak anything -
    the adapter was fine-tuned on TRAIN windows already, and the TEST
    split stays untouched by both.
    """
    import csv
    want = {"test": {"test"}, "train": {"train"},
            "all": {"test", "train"}}[which]
    out = []
    with io.open(os.path.join(root, "meta-info.csv"), encoding="utf-8-sig",
                 newline="") as fh:
        for r in csv.DictReader(fh):
            if (r.get("Split") or "").strip().lower() in want:
                for t in ("CTD", "SFT", "PFT"):
                    out.append((r["IDs"], t))
    return out


def zip_dir(d, z):
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
            if os.path.isfile(p) and not p.endswith("_decode_stamp.json"):
                f.write(p, os.path.relpath(p, d))
    print(f"wrote {z} ({os.path.getsize(z)/1e6:.1f} MB)")


def _training_args(**want):
    """Build Seq2SeqTrainingArguments across transformers versions.

    The argument list has been renamed and pruned between releases: v5
    dropped `warmup_ratio`, for instance.  Passing an argument the installed
    version does not know is a hard TypeError, so instead of guessing we ask
    the signature which names it accepts and drop the rest, loudly.

    warmup_ratio and warmup_steps express the same intent; whichever one
    survives is enough, so only their joint absence is worth worrying about.
    """
    import inspect
    ok = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters)
    kept = {k: v for k, v in want.items() if k in ok}
    dropped = sorted(set(want) - set(kept))
    if "warmup_ratio" in kept and "warmup_steps" in kept:
        kept.pop("warmup_steps")          # ratio wins; passing both is noise
        dropped = [d for d in dropped if d != "warmup_steps"]
    if dropped:
        print(f"[args] not supported here, dropped: {', '.join(dropped)}",
              flush=True)
    if "fp16" in dropped:
        print("[args] WARNING: no fp16 flag - training will be slower",
              flush=True)
    if "warmup_ratio" in dropped and "warmup_steps" in dropped:
        print("[args] WARNING: no warmup - watch the first loss values",
              flush=True)
    return Seq2SeqTrainingArguments(**kept)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("No GPU. Settings -> Accelerator -> GPU T4 x2.")
    print(f"gpu   : {torch.cuda.get_device_name(0)}")
    print(f"mode  : {MODE}")
    print(f"model : {BASE_MODEL}", flush=True)

    root = os.path.dirname(find("PROCESS-2_rec__*/*.wav"))
    root = os.path.dirname(root)
    print(f"data  : {root}", flush=True)

    processor = build_processor()

    if MODE == "baseline":
        m = WhisperForConditionalGeneration.from_pretrained(
            BASE_MODEL, torch_dtype=torch.float16).to("cuda")
        unsuppress(m)
        decode_split(m, processor, root, "/kaggle/working/test_baseline",
                     split_ids(root, DECODE_SPLIT),
                     BASE_MODEL.split("/")[-1] + "-baseline")
        zip_dir("/kaggle/working/test_baseline",
                "/kaggle/working/test_baseline.zip")
        return

    if MODE == "train":
        manifest = find("train_manifest.jsonl")
        print(f"manifest: {manifest}", flush=True)
        ds = Windows(manifest, root, processor, LIMIT)
        print(f"windows : {len(ds)}", flush=True)

        m = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
        m.config.forced_decoder_ids = None
        m.config.suppress_tokens = []          # do not suppress anything:
        # the default list exists to make output tidy, which is the behaviour
        # we are trying to undo
        _neutralise_peft_torchao()   # again: lazy imports may have reloaded it
        m = get_peft_model(m, LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "v_proj"]))
        m.print_trainable_parameters()

        steps = max(1, (len(ds) // (BATCH * GRAD_ACCUM)) * EPOCHS)
        args = _training_args(
            output_dir="/kaggle/working/ft", per_device_train_batch_size=BATCH,
            gradient_accumulation_steps=GRAD_ACCUM, learning_rate=LR,
            num_train_epochs=EPOCHS, warmup_ratio=0.1,
            warmup_steps=max(10, steps // 10), fp16=True,
            logging_steps=25, save_strategy="no", report_to=[],
            remove_unused_columns=False, label_names=["labels"])
        Seq2SeqTrainer(model=m, args=args, train_dataset=ds,
                       data_collator=Collate(processor)).train()
        m.save_pretrained(ADAPTER_DIR)
        processor.save_pretrained(ADAPTER_DIR)
        zip_dir(ADAPTER_DIR, "/kaggle/working/adapter.zip")
        print("adapter saved - set MODE='evaluate' and run again", flush=True)
        return

    base = WhisperForConditionalGeneration.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16)
    adir = ADAPTER_DIR if os.path.isdir(ADAPTER_DIR) else os.path.dirname(
        find("adapter_config.json"))
    m = PeftModel.from_pretrained(base, adir).merge_and_unload().to("cuda")
    unsuppress(m)
    decode_split(m, processor, root, "/kaggle/working/test_finetuned",
                 split_ids(root, DECODE_SPLIT),
                 BASE_MODEL.split("/")[-1] + "-lora")
    zip_dir("/kaggle/working/test_finetuned",
            "/kaggle/working/test_finetuned.zip")


main()
