"""Build the disfluency-faithful fine-tuning set from PROCESS-2.

    python -I src/build_finetune_data.py <PROCESS-2 dir> <out dir>

WHAT THE TARGET TEXT LOOKS LIKE, AND WHY
----------------------------------------
Stage 6 showed the model measures pause DURATION accurately (1.714 s vs the
human 1.727 s) but only notices 40% of the pauses at all.  Timestamps are
produced by aligning audio to the tokens the decoder emits, so if no token
is emitted for a silence, no silence can be measured.  Teaching the decoder
to emit an explicit marker therefore attacks the failure directly: the marker
becomes a token, and the gap around it is already measured well.

So the target keeps everything the human wrote, and turns annotated pauses
into two discrete markers:

    (1 second) (2 seconds)      -> (pause)
    (3 seconds) and longer      -> (long pause)

Discrete, because asking a decoder to regress a duration from text is noisy,
and we do not need it to: the >=3 s split is the one the feature set uses
(`pause_long_count`), and exact duration still comes from the timestamps.

Kept: fillers, word fragments (`poo_`), repetitions - the disfluencies.
Dropped: (tuts) (sighs) (laughs) and (?) - non-speech events that are not
part of the claim and would only add label noise.

ONLY the TRAIN split is used, and only transcripts from the pause-annotating
convention.  Mixing in the other convention would teach the model that the
same silence sometimes gets a marker and sometimes does not - inconsistent
supervision is worse than less supervision.
"""
import os, io, sys, csv, json, re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normalizer as nz
import align_segments as al

TASKS = ("CTD", "SFT", "PFT")
PAUSE_RE = re.compile(r"\(\s*(\d+)\s*\n?\s*seconds?\s*\)", re.I)
EVENT_RE = re.compile(r"\((sighs?|laughs?|tuts?|coughs?|clears throat|"
                      r"buzzer sounds?|breathes?|sniffs?|\?)\)", re.I)


def make_target(raw):
    """Human transcript -> training target. Returns (text, n_pause, n_long)."""
    text, had_labels, _ = nz.participant_only(raw)
    if not had_labels:
        return None, 0, 0

    n_p = n_l = 0

    def swap(m):
        nonlocal n_p, n_l
        secs = int(m.group(1))
        if secs >= 3:
            n_l += 1
            return " (long pause) "
        n_p += 1
        return " (pause) "

    text = PAUSE_RE.sub(swap, text)
    text = EVENT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return (text or None), n_p, n_l


def main(root, outdir, asrdir="results/whisper_large_v3"):
    os.makedirs(outdir, exist_ok=True)
    meta = {}
    with io.open(os.path.join(root, "meta-info.csv"), encoding="utf-8-sig",
                 newline="") as fh:
        for r in csv.DictReader(fh):
            meta[r["IDs"]] = r

    kept, skipped = [], {"no_split": 0, "test": 0, "unlabelled": 0,
                         "missing": 0, "empty": 0, "unalignable": 0}
    for pid, m in sorted(meta.items()):
        split = (m.get("Split") or "").strip().lower()
        if not split:
            skipped["no_split"] += 1
            continue
        if split != "train":
            skipped["test"] += 1
            continue
        for task in TASKS:
            txt = os.path.join(root, pid, f"{pid}__{task}.txt")
            wav = os.path.join(root, pid, f"{pid}__{task}.wav")
            if not (os.path.exists(txt) and os.path.exists(wav)):
                skipped["missing"] += 1
                continue
            raw = io.open(txt, encoding="utf-8", errors="replace").read()
            target, n_p, n_l = make_target(raw)
            if target is None:
                skipped["unlabelled"] += 1
                continue
            if len(target.split()) < 5:
                skipped["empty"] += 1
                continue
            rel = os.path.relpath(wav, root).replace("\\", "/")
            # cut into <=30 s windows, the most audio Whisper's encoder takes
            jp = os.path.join(asrdir, f"{pid}__{task}.json")
            if os.path.exists(jp):
                rec = json.load(io.open(jp, encoding="utf-8"))
                segs = al.windows(target, rec.get("words") or [],
                                  rec.get("audio_duration") or 0.0)
            else:
                segs = []
            if not segs:
                skipped["unalignable"] += 1
                continue
            for k, w in enumerate(segs):
                t = w["text"]
                kept.append({"id": pid, "task": task, "window": k,
                             "audio": rel,
                             "start": w["start"], "end": w["end"],
                             "text": t,
                             "diagnosis": m.get("diagnosis", "?"),
                             "n_pause": t.count("(pause)"),
                             "n_long_pause": t.count("(long pause)"),
                             "n_words": len(t.split())})

    man = os.path.join(outdir, "train_manifest.jsonl")
    with io.open(man, "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def say(s):
        print(s)

    say("=" * 64)
    say("FINE-TUNING SET")
    say("=" * 64)
    say(f"windows kept        : {len(kept)}")
    say(f"  recordings        : {len({(r['id'], r['task']) for r in kept})}")
    say(f"  audio (h)         : "
        f"{sum(r['end'] - r['start'] for r in kept)/3600:.2f}")
    say(f"  words (total)     : {sum(r['n_words'] for r in kept):,}")
    say(f"  (pause) markers   : {sum(r['n_pause'] for r in kept):,}")
    say(f"  (long pause)      : {sum(r['n_long_pause'] for r in kept):,}")
    say(f"  fillers           : "
        f"{sum(len(nz.tokens(nz.normalize(r['text']))) and sum(1 for w in nz.normalize(r['text']).split() if w in nz.FILLERS) for r in kept):,}")
    say("")
    say("skipped:")
    for k, v in skipped.items():
        say(f"  {k:12} {v}")
    say("")
    by_task = {}
    for r in kept:
        by_task[r["task"]] = by_task.get(r["task"], 0) + 1
    say("by task     : " + ", ".join(f"{k} {v}" for k, v in sorted(by_task.items())))
    by_dx = {}
    for r in kept:
        by_dx[r["diagnosis"]] = by_dx.get(r["diagnosis"], 0) + 1
    say("by diagnosis: " + ", ".join(f"{k} {v}" for k, v in sorted(by_dx.items())))
    say("")
    say(f"wrote {man}")
    say("")
    say("sample target:")
    say("  " + kept[0]["text"][:300])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2],
         sys.argv[3] if len(sys.argv) > 3 else "results/whisper_large_v3")
