"""Stage 5 - what did the ASR destroy?

Joins each Whisper transcript to its human reference and measures the loss:
word error, filler recall, pause agreement, and the error in the downstream
clinical features.

    python -I src/compare_asr.py <PROCESS-2 dir> <whisper dir> <out dir>

Pause metrics are reported ONLY on transcripts written under the
pause-annotating convention.  The other convention records no pauses at all,
so "the ASR missed every pause" there would be an artefact of the reference,
not a fact about the ASR.
"""
import os, io, sys, json, glob, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import normalizer as nz
import metrics as mx
import transcript_features as tf

TASKS = ("CTD", "SFT", "PFT")


def load_meta(root):
    meta = {}
    with io.open(os.path.join(root, "meta-info.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            meta[r["IDs"].strip()] = r
    return meta


def reference_text(root, pid, task):
    p = os.path.join(root, pid, f"{pid}__{task}.txt")
    if not os.path.exists(p):
        return None
    return io.open(p, encoding="utf-8", errors="replace").read()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main(root, hypdir, outdir):
    os.makedirs(outdir, exist_ok=True)
    meta = load_meta(root)
    rows = []

    for f in sorted(glob.glob(os.path.join(hypdir, "*.json"))):
        rec = json.load(io.open(f, encoding="utf-8"))
        pid, task = rec["id"], rec["task"]
        raw_ref = reference_text(root, pid, task)
        if raw_ref is None:
            continue

        ref, had_labels, _ = nz.participant_only(raw_ref)
        hyp = rec.get("text", "")
        words = rec.get("words", [])

        r = {"id": pid, "task": task,
             "diagnosis": (meta.get(pid) or {}).get("diagnosis", "?"),
             "split": (meta.get(pid) or {}).get("Split", "?"),
             "had_labels": int(had_labels),
             "model": rec.get("model", "?"),
             "audio_duration": rec.get("audio_duration"),
             "decode_seconds": rec.get("decode_seconds")}

        er = mx.error_rates(ref, hyp)
        if er:
            r.update(er)
        r.update(mx.filler_stats(ref, hyp))
        r.update(mx.pause_agreement(ref, words))
        r.update(mx.pause_markers(ref, hyp))

        # the features the classifier actually consumes
        fr = tf.extract(ref, task)
        fh = tf.extract(hyp, task)
        for k in ("filler_rate", "pause_rate", "repetition_rate", "mattr",
                  "n_words"):
            a, b = fr.get(f"{task}_{k}"), fh.get(f"{task}_{k}")
            r[f"ref_{k}"], r[f"hyp_{k}"] = a, b
            r[f"err_{k}"] = (abs(a - b) if a is not None and b is not None
                             else None)
        rows.append(r)

    if not rows:
        raise SystemExit(f"no overlap between {hypdir} and {root}")

    # ------------------------------------------------------------- report
    out = io.open(os.path.join(outdir, "comparison_report.txt"), "w",
                  encoding="utf-8")

    def say(s=""):
        print(s)
        out.write(s + "\n")

    model = rows[0]["model"]
    labelled = [r for r in rows if r["had_labels"]]
    say("=" * 70)
    say(f"ASR LOSS REPORT - {model}")
    say("=" * 70)
    say(f"transcripts compared : {len(rows)}")
    say(f"  pause-annotated    : {len(labelled)}  "
        f"(pause metrics use these only)")
    say()

    say("-- word error ------------------------------------------------------")
    say(f"{'task':6} {'n':>5} {'WER':>8} {'CER':>8} {'WER (Whisper norm)':>20}")
    for t in TASKS + ("ALL",):
        sub = rows if t == "ALL" else [r for r in rows if r["task"] == t]
        if not sub:
            continue
        say(f"{t:6} {len(sub):5d} {mean([r.get('wer') for r in sub]) or 0:8.3f} "
            f"{mean([r.get('cer') for r in sub]) or 0:8.3f} "
            f"{mean([r.get('wer_whisper_norm') for r in sub]) or 0:20.3f}")
    say()
    say("  The last column is the SAME audio scored with Whisper's official")
    say("  normaliser, which deletes um/uh/hmm from both sides before")
    say("  comparing.  The gap between the columns is the part of the error")
    say("  that standard reporting makes invisible.")
    say()

    say("-- fillers ---------------------------------------------------------")
    say(f"{'task':6} {'ref':>8} {'kept':>8} {'recall':>8} {'precision':>10}")
    for t in TASKS + ("ALL",):
        sub = rows if t == "ALL" else [r for r in rows if r["task"] == t]
        if not sub:
            continue
        nref = sum(r.get("fillers_ref", 0) or 0 for r in sub)
        nhyp = sum(r.get("fillers_hyp", 0) or 0 for r in sub)
        say(f"{t:6} {nref:8d} {nhyp:8d} "
            f"{mean([r.get('filler_recall') for r in sub]) or 0:8.3f} "
            f"{mean([r.get('filler_precision') for r in sub]) or 0:10.3f}")
    say()

    say("-- pauses (annotated transcripts only) -----------------------------")
    say(f"{'task':6} {'n':>5} {'ref':>8} {'asr':>8} {'detected':>9}")
    for t in TASKS + ("ALL",):
        sub = (labelled if t == "ALL"
               else [r for r in labelled if r["task"] == t])
        if not sub:
            continue
        say(f"{t:6} {len(sub):5d} "
            f"{sum(r.get('pauses_ref', 0) for r in sub):8d} "
            f"{sum(r.get('pauses_hyp', 0) for r in sub):8d} "
            f"{mean([r.get('detected_fraction') for r in sub]) or 0:9.3f}")
    say()

    if any(r.get("mk_pauses_hyp") for r in rows):
        say("-- pauses written as text by the model ---------------------------")
        say("  Only the human-annotated transcripts can be scored, and only")
        say("  counts: neither side carries word timings here.")
        say(f"{'task':6} {'n':>4} {'ref':>8} {'asr':>8} {'detected':>9}"
            f" {'ref long':>9} {'asr long':>9}")
        for t in list(TASKS) + ["ALL"]:
            sub = [r for r in rows
                   if (t == "ALL" or r["task"] == t) and r["had_labels"]]
            if not sub:
                continue
            a = sum(r["mk_pauses_ref"] for r in sub)
            b = sum(r["mk_pauses_hyp"] for r in sub)
            say(f"{t:6} {len(sub):4d} {a:8d} {b:8d}"
                f" {(b / a if a else 0):9.3f}"
                f" {sum(r['mk_long_ref'] for r in sub):9d}"
                f" {sum(r['mk_long_hyp'] for r in sub):9d}")
        say()

    say("-- feature error (what the classifier sees) ------------------------")
    say("  pause_rate here is read from TEXT markup, which ASR output never")
    say("  has - so it is 0 by construction.  That is the point: feed ASR")
    say("  text to the extractor and the best feature family vanishes.")
    say("  The timestamp-based comparison is the pause section above.")
    say(f"{'feature':18} {'reference':>12} {'from ASR':>12} {'abs err':>10}")
    for k in ("filler_rate", "pause_rate", "repetition_rate", "mattr",
              "n_words"):
        src = labelled if k == "pause_rate" else rows
        say(f"{k:18} {mean([r.get('ref_'+k) for r in src]) or 0:12.3f} "
            f"{mean([r.get('hyp_'+k) for r in src]) or 0:12.3f} "
            f"{mean([r.get('err_'+k) for r in src]) or 0:10.3f}")
    say()

    say("-- by diagnosis ----------------------------------------------------")
    say(f"{'group':10} {'n':>5} {'WER':>8} {'filler recall':>14} "
        f"{'pauses detected':>16}")
    for g in ("HC", "MCI", "Dementia"):
        sub = [r for r in rows if r["diagnosis"] == g]
        subl = [r for r in labelled if r["diagnosis"] == g]
        if not sub:
            continue
        say(f"{g:10} {len(sub):5d} {mean([r.get('wer') for r in sub]) or 0:8.3f} "
            f"{mean([r.get('filler_recall') for r in sub]) or 0:14.3f} "
            f"{mean([r.get('detected_fraction') for r in subl]) or 0:16.3f}")
    say()
    say("  If the loss is WORSE for the impaired groups, the ASR is not just")
    say("  noisy - it erases most where the signal matters most.")
    out.close()

    keys = sorted({k for r in rows for k in r})
    with io.open(os.path.join(outdir, "comparison.csv"), "w",
                 encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {outdir}/comparison_report.txt and comparison.csv")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
