"""Transcribe PROCESS-2 audio with Whisper and save everything needed later.

    python -I src/run_whisper.py <PROCESS-2 dir> <out dir> [model] [tasks] [limit]

Design notes
------------
* **Resumable.** Each recording is written as its own JSON as soon as it is
  done.  A run that is interrupted (or a laptop that sleeps) loses at most one
  file; rerunning skips everything already present.
* **Word timestamps are always on.**  Without them we cannot recover pauses,
  and pauses are the signal this project is about.
* **Raw output is preserved.**  Every later metric reads these JSONs, so no
  analysis step ever needs to re-run Whisper.
* Tasks are processed in priority order (CTD first, the richest speech), so an
  incomplete run still yields a complete, analysable task.
"""
import sys, os, io, json, time, glob, csv

import whisper


def already_done(outdir, pid, task):
    return os.path.exists(os.path.join(outdir, f"{pid}__{task}.json"))


def main():
    root = sys.argv[1]
    outdir = sys.argv[2]
    model_name = sys.argv[3] if len(sys.argv) > 3 else "base.en"
    tasks = (sys.argv[4].split(",") if len(sys.argv) > 4
             else ["CTD", "SFT", "PFT"])
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else 0

    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "_run_log.txt")
    log = io.open(log_path, "a", encoding="utf-8")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    # participant order follows meta-info so the subset is not alphabetical-only
    ids = []
    meta_path = os.path.join(root, "meta-info.csv")
    with io.open(meta_path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            ids.append(r["IDs"])

    jobs = []
    for task in tasks:                      # task-major: finish CTD first
        for pid in ids:
            wav = os.path.join(root, pid, f"{pid}__{task}.wav")
            if os.path.exists(wav) and not already_done(outdir, pid, task):
                jobs.append((pid, task, wav))
    if limit:
        jobs = jobs[:limit]

    say(f"=== whisper run: model={model_name} tasks={','.join(tasks)} "
        f"pending={len(jobs)} ===")
    t_load = time.time()
    model = whisper.load_model(model_name)
    say(f"model loaded in {time.time()-t_load:.0f}s")

    t0 = time.time()
    audio_done = 0.0
    for i, (pid, task, wav) in enumerate(jobs, 1):
        try:
            t1 = time.time()
            r = model.transcribe(wav, language="en", fp16=False,
                                 word_timestamps=True,
                                 condition_on_previous_text=False)
            dt = time.time() - t1

            words = []
            for seg in r.get("segments", []):
                for w in seg.get("words", []) or []:
                    words.append({"word": w["word"].strip(),
                                  "start": round(float(w["start"]), 3),
                                  "end": round(float(w["end"]), 3)})

            dur = float(r["segments"][-1]["end"]) if r.get("segments") else 0.0
            audio_done += dur

            rec = {
                "id": pid, "task": task, "model": model_name,
                "text": r.get("text", ""),
                "words": words,
                "segments": [
                    {"start": round(float(s["start"]), 3),
                     "end": round(float(s["end"]), 3),
                     "text": s.get("text", ""),
                     "no_speech_prob": s.get("no_speech_prob"),
                     "avg_logprob": s.get("avg_logprob"),
                     "compression_ratio": s.get("compression_ratio")}
                    for s in r.get("segments", [])
                ],
                "audio_duration": dur,
                "decode_seconds": round(dt, 1),
            }
            with io.open(os.path.join(outdir, f"{pid}__{task}.json"), "w",
                         encoding="utf-8") as fh:
                json.dump(rec, fh, ensure_ascii=False)

            if i % 10 == 0 or i == 1:
                el = time.time() - t0
                rate = el / i
                say(f"[{i}/{len(jobs)}] {pid} {task}  {dt:.0f}s  "
                    f"| {rate:.1f}s/file | eta {(len(jobs)-i)*rate/60:.0f} min")
        except Exception as e:                      # keep going on bad files
            say(f"!! FAILED {pid} {task}: {type(e).__name__}: {e}")

    say(f"=== done: {len(jobs)} files, {audio_done/3600:.2f} h audio, "
        f"{(time.time()-t0)/60:.1f} min wall ===")
    log.close()


if __name__ == "__main__":
    main()
