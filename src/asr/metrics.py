"""Metrics for disfluency-faithful ASR.

WHY THIS FILE EXISTS
--------------------
WER alone cannot answer this project's question.  WER charges the same price
for dropping "the" as for dropping "um (4 seconds) er" -- but only one of
those is a clinical signal.  Worse, the standard scoring pipeline deletes
fillers before scoring, so a system that erases every hesitation can post an
excellent WER.

So alongside WER we measure, separately:
  * filler recall      -- of the hesitations actually spoken, how many survive?
  * pause agreement    -- does the transcript still let you recover the
                          pausing behaviour the human transcriber recorded?
  * hallucination rate -- words invented where nobody was speaking
  * feature error      -- do the downstream clinical features still come out
                          right?  This is the one that really matters.
"""
import re
import jiwer

from normalizer import (normalize, strip_markup, reference_for_wer,
                        whisper_style, extract_annotated_pauses, FILLERS,
                        FILLER_CANON)

CANON_FILLERS = ("um", "uh", "er", "hmm", "oh")


# ------------------------------------------------------------------- WER/CER
def error_rates(ref_text, hyp_text):
    """WER and CER under our filler-preserving normaliser, plus the same
    numbers under Whisper's filler-deleting one, for comparison."""
    ref = reference_for_wer(ref_text)
    # The hypothesis gets the same stripping as the reference.  A model
    # fine-tuned to emit "(pause)" writes markup of its own, and scoring
    # it against a reference whose "(4 seconds)" was removed would count
    # every marker we asked for as an inserted word - penalising the
    # behaviour being trained.  Both sides are scored on spoken words;
    # the markers are measured separately by pause_markers().
    hyp = normalize(strip_markup(hyp_text))
    if not ref:
        return None
    out = {
        "wer": jiwer.wer(ref, hyp),
        "cer": jiwer.cer(ref, hyp),
        "ref_words": len(ref.split()),
        "hyp_words": len(hyp.split()),
    }
    ref_w = whisper_style(strip_markup(ref_text))
    hyp_w = whisper_style(strip_markup(hyp_text))   # same reason as above
    out["wer_whisper_norm"] = jiwer.wer(ref_w, hyp_w) if ref_w else None
    return out


# ---------------------------------------------------------------- disfluency
def filler_stats(ref_text, hyp_text):
    """How many spoken fillers survived into the hypothesis?

    Counted as a multiset over canonical filler types, so three "um"s in the
    reference and one in the hypothesis scores recall 1/3, not 1/1.
    """
    ref = normalize(strip_markup(ref_text)).split()
    hyp = normalize(hyp_text).split()
    rc, hc = {}, {}
    for w in ref:
        if w in CANON_FILLERS:
            rc[w] = rc.get(w, 0) + 1
    for w in hyp:
        if w in CANON_FILLERS:
            hc[w] = hc.get(w, 0) + 1

    n_ref = sum(rc.values())
    n_hyp = sum(hc.values())
    matched = sum(min(v, hc.get(k, 0)) for k, v in rc.items())
    return {
        "fillers_ref": n_ref,
        "fillers_hyp": n_hyp,
        "fillers_matched": matched,
        "filler_recall":    matched / n_ref if n_ref else None,
        "filler_precision": matched / n_hyp if n_hyp else None,
        "per_type_ref": rc,
        "per_type_hyp": hc,
    }


def repetition_count(text_normalised):
    w = text_normalised.split()
    return sum(1 for i in range(len(w) - 1) if w[i] == w[i + 1])


# -------------------------------------------------------------------- pauses
def pauses_from_words(words, threshold=1.0):
    """Silent gaps between consecutive word timestamps.

    `words` is Whisper's word list: [{"word":..,"start":..,"end":..}, ...]
    Returns the gap durations at or above `threshold` seconds.
    """
    gaps = []
    for a, b in zip(words, words[1:]):
        g = b.get("start", 0) - a.get("end", 0)
        if g >= threshold:
            gaps.append(round(g, 2))
    return gaps


def pause_agreement(ref_text, hyp_words, threshold=1.0):
    """Compare the pausing the human recorded with what the ASR timestamps imply.

    The human annotations give durations but not exact positions, so we
    compare distributions, not positions: how many pauses, total silent time,
    and the longest one.  Those three are what the downstream features use.
    """
    ref_p = [p for p in extract_annotated_pauses(ref_text) if p >= threshold]
    hyp_p = pauses_from_words(hyp_words, threshold)

    def safe(a, b):
        return abs(a - b)

    return {
        "pauses_ref": len(ref_p),
        "pauses_hyp": len(hyp_p),
        "pause_count_error": safe(len(ref_p), len(hyp_p)),
        "pause_total_ref": float(sum(ref_p)),
        "pause_total_hyp": float(round(sum(hyp_p), 2)),
        "pause_total_abs_error": round(safe(sum(ref_p), sum(hyp_p)), 2),
        "pause_max_ref": float(max(ref_p)) if ref_p else 0.0,
        "pause_max_hyp": float(round(max(hyp_p), 2)) if hyp_p else 0.0,
        "detected_fraction": (len(hyp_p) / len(ref_p)) if ref_p else None,
    }


# ------------------------------------------------------------- hallucination
def hallucination_rate(hyp_words, speech_regions, audio_duration):
    """Words emitted in stretches where a VAD says nobody was speaking.

    `speech_regions` is [(start, end), ...] from the VAD.
    Returned per minute so recordings of different length are comparable.
    """
    if not hyp_words:
        return {"hallucinated_words": 0, "per_minute": 0.0}
    bad = 0
    for w in hyp_words:
        mid = (w.get("start", 0) + w.get("end", 0)) / 2.0
        if not any(s <= mid <= e for s, e in speech_regions):
            bad += 1
    minutes = audio_duration / 60.0 if audio_duration else 1.0
    return {
        "hallucinated_words": bad,
        "per_minute": round(bad / minutes, 3),
        "fraction": round(bad / len(hyp_words), 4),
    }


# ----------------------------------------------- downstream feature accuracy
def feature_error(ref_features, hyp_features, keys):
    """Absolute error in the clinical features, reference vs ASR transcript.

    This is the metric that connects the ASR work to the screening task:
    a transcript can score a fine WER and still get the pause rate badly
    wrong, and the pause rate is what the classifier actually consumes.
    """
    out = {}
    for k in keys:
        if k in ref_features and k in hyp_features:
            r, h = ref_features[k], hyp_features[k]
            out[k] = {"ref": r, "hyp": h, "abs_error": abs(r - h),
                      "rel_error": (abs(r - h) / abs(r)) if r else None}
    return out


def aggregate(dicts, key):
    """Mean of `key` over a list of per-recording metric dicts, skipping None."""
    vals = [d[key] for d in dicts if d.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


PAUSE_MARKER = re.compile(r"\((?:long )?pause\)", re.I)
LONG_MARKER = re.compile(r"\(long pause\)", re.I)


def pause_markers(ref_text, hyp_text, long_s=3.0):
    """Compare pauses when the ASR writes them as text, not timestamps.

    The human transcriber wrote "(4 seconds)"; a fine-tuned model writes
    "(pause)" or "(long pause)".  Neither side carries word timings, so
    pause_agreement() cannot be used - counts are all that can be
    compared, and only the long/short split carries duration.
    """
    ref = extract_annotated_pauses(ref_text)
    n_ref = len(ref)
    n_ref_long = sum(1 for d in ref if d >= long_s)
    n_hyp = len(PAUSE_MARKER.findall(hyp_text))
    n_hyp_long = len(LONG_MARKER.findall(hyp_text))
    return {"mk_pauses_ref": n_ref, "mk_pauses_hyp": n_hyp,
            "mk_long_ref": n_ref_long, "mk_long_hyp": n_hyp_long}
