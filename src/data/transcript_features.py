"""Disfluency / timing / lexical features from a transcript (P2 branch).

The PROCESS-2 transcripts are verbatim: fillers are written out, pauses are
annotated by the transcriber as "(N seconds)", word fragments end in "_", and
non-speech events appear in parentheses.  This module turns one transcript
into a feature vector describing HOW the person spoke, not what they said.

The same function is used on ASR output, so that human-transcript features and
ASR-transcript features are produced by identical code and are comparable.

WHAT CHANGED IN THIS VERSION, AND WHY
-------------------------------------
1. Annotation classification moved to transcript_annotations.py.  Previously this file,
   text_normalizer.py and the exploration code each had their own event regex,
   and they disagreed, so `event_count` depended on which file you asked.

2. `event_count` now means *the participant's own vocalisations only*.
   "(buzzer sounds)" (108 occurrences - it is the SFT task timer), phones
   ringing and a dog barking used to be counted as if the participant had made
   them.  They are now `env_event_count`, a separate column.  This CHANGES the
   value of `event_count` relative to earlier runs; earlier numbers in
   STATUS.md were computed with the old definition.

3. "(Oth laughs)" is now `other_speaker_event_count`, not an event of ours.

4. Redactions "(wife name)" and uncertain words "(kinga?)" now leave a token
   behind instead of vanishing, because a word really was spoken there.

5. New quality columns (`foreign_speech_count`, `unintelligible`,
   `malformed_annotation_count`) make "speech we could not read" visible
   instead of silently deflating word counts.

6. `annotation_protocol` and `pause_seconds_are_imputed` are recorded on every
   row.  See docs/3_confound_report.md: PROCESS-2 was transcribed under two
   different conventions, one of which annotates no pauses at all, and the two
   are not evenly spread across diagnoses.  Any pause feature taken from a
   human transcript is therefore partly a measurement of the transcriber.
   The column exists so that fact can never be forgotten downstream.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcript_annotations as ann  # noqa: E402

# Speaker labels: "Pat:" is the participant, "Oth:" a clinician or companion.
# 777 of 1200 PROCESS-2 transcripts are turn-labelled; 69 contain an Oth turn.
# Those turns are somebody else's speech and must not enter the participant's
# features; the labels themselves are not spoken words either.
# Speaker turns are owned by text_normalizer: the regex and the rule for
# keeping only the participant's speech live there, and this module imports
# them. Both used to carry their own copy -- the same function with a
# different docstring -- and two copies of one rule is one bug fix away from
# giving two different answers, which is the failure this project is about.
from text_normalizer import SPEAKER_TURN, participant_only   # noqa: E402,F401

MARKER_RE = re.compile(r"\((?:long )?pause\)", re.I)
MARKER_LONG_RE = re.compile(r"\(long pause\)", re.I)
MARKER_SHORT_S = 1        # median human-written duration, < 3 s
MARKER_LONG_S = 4         # median human-written duration, >= 3 s
FRAGMENT_RE = re.compile(r"\b[a-z]{1,}_", re.I)      # "pe_", "poo_"

FILLERS = {"um", "umm", "ummm", "uh", "uhh", "uhm", "er", "err", "erm", "erh",
           "mm", "mmm", "hmm", "hm", "ah", "ahh", "eh", "oh"}

# words that carry little content; used for the content-word ratio
FUNCTION_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "by", "for", "with", "from", "is", "are", "was", "were", "be", "been",
    "being", "am", "it", "its", "this", "that", "these", "those", "there",
    "here", "he", "she", "they", "we", "i", "you", "him", "her", "them", "us",
    "his", "hers", "their", "our", "my", "your", "as", "so", "then", "than",
    "not", "no", "yes", "do", "does", "did", "have", "has", "had", "will",
    "would", "can", "could", "should", "may", "might", "must", "s", "t",
}


def _tokens(text):
    """Lower-cased word tokens, with markup resolved by transcript_annotations.py."""
    clean = ann.strip_to_speech(text, keep_word_bearing=True)
    return [w for w in re.findall(r"[a-z']+_?", clean.lower()) if w]


def mattr(tokens, window=25):
    """Moving-average type-token ratio: lexical diversity, length-robust."""
    toks = [t for t in tokens if t not in FILLERS]
    if len(toks) < window:
        return len(set(toks)) / len(toks) if toks else 0.0
    ratios = [len(set(toks[i:i + window])) / window
              for i in range(len(toks) - window + 1)]
    return sum(ratios) / len(ratios)


def extract(text, task):
    """Return a dict of features for one transcript.

    Only the participant's own speech is used where speaker labels allow it.
    Keys are prefixed with `task` so that the three tasks can sit side by side
    in one participant row.
    """
    text, had_labels, n_other = participant_only(text)

    audit = ann.audit(text)
    counts = audit["counts"]
    pauses = list(audit["durations"])

    marker_total = len(MARKER_RE.findall(text))
    marker_long = len(MARKER_LONG_RE.findall(text))
    imputed = False
    if not pauses and marker_total:
        # A fine-tuned ASR writes "(pause)" / "(long pause)" instead of a
        # duration, because it has no clock.  Give each marker the median
        # duration the human transcribers wrote for that class across all
        # 1200 PROCESS-2 transcripts, so the same feature code produces
        # comparable - not identical - numbers from either source.  Counts
        # are real; seconds are an imputation, and every feature built on
        # them (pause_total_s, pause_mean_s, pause_max_s) inherits that.
        # `pause_seconds_are_imputed` records which it was.
        pauses = ([MARKER_LONG_S] * marker_long
                  + [MARKER_SHORT_S] * (marker_total - marker_long))
        imputed = True

    fragments = len(FRAGMENT_RE.findall(ann.PAREN_RE.sub(" ", text)))

    toks = _tokens(text)
    n_tok = len(toks)
    words = [t for t in toks if t not in FILLERS]      # real words only
    n_words = len(words) or 1

    fillers = [t for t in toks if t in FILLERS]
    reps = sum(1 for i in range(len(words) - 1) if words[i] == words[i + 1])
    content = [w for w in words if w not in FUNCTION_WORDS]

    # the transcript has no audio clock; total pause time is our best proxy
    # for how much of the response was silence
    pause_total = float(sum(pauses))

    # Pauses are annotated at all only under one of the two transcription
    # conventions.  Recording which one produced this row is what lets the
    # modelling stage avoid learning the convention instead of the patient.
    protocol = "labelled_rich" if had_labels else "unlabelled_sparse"

    f = {
        "n_words":          float(n_words),
        "n_tokens":         float(n_tok),
        # --- disfluency ---
        "filler_count":     float(len(fillers)),
        "filler_rate":      len(fillers) / n_words * 100.0,
        "fragment_count":   float(fragments),
        "fragment_rate":    fragments / n_words * 100.0,
        "repetition_count": float(reps),
        "repetition_rate":  reps / n_words * 100.0,
        "unintelligible":   float(counts.get("unintelligible", 0)),
        # --- pauses (transcriber-annotated) ---
        "pause_count":      float(len(pauses)),
        "pause_rate":       len(pauses) / n_words * 100.0,
        "pause_total_s":    pause_total,
        "pause_mean_s":     (pause_total / len(pauses)) if pauses else 0.0,
        "pause_max_s":      float(max(pauses)) if pauses else 0.0,
        "pause_long_count": float(sum(1 for p in pauses if p >= 3)),
        # --- events: the participant's own vocalisations only ---
        "event_count":      float(counts.get("non_speech_event", 0)),
        # --- lexical ---
        "mattr":            mattr(toks),
        "ttr":              len(set(words)) / n_words,
        "content_ratio":    len(content) / n_words,
        "unique_words":     float(len(set(words))),
        # --- quality: speech that happened but was not transcribed ---
        "foreign_speech_count":       float(counts.get("foreign_speech", 0)),
        "uncertain_word_count":       float(counts.get("uncertain_word", 0)),
        "redaction_count":            float(counts.get("redaction", 0)),
        "malformed_annotation_count": float(counts.get("malformed", 0)),
        "unknown_annotation_count":   float(counts.get("unknown", 0)),
        # --- provenance, NOT predictors ---
        "env_event_count":            float(counts.get("environment_event", 0)),
        "other_speaker_event_count":  float(counts.get("other_speaker_event", 0)),
        "pause_marker_count":         float(marker_total),
        "pause_seconds_are_imputed":  float(imputed),
        "had_speaker_labels":         float(had_labels),
        "other_turns":                float(n_other),
        "annotation_protocol":        protocol,
    }
    return {f"{task}_{k}": v for k, v in f.items()}


FEATURE_GROUPS = {
    "disfluency": ("filler_", "fragment_", "repetition_", "unintelligible"),
    "pause":      ("pause_count", "pause_rate", "pause_total", "pause_mean",
                   "pause_max", "pause_long"),
    "lexical":    ("mattr", "ttr", "content_ratio", "unique_words", "n_words",
                   "n_tokens"),
    "event":      ("event_count",),
    # Transcription quality: how much speech we could NOT read.  Not a
    # clinical signal; used to decide whether a recording's lexical features
    # are trustworthy.
    "quality":    ("foreign_speech_count", "uncertain_word_count",
                   "redaction_count", "malformed_annotation_count",
                   "unknown_annotation_count"),
    # NOT predictors. These describe how the transcriber worked, not how the
    # participant spoke. They are computed only so we can test whether they
    # correlate with diagnosis -- if they did, any model using them would be
    # exploiting an annotation artefact rather than a clinical signal.
    # docs/3_confound_report.md shows that they DO, which is why the pause
    # family is flagged unsafe for cross-protocol modelling.
    "provenance": ("had_speaker_labels", "other_turns", "annotation_protocol",
                   "pause_marker_count", "pause_seconds_are_imputed",
                   "env_event_count", "other_speaker_event_count"),
}

#: families excluded from every model; see note above.
EXCLUDED_GROUPS = {"provenance"}

#: Families whose values depend on WHICH transcription convention produced the
#: transcript, and which therefore must not be compared across the two
#: PROCESS-2 protocols without controlling for protocol.  See
#: docs/3_confound_report.md for the measurements behind this list.
PROTOCOL_DEPENDENT_GROUPS = {"pause", "event"}


def _family(bare):
    for g, prefixes in FEATURE_GROUPS.items():
        if any(bare.startswith(p) for p in prefixes):
            return g
    return None


def group_of(name):
    """Which feature family a column belongs to (for ablations).

    Columns are prefixed with whatever unit produced them: PROCESS-2 uses its
    three task names, a corpus with no task structure uses one neutral
    prefix. Rather than list the prefixes -- the list was CTD/PFT/SFT, and a
    second corpus made every one of its columns fall through to "other",
    which quietly turned provenance into a predictor -- the name is tried
    whole and then with its first segment removed.
    """
    return _family(name) or _family(name.split("_", 1)[-1]) or "other"


def is_protocol_dependent(name):
    """True if this feature is contaminated by the transcription convention."""
    return group_of(name) in PROTOCOL_DEPENDENT_GROUPS
