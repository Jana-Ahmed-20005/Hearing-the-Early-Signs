"""One place that decides what every parenthetical in a transcript MEANS.

WHY THIS FILE EXISTS
--------------------
Before this module, three different files each had their own regex for
"(sighs)" and friends: normalizer.EVENT_MARKUP, transcript_features.EVENT_RE,
and a third copy in the exploration code.  They did not agree, so the
same transcript produced a different event count depending on which file you
asked, and anything the regexes missed silently fell into "unknown" and was
never looked at again.

The full inventory of parenthetical forms actually present in PROCESS-2 was
pulled out and read (see docs/4_annotation_types.md).  Every form below is a
form that really occurs; nothing here is speculative.

CATEGORIES AND WHY EACH ONE MATTERS
-----------------------------------
duration_pause      "(3 seconds)"  - a pause the transcriber timed.  Carries a
                    number, so it can become pause_total_s.
pause_marker        "(pause)" / "(long pause)" - a pause with NO duration.
                    PROCESS-2 humans never write these (verified: 0 of 1200
                    files); a fine-tuned ASR does, because it has no clock.
                    Keeping the categories apart is what stops an imputed
                    second from being averaged with a measured one.
non_speech_event    laughs, sighs, coughs, hums, tongue clicks... Produced by
                    the participant's own vocal tract.  A legitimate feature.
environment_event   phone ringing, dog barking, mouse click.  NOT the
                    participant.  Counting these as vocal events was a real
                    bug: a participant whose phone rang looked more disfluent.
other_speaker_event "(Oth laughs)".  Somebody else entirely.  Must never enter
                    the participant's features, and its presence is evidence
                    about speaker attribution.
redaction           "(wife name)", "(Oth name)" - a proper noun removed for
                    anonymisation.  A word WAS spoken here, so it counts as
                    one token; treating it as markup under-counts the
                    participant's output.
foreign_speech      "(speaking in Spanish)".  Speech that exists but was not
                    transcribed, so word counts for that stretch are missing,
                    not zero.  Flagged so those recordings can be excluded
                    from lexical analyses.
unintelligible      "(?)", "(unclear)", "(inaudible)".  Speech that happened
                    and could not be recovered - same caveat as above.
uncertain_word      "(kinga?)", "(not?)" - the transcriber's best guess at a
                    word.  A word was spoken; it just may be the wrong one.
malformed           Markup broken by a typo, where the information CANNOT be
                    recovered: "(seconds)" with no number, "()" empty, or a
                    bracket that was never closed.  Reported so the count is
                    known rather than hidden.
                    A typo we CAN read through is not malformed: "(1 seconds]"
                    has the wrong closing bracket but the duration is
                    unambiguous, so it is read as a 1-second pause. Throwing
                    away a legible measurement to punish a typo would be the
                    worse error.

RULE: every form lands in exactly one category and `unknown` must stay empty.
If PROCESS-2 is ever re-released, run docs/4_annotation_types.md's command
again and extend the tables below -- do not add a regex somewhere else.
"""
from __future__ import annotations

import re

PAREN_RE = re.compile(r"\(([^)]*)\)")

# -------------------------------------------------------------- categories
# PROCESS-2 writes whole seconds: "(3 seconds)". DementiaNet writes tenths:
# "[PAUSE 1.2s]". Rounding 1.2 to 1 would move pauses across the 1-second
# threshold the whole project counts on, so the fraction is kept and the
# duration comes back as a float. The trailing "]" is tolerated because a
# handful of PROCESS-2 transcripts close the bracket wrongly and the duration
# is still legible; discarding a readable measurement over a typo is the
# worse error.
DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\]?$")
PAUSE_MARKER_RE = re.compile(r"^(?:long\s+)?pause$")

#: Vocalisations made by the participant themselves.
NON_SPEECH_EVENTS = {
    "sighs", "sigh", "laughs", "laugh", "laughter", "tuts", "tut",
    "coughs", "cough", "sniffs", "sniff", "breathes", "breathe",
    "breathing", "breathes out", "loud breathing", "clears throat",
    "clear throat", "hums", "hum", "humming", "whistling", "whistles",
    "whistles through teeth", "clicks tongue", "clicking tongue",
    "click tongue", "smile", "smiles", "whispering", "mumbling",
    "swallows", "yawns", "sniffles",
    # From DementiaNet, via dementianet_markup.translate(). Same thing the
    # list above describes -- a noise the speaker made -- so it belongs here
    # rather than in a second vocabulary that would drift from this one.
    "groans", "groan", "grunts", "grunt", "hoarse voice",
}

#: Noises in the room.  NOT produced by the participant.
ENVIRONMENT_EVENTS = {
    "buzzer sounds", "buzzer sound", "buzzer", "phone ringing",
    "phone stops ringing", "phone", "mobile phone alert", "noise",
    "alert sound on computer", "mouse click", "dog barking",
    "roaring sound", "background noise", "door", "knock",
}

#: Speech by somebody who is not the participant.
OTHER_SPEAKER_RE = re.compile(r"\b(?:oth|int\d*|interviewer|clinician|other person)\b", re.I)

#: An anonymised proper noun; a real word was spoken here.
REDACTION_RE = re.compile(r"\bnames?\b", re.I)

FOREIGN_RE = re.compile(r"\b(?:speaking|singing|speaks|sings)\b.*\bin\b|\bin\s+(?:spanish|french|german|polish|italian|welsh|urdu|arabic)\b", re.I)

UNINTELLIGIBLE = {"?", "inaudible", "unclear", "unintelligible", "indistinct",
                  "cutoff", "cut off", "ap"}

#: "(kinga?)" - transcriber's uncertain rendering of a real word.
UNCERTAIN_WORD_RE = re.compile(r"^[a-z''\-\s]{1,40}\?$", re.I)

#: Categories whose content is a word the participant actually said, and which
#: therefore contribute one token to the participant's word count.
WORD_BEARING = {"redaction", "uncertain_word"}

#: Categories that are evidence a second speaker is present in the recording.
OTHER_SPEAKER_EVIDENCE = {"other_speaker_event"}

#: Categories that mean "speech happened here but we do not have the words".
#: Lexical measures (MATTR, TTR, content ratio) are undercounted when these
#: are frequent, so recordings with many of them get a quality flag.
SPEECH_NOT_TRANSCRIBED = {"foreign_speech", "unintelligible"}


def classify(item: str):
    """Classify one parenthetical's inner text.

    Returns (category, duration_seconds_or_None).
    `item` is the text BETWEEN the brackets, without the brackets.
    """
    n = re.sub(r"\s+", " ", item.strip().lower())
    n = n.replace("’", "'").replace("‘", "'")

    if not n:
        return "malformed", None

    m = DURATION_RE.match(n)
    if m:
        v = float(m.group(1))
        return "duration_pause", int(v) if v.is_integer() else v
    if PAUSE_MARKER_RE.match(n):
        return "pause_marker", None

    # Other-speaker first: "(Oth laughs)" is an Oth event, not a laugh of ours.
    if OTHER_SPEAKER_RE.search(n):
        if REDACTION_RE.search(n):
            return "other_speaker_event", None      # "(Oth name)": not our word
        return "other_speaker_event", None

    if REDACTION_RE.search(n):
        return "redaction", None
    if FOREIGN_RE.search(n):
        return "foreign_speech", None
    if n in NON_SPEECH_EVENTS:
        return "non_speech_event", None
    if n in ENVIRONMENT_EVENTS:
        return "environment_event", None
    if n in UNINTELLIGIBLE:
        return "unintelligible", None

    # A quoted stretch of speech from a recording/TV, e.g.
    # (recorded voice "it's ten hours.") - not the participant speaking.
    if "recorded voice" in n or "tv" in n.split():
        return "environment_event", None

    # Markup that lost a bracket, or a duration whose number was dropped:
    # "(laughs ... um (1 second", "(1 seconds]", "(seconds)".  A pause happened
    # but its length is unrecorded, so it cannot become a measured second.
    if re.search(r"\d+\s*seconds?", n) or n in {"seconds", "second"}:
        return "malformed", None

    if UNCERTAIN_WORD_RE.match(n):
        return "uncertain_word", None

    return "unknown", None


def audit(text: str):
    """Classify every parenthetical in one transcript.

    Returns a dict: category -> count, plus 'durations' (list of ints) and
    'forms_unknown' (list of the raw strings that fell through, so they can be
    added to the tables above rather than silently ignored).
    """
    counts, durations, unknown = {}, [], []
    for item in PAREN_RE.findall(text):
        cat, dur = classify(item)
        counts[cat] = counts.get(cat, 0) + 1
        if dur is not None:
            durations.append(dur)
        if cat == "unknown":
            unknown.append(item.strip())
    return {"counts": counts, "durations": durations, "forms_unknown": unknown}


#: Categories removed from the text before words are counted.  Everything NOT
#: in this set leaves a token behind (see WORD_BEARING).
MARKUP_ONLY = {
    "duration_pause", "pause_marker", "non_speech_event", "environment_event",
    "other_speaker_event", "foreign_speech", "unintelligible", "malformed",
    "unknown",
}


def strip_to_speech(text: str, keep_word_bearing: bool = True):
    """Remove markup, leaving the words the participant actually said.

    Redactions and uncertain words become a single placeholder token so the
    word count stays right; everything else is deleted.
    """
    def repl(m):
        cat, _ = classify(m.group(1))
        if keep_word_bearing and cat in WORD_BEARING:
            return " xname " if cat == "redaction" else f" {m.group(1).strip().rstrip('?')} "
        return " "
    return re.sub(r"\s+", " ", PAREN_RE.sub(repl, text)).strip()
