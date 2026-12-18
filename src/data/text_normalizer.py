"""Text normalisation for comparing ASR output against verbatim references.

WHY THIS FILE EXISTS
--------------------
Before you can say "the ASR got this wrong", both sides have to be written the
same way.  Is "The boy is taking cookies." the same as "the boy is taking
cookies"?  A normaliser decides.  Lecture 1 made the point that the normaliser
*is* the score: two labs can report different WERs on identical predictions
just by normalising differently.

For this project there is a second, sharper reason.  **Whisper's own official
normaliser deletes "um", "uh", "hmm" and "mm" outright.**  If we scored with
it, the fillers would vanish from both reference and hypothesis, WER would look
respectable, and the metric would be structurally blind to the exact thing we
are studying.  So we write our own, which keeps them — and we keep Whisper's
behaviour available as `whisper_style` purely to *demonstrate* the problem.
"""
import re
import unicodedata

# ---------------------------------------------------------------- filler set
# Spelling varies a lot across transcribers (um / umm / ummm / uhm ...).
# Map every variant onto a canonical form so counting is meaningful.
FILLER_CANON = {}
for canon, variants in {
    "um":  ["um", "umm", "ummm", "uhm", "uhmm", "hm", "mmm", "mm", "mmmm",
            "mmmmm", "mmmmmm", "mmmmmmm"],
    "uh":  ["uh", "uhh", "uhhh", "ah", "ahh", "ahhh", "eh", "ehh"],
    "er":  ["er", "err", "erm", "ermm", "erh", "uhr"],
    "hmm": ["hmm", "hmmm", "hmmmm"],
    "oh":  ["oh", "ooh"],
}.items():
    for v in variants:
        FILLER_CANON[v] = canon

FILLERS = set(FILLER_CANON)

# --------------------------------------------------------- PROCESS-2 markup
PAUSE_MARKUP  = re.compile(r"\(\s*\d+\s*\n?\s*seconds?\s*\)", re.I)
EVENT_MARKUP  = re.compile(r"\((?:sighs?|laughs?|tuts?|coughs?|sniffs?|"
                           r"breathes?|clears throat|buzzer sounds?|"
                           r"inaudible|unclear)\)", re.I)
UNINTELLIGIBLE = re.compile(r"\(\s*\?\s*\)")
ANY_PAREN     = re.compile(r"\([^)]*\)")
FRAGMENT      = re.compile(r"\b([a-z']+)_", re.I)

# Speaker labels. 65% of PROCESS-2 transcripts are turn-labelled:
#   Pat: = the participant,  Oth: = clinician / companion.
# The labels are not spoken words, and an Oth turn is not the participant's
# speech, so both must be handled before any feature is computed.
SPEAKER_TURN = re.compile(r"(?m)^[ \t]*(Pat|Oth)[ \t]*:")


def participant_only(text):
    """Keep just the participant's speech, and drop the turn labels.

    If the transcript is not turn-labelled it is returned unchanged (minus
    nothing), since in that case the whole file is the participant.
    Returns (text, had_labels, n_other_turns).
    """
    if not SPEAKER_TURN.search(text):
        return text, False, 0

    parts = SPEAKER_TURN.split(text)
    # parts = [preamble, spk, chunk, spk, chunk, ...]
    kept, n_other = [], 0
    if parts[0].strip():
        kept.append(parts[0])          # text before the first label
    for i in range(1, len(parts) - 1, 2):
        speaker, chunk = parts[i], parts[i + 1]
        if speaker == "Pat":
            kept.append(chunk)
        else:
            n_other += 1
    return " ".join(kept), True, n_other


def strip_markup(text, keep_fragments=True):
    """Remove transcriber markup, leaving only words that were spoken.

    NOTE ON THE DELIBERATE DIFFERENCE FROM annotations.strip_to_speech()
    --------------------------------------------------------------------
    transcript_annotations.py is the single source of truth for what a parenthetical
    MEANS, and transcript_features.py uses it: there, "(wife name)" leaves a
    token behind, because a name really was spoken and the word count would
    otherwise be wrong.

    This function is for the WER reference, and it drops that token on
    purpose. The ASR heard the real name and will write the real name; a
    placeholder would be scored as a substitution either way, and inventing
    a token the reference did not contain inflates the reference length.

    So: counting words -> annotations.strip_to_speech().
        scoring WER    -> this function.
    The difference is intended. It is not the old three-copies-of-one-regex
    bug, which was fixed by moving classification into transcript_annotations.py.

    Pause annotations, event tags and (?) are not speech, so they must go
    before any WER comparison -- the ASR had no way to produce them.
    Word fragments ("pe_") WERE spoken, so by default they are kept with the
    underscore removed.
    """
    t = PAUSE_MARKUP.sub(" ", text)
    t = EVENT_MARKUP.sub(" ", t)
    t = UNINTELLIGIBLE.sub(" ", t)
    t = ANY_PAREN.sub(" ", t)          # anything else in brackets
    t = FRAGMENT.sub(r"\1" if keep_fragments else " ", t)
    return t


def normalize(text, keep_fillers=True, canonicalise_fillers=True):
    """Our normaliser. Lower-cases, strips punctuation, KEEPS fillers.

    This is the one used for every number we report.
    """
    t = unicodedata.normalize("NFKC", text)
    t = t.lower()
    t = t.replace("’", "'").replace("‘", "'")
    t = re.sub(r"[^a-z'\s]", " ", t)       # drop digits & punctuation
    t = re.sub(r"\s+", " ", t).strip()

    toks = [w.strip("'") for w in t.split()]
    toks = [w for w in toks if w]

    out = []
    for w in toks:
        if w in FILLERS:
            if not keep_fillers:
                continue
            out.append(FILLER_CANON[w] if canonicalise_fillers else w)
        else:
            out.append(w)
    return " ".join(out)


def whisper_style(text):
    """Approximates Whisper's official normaliser, which DELETES fillers.

    Provided so we can show, with a number, how much of the clinically
    relevant signal a standard scoring pipeline silently discards.
    Never use this to produce a headline result.
    """
    return normalize(text, keep_fillers=False)


def reference_for_wer(text):
    """Turn a PROCESS-2 verbatim transcript into a WER reference."""
    return normalize(strip_markup(text))


def tokens(text):
    return text.split()


def count_fillers(text_normalised):
    """Canonical filler counts in already-normalised text."""
    c = {}
    for w in text_normalised.split():
        if w in ("um", "uh", "er", "hmm", "oh"):
            c[w] = c.get(w, 0) + 1
    return c


def extract_annotated_pauses(text):
    """Pause durations (seconds) the human transcriber wrote down."""
    return [int(n) for n in
            re.findall(r"\(\s*(\d+)\s*\n?\s*seconds?\s*\)", text, re.I)]
