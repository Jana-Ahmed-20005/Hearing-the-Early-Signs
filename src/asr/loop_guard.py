"""Cut Whisper's degeneration loops without cutting real disfluency.

A model fine-tuned to transcribe verbatim will sometimes fall into a
repeat loop in silence: "phe, phe, phe ..." four hundred times.  Naive
cures - no_repeat_ngram_size, repetition_penalty - are worse than the
disease here, because genuine repetition is a clinical feature of this
corpus and we are paying GPU hours to keep it.

So the threshold is measured, not guessed.  Across all 1200 human
PROCESS-2 transcripts the longest run of one repeated token is 9
("er er er er er er er er er", a patient struggling in a fluency task),
the longest 2-gram run is 4 and the longest 3-gram run is 3.  In the
fine-tuned output the runs are either <= 7 or >= 17: nothing at all
lands in between.  The cut therefore sits in an empty band, not on a
tuned knob.

What happens at a loop is truncation, not repair: the text is cut where
the loop starts and the file is flagged.  A flagged file is a result in
its own right - how often verbatim fine-tuning degenerates, and on which
task - so it is recorded rather than quietly patched.
"""
import re

# human maximum + margin, per n-gram length
LIMITS = {1: 12, 2: 8, 3: 6}


def _key(w):
    """Compare words the way a reader would: ignore case and punctuation."""
    return re.sub(r"[^\w']+", "", w.lower())


def find_loop(words, limits=LIMITS):
    """Return the index where a degenerate run starts, or None.

    Scans the shortest n-gram first, so "a a a a" is reported as a
    unigram loop rather than a 2-gram one, and returns the earliest cut
    across all n so nothing downstream of a loop survives.
    """
    keys = [_key(w) for w in words]
    cut = None
    for n, limit in sorted(limits.items()):
        i = n
        start = 0
        run = 1
        while i + n <= len(keys):
            if keys[i:i + n] == keys[i - n:i]:
                if run == 1:
                    start = i - n
                run += 1
            else:
                if run >= limit and (cut is None or start < cut):
                    cut = start
                run = 1
            i += n
        if run >= limit and (cut is None or start < cut):
            cut = start
    return cut


def clean(text, limits=LIMITS):
    """Return (text, n_words_dropped).  Unchanged text means no loop."""
    words = text.split()
    cut = find_loop(words, limits)
    if cut is None:
        return text, 0
    return " ".join(words[:cut]), len(words) - cut
