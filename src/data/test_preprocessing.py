"""Tests that the preprocessing rules actually hold.

    python src/data/test_preprocessing.py

Every test uses a hand-written synthetic transcript, so this file can be run
and read by anyone on the team without access to the real corpus, which is
under a Data Use Agreement.

These are not decoration. The project's whole claim is that we *keep* the
disfluencies a standard pipeline throws away, so "we kept them" has to be
something we can demonstrate on demand rather than something we believe.
Each test below corresponds to one row of the policy table in
docs/1_data_standard.md.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import transcript_annotations as ann  # noqa: E402
import text_normalizer as norm  # noqa: E402
import transcript_features as tf  # noqa: E402

PASSED, FAILED = [], []


def check(name, condition, detail=""):
    (PASSED if condition else FAILED).append(name)
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"  -- {detail}" if detail and not condition else ""))


SAMPLE = ("Pat: I I um umm the bo_ boy (2 seconds) (laughs)\n"
          "Oth: are you sure?\n"
          "Pat: yes yes uh.")


def test_speaker_turns():
    print("\nSpeaker turns -- participant only")
    text, had_labels, n_other = tf.participant_only(SAMPLE)
    check("labelled transcript is detected", had_labels is True)
    check("the other speaker's turn is counted", n_other == 1, f"got {n_other}")
    check("the other speaker's words are removed", "are you sure" not in text)
    check("the participant's words are kept",
          "I I" in text and "yes yes" in text)
    check("an unlabelled transcript is returned untouched",
          tf.participant_only("just some words")[0] == "just some words")


def test_disfluencies_are_kept():
    print("\nDisfluencies -- kept, never cleaned away")
    text, _, _ = tf.participant_only(SAMPLE)
    check("repeated words survive", "I I" in text and "yes yes" in text)
    check("word fragments survive", "bo_" in text)
    normalized = norm.normalize(norm.strip_markup(text), keep_fillers=True)
    check("fillers survive normalisation", "um" in normalized.split())
    check("filler spellings are canonicalised ('umm' -> 'um')",
          normalized.split().count("um") == 2, normalized)
    stripped = norm.normalize(norm.strip_markup(text), keep_fillers=False)
    check("whisper_style() DELETES fillers (the behaviour we avoid)",
          "um" not in stripped.split())


def test_pauses():
    print("\nPauses")
    check("a timed pause is read as seconds",
          norm.extract_annotated_pauses("he said (2 seconds) nothing") == [2])
    check("'(N second)' singular is read too",
          norm.extract_annotated_pauses("(1 second)") == [1])
    check("'(5seconds)' without a space is read too",
          norm.extract_annotated_pauses("(5seconds)") == [5])
    f = tf.extract("a b (3 seconds) c (1 second) d", "CTD")
    check("pause count is right", f["CTD_pause_count"] == 2)
    check("total pause seconds is right", f["CTD_pause_total_s"] == 4)
    check("long pauses (>=3s) are counted separately", f["CTD_pause_long_count"] == 1)
    check("a measured pause is not flagged as imputed",
          f["CTD_pause_seconds_are_imputed"] == 0)
    g = tf.extract("a b (pause) c (long pause) d", "CTD")
    check("a durationless '(pause)' still counts as a pause",
          g["CTD_pause_count"] == 2)
    check("seconds imputed from '(pause)' ARE flagged as imputed",
          g["CTD_pause_seconds_are_imputed"] == 1,
          "this flag is what stops an invented second being averaged with a measured one")


def test_annotation_categories():
    print("\nAnnotation categories -- every bracket lands somewhere")
    cases = {
        "3 seconds": "duration_pause",
        "long pause": "pause_marker",
        "sighs": "non_speech_event",
        "hums": "non_speech_event",
        "clicks tongue": "non_speech_event",
        "buzzer sounds": "environment_event",      # the SFT task timer
        "dog barking": "environment_event",
        "Oth laughs": "other_speaker_event",
        "wife name": "redaction",
        "speaking in Spanish": "foreign_speech",
        "?": "unintelligible",
        "unclear": "unintelligible",
        "kinga?": "uncertain_word",
        "1 seconds]": "duration_pause",   # wrong bracket, duration still legible
        "seconds": "malformed",           # no number: nothing to recover
        "": "malformed",
    }
    for form, expected in cases.items():
        got, _ = ann.classify(form)
        check(f"({form or '<empty>'}) -> {expected}", got == expected, f"got {got}")


def test_markup_is_separated_from_speech():
    print("\nMarkup is separated from the words")
    text = "the boy (3 seconds) took (laughs) a cookie (buzzer sounds)"
    speech = ann.strip_to_speech(text)
    for marker in ("3 seconds", "laughs", "buzzer sounds"):
        check(f"'{marker}' is not in the lexical text", marker not in speech)
    check("the real words are all still there",
          speech.split() == ["the", "boy", "took", "a", "cookie"], speech)
    check("a redaction leaves one token behind, because a name was spoken",
          len(ann.strip_to_speech("my (wife name) said").split()) == 3)
    check("an uncertain word leaves its word behind",
          "kinga" in ann.strip_to_speech("she said (kinga?)"))


def test_event_counting():
    print("\nEvent counting -- whose noise was it?")
    f = tf.extract("a (laughs) b (buzzer sounds) c (Oth laughs) d", "CTD")
    check("the participant's own vocalisation counts as an event",
          f["CTD_event_count"] == 1, f"got {f['CTD_event_count']}")
    check("the task buzzer does NOT count as the participant's event",
          f["CTD_env_event_count"] == 1)
    check("another person's laugh does NOT count as the participant's event",
          f["CTD_other_speaker_event_count"] == 1)


def test_provenance_is_never_a_predictor():
    print("\nProvenance is recorded but never modelled")
    f = tf.extract(SAMPLE, "CTD")
    check("annotation_protocol is recorded", "CTD_annotation_protocol" in f)
    for col in ("CTD_had_speaker_labels", "CTD_other_turns",
                "CTD_annotation_protocol", "CTD_env_event_count"):
        check(f"{col} is in the provenance family",
              tf.group_of(col) == "provenance", f"got {tf.group_of(col)}")
    check("pause features are flagged protocol-dependent",
          tf.is_protocol_dependent("CTD_pause_rate"))
    check("lexical features are NOT flagged protocol-dependent",
          not tf.is_protocol_dependent("CTD_mattr"))


def test_mmse_never_appears():
    print("\nMMSE never becomes a feature")
    f = tf.extract(SAMPLE, "CTD")
    check("no feature name mentions MMSE",
          not any("mmse" in k.lower() for k in f))


def main():
    print("=" * 64)
    print("PREPROCESSING POLICY TESTS")
    print("=" * 64)
    for fn in (test_speaker_turns, test_disfluencies_are_kept, test_pauses,
               test_annotation_categories, test_markup_is_separated_from_speech,
               test_event_counting, test_provenance_is_never_a_predictor,
               test_mmse_never_appears):
        fn()
    print("\n" + "=" * 64)
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print("FAILED: " + ", ".join(FAILED))
        sys.exit(1)
    print("All preprocessing policy tests passed.")


if __name__ == "__main__":
    main()
