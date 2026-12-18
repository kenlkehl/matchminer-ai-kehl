"""Fitting a patient summary into TrialSpace's input by truncating the middle of its treatment history (fabricated
summaries; a word count stands in for the encoder's tokenizer)."""

from __future__ import annotations

from matchminer_ai.patients.summary_fit import (
    EXTENT_TRUNCATED,
    HISTORY_TRUNCATED,
    fit_patient_summary,
    history_sections,
)


def words(text: str) -> int:
    return len(text.split())


HEAD = ["Age: 70", "Sex: Male", "Cancer type: Lung cancer"]          # 8 words
REGIMENS = [f"# r{i} x x" for i in range(1, 7)]                        # 4 words each, 24 in all
SUMMARY = "\n".join([*HEAD, "Treatment history:", *REGIMENS])          # 34 words; the marker line is 2


def test_a_summary_within_the_limit_is_unchanged():
    fitted = fit_patient_summary(SUMMARY, words, 34)
    assert fitted == (SUMMARY, 0, 0, True)


def test_the_fewest_middle_lines_are_replaced_by_one_marker_line():
    fitted = fit_patient_summary(SUMMARY, words, 30)                  # 34 - 4r + 2 <= 30: r = 2
    assert fitted.text == "\n".join([*HEAD, "Treatment history:", "# r1 x x", "# r2 x x", HISTORY_TRUNCATED,
                                     "# r5 x x", "# r6 x x"])
    assert (fitted.removed_lines, fitted.fits) == (2, True)


def test_an_odd_number_of_kept_lines_keeps_one_more_recent_line():
    fitted = fit_patient_summary(SUMMARY, words, 26)                  # r = 3: one line kept before, two after
    assert fitted.text.splitlines()[4:] == ["# r1 x x", HISTORY_TRUNCATED, "# r5 x x", "# r6 x x"]


def test_the_first_and_last_regimens_stay_when_nothing_fits():
    fitted = fit_patient_summary(SUMMARY, words, 10)
    assert fitted.text.splitlines()[3:] == ["Treatment history:", "# r1 x x", HISTORY_TRUNCATED, "# r6 x x"]
    assert (fitted.removed_lines, fitted.fits) == (4, False)


def test_a_history_on_one_line_is_left_to_the_encoders_cut():
    text = "\n".join([*HEAD, "Treatment history: " + " ".join(REGIMENS)])
    assert fit_patient_summary(text, words, 10) == (text, 0, 0, False)


def test_the_section_ends_at_a_blank_line_and_the_text_after_it_is_kept():
    text = SUMMARY + "\n\nOther relevant history:\nECOG 1"
    sections = history_sections(text.split("\n"))
    assert sections == [(4, 10)]
    fitted = fit_patient_summary(text, words, 35)
    assert fitted.text.endswith("# r6 x x\n\nOther relevant history:\nECOG 1") and HISTORY_TRUNCATED in fitted.text


def test_the_longest_history_is_shortened_first_then_the_next():
    first = ["Cancer type: Breast cancer", "Treatment history:", "# a1 y y", "# a2 y y", "# a3 y y"]
    second = ["Cancer type: Lung cancer", "Treatment history:", *REGIMENS]
    text = "\n".join([*first, "", *second])                            # 4 + 2 + 12 + 4 + 2 + 24 = 48 words
    fitted = fit_patient_summary(text, words, 42)                     # the lung history alone: r = 2
    assert fitted.text.split("\n")[:5] == first
    assert fitted.text.count(HISTORY_TRUNCATED) == 1 and fitted.removed_lines == 2
    fitted = fit_patient_summary(text, words, 32)                     # lung cut to 2 lines (48 - 16 + 2 = 34), breast by 1
    lines = fitted.text.split("\n")
    assert fitted.fits and fitted.text.count(HISTORY_TRUNCATED) == 2
    assert lines[2:5] == ["# a1 y y", HISTORY_TRUNCATED, "# a3 y y"]
    assert lines[-3:] == ["# r1 x x", HISTORY_TRUNCATED, "# r6 x x"]


def test_fit_patient_texts_counts_what_it_changed(monkeypatch):
    from matchminer_ai.embedding import inference

    monkeypatch.setattr(inference, "_token_counter", lambda config, side: lambda texts: [words(t) for t in texts])
    monkeypatch.setattr(inference, "_side_prompt", lambda config, side: "")
    monkeypatch.setattr(inference, "_SPECIAL_TOKEN_ROOM", 0)         # with words for tokens, bytes cannot prove a fit
    one_line = "\n".join([*HEAD, "Treatment history: " + " ".join(REGIMENS)])
    texts, counts = inference.fit_patient_texts(["short", SUMMARY, one_line], embedding_config={"max_seq_length": 30})
    assert texts[0] == "short" and HISTORY_TRUNCATED in texts[1] and texts[2] == one_line
    assert counts == {"texts": 3, "over_limit": 2, "fitted": 1, "cut_at_end": 1, "lines_removed": 2,
                      "extent_shortened": 0, "extent_words_removed": 0, "limit": 30}


EXTENT = "Current extent: " + " ".join(f"w{i}" for i in range(200))    # 202 words
LONG_EXTENT = "\n".join(["Age: 70", EXTENT, "Treatment history:", *REGIMENS])  # 2 + 202 + 2 + 24 = 230 words


def test_when_the_history_is_not_enough_the_whole_history_stays_and_the_extent_is_shortened():
    fitted = fit_patient_summary(LONG_EXTENT, words, 150)              # history at most: 216; 232 - w <= 150: w = 82
    lines = fitted.text.split("\n")
    kept = [f"w{i}" for i in range(59)] + [EXTENT_TRUNCATED] + [f"w{i}" for i in range(141, 200)]
    assert lines[1] == "Current extent: " + " ".join(kept)
    assert lines[2:] == ["Treatment history:", *REGIMENS]
    assert (fitted.removed_lines, fitted.removed_words, fitted.fits) == (0, 82, True)


def test_then_the_extent_at_its_minimum_and_the_fewest_history_lines():
    fitted = fit_patient_summary(LONG_EXTENT, words, 90)               # extent at most (136 words): 96; r = 2
    lines = fitted.text.split("\n")
    assert len(lines[1].split()) == 2 + 64 + 2
    assert lines[3:] == ["# r1 x x", "# r2 x x", HISTORY_TRUNCATED, "# r5 x x", "# r6 x x"]
    assert (fitted.removed_lines, fitted.removed_words, fitted.fits) == (2, 136, True)
    fitted = fit_patient_summary(LONG_EXTENT, words, 10)               # nothing fits: both at most
    assert (fitted.removed_lines, fitted.removed_words, fitted.fits) == (4, 136, False)


def test_an_extent_over_lines_keeps_its_line_breaks_and_a_short_extent_is_never_cut():
    text = "\n".join(["Current extent:", " ".join(f"a{i}" for i in range(50)), " ".join(f"b{i}" for i in range(50)),
                      "Biomarkers: none"])                              # 2 + 100 + 2 = 104 words
    fitted = fit_patient_summary(text, words, 80)                       # 106 - w <= 80: w = 26
    lines = fitted.text.split("\n")
    assert lines[0] == "Current extent:" and lines[1].startswith("a0 a1") and lines[-1] == "Biomarkers: none"
    assert EXTENT_TRUNCATED in fitted.text and fitted.text.rstrip().endswith("b49\nBiomarkers: none")
    assert fitted.removed_words == 26 and fitted.fits
    short = "\n".join(["Current extent: " + " ".join(f"c{i}" for i in range(60)), "Biomarkers: none"])
    assert fit_patient_summary(short, words, 20) == (short, 0, 0, False)
