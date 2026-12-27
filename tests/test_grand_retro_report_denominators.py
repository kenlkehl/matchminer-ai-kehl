"""The report names the denominator behind its rates (synthetic counts only)."""

from matchminer_ai.evaluation.grand_retro import guideline_report as gr
from matchminer_ai.evaluation.grand_retro import report as rp


def test_percent_never_rounds_to_zero_or_one_hundred():
    assert rp._pct(0.9999) == "99.99%"
    assert rp._pct(1.0) == "100.0%"
    assert rp._pct(0.00004) == "0.004%"
    assert rp._pct(0.0) == "0.0%"
    assert rp._pct(0.5) == "50.0%"


def test_call_accuracy_gives_each_rate_its_counts():
    text = rp._call_accuracy({"tp": 30, "fp": 70, "fn": 10, "tn": 890})
    assert "sensitivity 75.0% (Yes at 30 of the 40 timepoints followed by a new treatment start)" in text
    assert "specificity 92.7% (No at 890 of the 960 not followed by one)" in text
    assert "PPV 30.0% (30 of the 100 Yes calls" in text
    assert "NPV 98.9% (890 of the 900 No calls" in text


def test_late_enrollment_note_states_the_part_in_the_denominator():
    s = {"all": {"enrolled_any_90d": {"events": 50}}, "new_treatment_started": {"enrolled_any_90d": {"events": 20}}}
    note = rp._late_enrollment_note(s, 90)
    assert "holds 20 of the 50 timepoints followed by an enrollment within 90 days" in note
    assert rp._late_enrollment_note({}, 90) == ""


def test_guideline_scored_timepoints_name_their_overlap():
    text = gr._scored_text({"timepoints": 120, "new_tx_timepoints": 100, "fidelity_timepoints": 30})
    assert text == ("(the 100 followed by a new treatment start and the 30 of the distillation-fidelity sample, 10 of "
                    "them in both)")


def test_verdict_agreement_names_the_checked_count():
    s = {"verdicts": {"listed": {"no_trial": 5, "trial": 1}, "unreadable": {"no_trial": 2, "trial": 0}}}
    assert gr._checked_text(s) == " (of the 8 checked)"
    assert gr._checked_text({}) == ""
