"""Percent units must come from cited, typed measurements rather than confidence."""

import pytest
from meikural.orchestrator import Final, verify_final


@pytest.fixture
def evidence():
    return {
        "E1": {
            "tool": "pitch_contour",
            "result": {
                "status": "ok",
                "measurements": {"voiced_proxy_fraction": 0.8047978332366028},
            },
        }
    }


def report(text):
    return Final(
        type="finalise",
        status="insufficient_evidence",
        conclusion=text,
        candidates=[],
        evidence_ids=["E1"],
        limitations=[],
    )


@pytest.mark.parametrize(
    "text",
    [
        "80% voiced proxy coverage",
        "80.48% voiced proxy coverage",
        "0.8048 voiced proxy fraction",
    ],
)
def test_grounded_measurement_can_be_correctly_rounded(text, evidence):
    value = report(text)
    assert verify_final(value, evidence)["numeric_claims_checked"]
    assert value.conclusion == text


@pytest.mark.parametrize(
    "text",
    [
        "80% confident this is Yaman",
        "80% voiced proxy coverage and 80% confidence",
        "80.0% voiced proxy coverage",
        "99% voiced proxy coverage",
    ],
)
def test_confidence_and_incorrect_measurements_stay_blocked(text, evidence):
    with pytest.raises(ValueError):
        verify_final(report(text), evidence)


def test_book_text_is_not_a_typed_voicing_measurement(evidence):
    evidence["E1"]["tool"] = "search_corpus"
    with pytest.raises(ValueError):
        verify_final(report("80% voiced proxy coverage"), evidence)


def test_percentage_needs_its_cited_evidence(evidence):
    value = report("80% voiced proxy coverage")
    value.evidence_ids = []
    with pytest.raises(ValueError):
        verify_final(value, evidence)


def test_timestamp_range_does_not_turn_the_end_negative():
    value = report("Measured interval 120-240s.")
    assert verify_final(value, {"E1": {"arguments": {"start": 120, "end": 240}}})[
        "numeric_claims_checked"
    ]
    with pytest.raises(ValueError):
        verify_final(report("Measured value -240."), {"E1": {"value": 240}})
