"""Small checks for the read-only architecture review parser and support counts."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit_misc_tmp_scripts"))
from audit_architecture_readiness import class_support, parse_interval


def test_phrase_format_uses_duration_and_preserves_unfamiliar_flags():
    assert parse_interval("10\t0.5\t3\tGr") == (10, 0.5, 3, "Gr")
    assert parse_interval("10,2,3,Alap", ",") == (10, 2, 3, "Alap")
    for line in ["10\t2\t-3\tGr", "nan\t2\t3\tGr", "10\t2\t3", "0\tnan\t1\tGr"]:
        with pytest.raises(ValueError):
            parse_interval(line)


def test_support_counts_parents_and_known_artists_not_chunks():
    rows = [
        {
            "final_label": {"concept_id": "a", "name_canonical": "A"},
            "leakage_group": "same_parent",
            "principal_artist": {"mbid": "artist"},
        },
        {
            "final_label": {"concept_id": "a", "name_canonical": "A"},
            "leakage_group": "same_parent",
            "principal_artist": None,
        },
    ]
    result = class_support(rows)[0]
    assert result["assets"] == 2 and result["evidence_groups"] == 1
    assert (
        result["known_principal_artists"] == 1
        and result["unknown_principal_assets"] == 1
    )
