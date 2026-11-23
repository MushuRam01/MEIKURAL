import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/audit_misc_tmp_scripts"))
spec = importlib.util.spec_from_file_location(
    "merge_sources", ROOT / "AI_system/audit_misc_tmp_scripts/merge_sources.py"
)
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)


def test_parse_preserves_parent_video_and_rejects_paths():
    assert merge.parse_clip_name("Jog/train_[AbCdEfGh_12]_chunk3.mp3") == (
        "Jog",
        "train",
        "AbCdEfGh_12",
        3,
    )
    for name in ["../Jog/train_[AbCdEfGh_12]_chunk3.mp3", "Jog/train_bad.mp3"]:
        with pytest.raises(ValueError):
            merge.parse_clip_name(name)


def test_subclip_at_arbitrary_offset_with_small_bit_errors():
    cfg = json.loads((ROOT / "AI_system/configs/merge_sources.json").read_text())
    rng = np.random.default_rng(2026)
    reference = rng.integers(0, 2**32, 2400, dtype=np.uint32)
    query = reference[1371:1671].copy()
    query[::3] ^= np.uint32(1)
    inverted = defaultdict(list)
    for pos, word in enumerate(reference):
        for shift in (0, 8, 16):
            inverted[(shift, (int(word) >> shift) & 65535)].append((0, pos))
    matches = merge.find_subclip(query, [reference], inverted, cfg)
    assert len(matches) == 1
    assert matches[0]["reference_offset_frames"] == 1371
    assert matches[0]["bit_error"] < 0.02
    unrelated = rng.integers(0, 2**32, 300, dtype=np.uint32)
    assert merge.find_subclip(unrelated, [reference], inverted, cfg) == []


def test_test_protection_propagates_to_parent_and_cross_source_match():
    rows = [
        {
            "inventory_id": "test",
            "source_split": "test",
            "parent_recording_id": "youtube:a",
        },
        {
            "inventory_id": "same-video",
            "source_split": "train",
            "parent_recording_id": "youtube:a",
        },
        {
            "inventory_id": "saraga",
            "source_split": None,
            "parent_recording_id": "saraga:b",
        },
        {
            "inventory_id": "other",
            "source_split": "train",
            "parent_recording_id": "youtube:c",
        },
    ]
    merged = merge.group_and_protect(rows, [{"a": "same-video", "b": "saraga"}])
    assert [r["data_role"] for r in merged] == ["evaluation_only"] * 3 + [
        "learning_pool"
    ]
    assert all(
        not r["eligible_for_fitting"] and not r["eligible_for_reference_index"]
        for r in merged
    )
    assert merged[0]["leakage_group"] == merged[2]["leakage_group"]
