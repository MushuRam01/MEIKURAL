import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/audit_misc_tmp_scripts"))
spec = importlib.util.spec_from_file_location(
    "dataset_view", ROOT / "AI_system/audit_misc_tmp_scripts/build_dataset_view.py"
)
view = importlib.util.module_from_spec(spec)
spec.loader.exec_module(view)


def fixture(tmp_path):
    source = tmp_path / "raw/Jog"
    source.mkdir(parents=True)
    rows = []
    for index in range(2):
        audio = source / f"train_[AbCdEfGh_12]_chunk{index}.mp3"
        audio.write_bytes(b"fixture" + bytes([index]))
        rows.append(
            {
                "inventory_id": f"asset{index}",
                "raag_labels": [{"name_canonical": "Jog", "concept_id": "jog"}],
                "source_dataset": "hf-fixture",
                "source_video_id": "AbCdEfGh_12",
                "source_path": str(audio),
                "file_checksum": view.checksum(audio),
                "parent_recording_id": "youtube:AbCdEfGh_12",
                "leakage_group": "group",
                "data_role": "evaluation_only",
                "source_split": "test",
                "eligible_for_fitting": False,
                "eligible_for_reference_index": False,
            }
        )
    registry = tmp_path / "registry.jsonl"
    registry.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = {
        "source_roots": ["raw"],
        "destination": "dataset",
        "registry": "registry.jsonl",
        "storage": "relative_symlinks",
        "unlabelled_folder": "_unlabelled",
    }
    return rows, cfg


def test_relative_links_grouping_metadata_and_idempotence(tmp_path):
    rows, cfg = fixture(tmp_path)
    header = view.build_view(rows, cfg, tmp_path)
    assert header["performance_folders"] == 1 and header["audio_assets"] == 2
    destination = tmp_path / "dataset"
    for row in rows:
        link = destination / "jog/youtube_AbCdEfGh_12" / Path(row["source_path"]).name
        assert (
            link.is_symlink()
            and link.read_bytes() == Path(row["source_path"]).read_bytes()
        )
    metadata = json.loads(
        (destination / "jog/youtube_AbCdEfGh_12/performance.json").read_text()
    )
    assert not metadata["continuous_recording_available"]
    assert all(r["data_role"] == "evaluation_only" for r in metadata["source_assets"])
    assert view.build_view(rows, cfg, tmp_path) == header
    cfg["unlabelled_folder"] = "other"
    with pytest.raises(ValueError, match="another registry/config"):
        view.build_view(rows, cfg, tmp_path)


def test_changed_original_refused_before_writing(tmp_path):
    rows, cfg = fixture(tmp_path)
    Path(rows[0]["source_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed since inventory"):
        view.build_view(rows, cfg, tmp_path)
    assert not (tmp_path / "dataset").exists()
