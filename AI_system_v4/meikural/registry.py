"""Read-only corpus identities and isolated nonlearning query preparation."""

import json
import subprocess
from pathlib import Path

import numpy as np

from meikural.common import (
    artifacts,
    digest,
    file_hash,
    music_state,
    safe_id,
    save_json,
)
from meikural.preprocessing import prepare_recording, validate_receipt


class Registry:
    def __init__(self):
        self.state = music_state()
        self.rows = dict(self.state["by_id"])
        self.chunk_map = self.state["chunks"]
        self.query_dir = artifacts() / "queries"
        self.query_dir.mkdir(exist_ok=True)
        for p in self.query_dir.glob("*.json"):
            row = json.loads(p.read_text())
            self.rows[row["performance_id"]] = row
            self.chunk_map[row["performance_id"]] = row["query_chunks"]

    def row(self, pid):
        safe_id(pid)
        if pid not in self.rows:
            raise ValueError("Unknown recording ID")
        return self.rows[pid]

    def interval(self, pid, start, end, maximum=120):
        row = self.row(pid)
        if (
            not np.isfinite([start, end]).all()
            or not 0 <= start < end <= row["duration_seconds"] + 1e-6
            or end - start > maximum
        ):
            raise ValueError(
                "Interval must lie inside the recording and contain at most120 seconds"
            )
        return row

    def prepared_folder(self, pid):
        row = self.row(pid)
        folder = self.state["folder"] / "recordings" / pid
        if row["role"] == "query" or not (folder / "COMPLETE.json").exists():
            folder = (
                artifacts()
                / "query_features"
                / self.state["protocol"]
                / "recordings"
                / pid
            )
        return folder

    def receipt(self, pid):
        row = self.row(pid)
        folder = self.prepared_folder(pid)
        if not (folder / "COMPLETE.json").exists():
            raise FileNotFoundError(
                "Recording not preprocessed; use Prepare audio first"
            )
        if file_hash(row["source_path"]) != row["audio_sha256"]:
            raise ValueError("Source checksum changed")
        expected = digest(
            [self.state["protocol"], row["audio_sha256"], self.chunk_map[pid]]
        )
        return validate_receipt(folder, expected), folder

    def prepare(self, pid, progress=print):
        row = self.row(pid)
        try:
            self.receipt(pid)
            return {"status": "already_prepared", "performance_id": pid}
        except FileNotFoundError:
            pass
        folder = artifacts() / "query_features" / self.state["protocol"]
        from scripts.prepare_dataset import writer

        with writer(folder / (pid + ".lock")):
            receipt = prepare_recording(
                row,
                self.chunk_map[pid],
                self.state["cfg"],
                self.state["settings"],
                folder,
                self.state["protocol"],
                progress,
            )
        return {
            "status": "prepared_nonlearning_query_context",
            "performance_id": pid,
            "chunks": len(receipt["chunks"]),
            "tonic_status": receipt["tonic"]["status"],
        }

    def register(self, path):
        from ragsense.audio.stream import count_samples
        from scripts.prepare_dataset import chunks_for

        path = Path(path).resolve()
        sha = file_hash(path)
        pid = "query-" + sha[:32]
        if (
            pid in self.rows
            and self.rows[pid].get("duplicate_screen_dataset_identity")
            == self.state["header"]["identity"]
        ):
            return pid
        probe = json.loads(
            subprocess.run(
                ["ffprobe", "-v", "error", "-show_format", "-of", "json", str(path)],
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            ).stdout
        )
        duration = float(probe["format"].get("duration", 0))
        if not 0 < duration <= self.state["settings"]["maximum_audio_seconds"]:
            raise ValueError("Unsupported or excessive recording duration")
        total = count_samples(path, 22050)
        row = {
            "performance_id": pid,
            "source_path": str(path),
            "audio_path": str(path),
            "audio_sha256": sha,
            "duration_seconds": total / 22050,
            "total_samples": total,
            "sample_rate": 22050,
            "role": "query",
            "label_id": None,
            "label_name": None,
            "provided_tonic": None,
            "eligible_for_fitting": False,
            "eligible_for_reference_index": False,
            "protected": True,
            "parent_group_id": pid,
            "source_parent_id": pid,
            "artist_ids": [],
            "sidecars": [],
        }
        # An exact known source is still a query and inherits exclusion of its parent.
        linked = next((r for r in self.state["rows"] if r["audio_sha256"] == sha), None)
        if linked:
            row["parent_group_id"] = linked["parent_group_id"]
            row["source_parent_id"] = linked["source_parent_id"]
            row["duplicate_parent_groups"] = [linked["parent_group_id"]]
            row["duplicate_screen_status"] = "exact_source_checksum"
        else:
            row.update(self.screen_duplicates(path, pid))
        row["query_chunks"] = chunks_for(pid, total, self.state["cfg"])
        row["duplicate_screen_dataset_identity"] = self.state["header"]["identity"]
        self.rows[pid] = row
        self.chunk_map[pid] = row["query_chunks"]
        save_json(self.query_dir / (pid + ".json"), row)
        return pid

    def screen_duplicates(self, path, pid):
        from ragsense.evaluation.handpicked import audit_helpers, inverted, tile_matches

        inspect_media, find_subclip = audit_helpers()
        from meikural.common import ROOT

        audit_cfg = json.loads((ROOT / "AI_system/configs/audit.json").read_text())
        match_cfg = json.loads(
            (ROOT / "AI_system/configs/merge_sources.json").read_text()
        )
        folder = artifacts() / "query_screening" / pid
        (folder / "fingerprints").mkdir(parents=True, exist_ok=True)
        query = inspect_media(
            path,
            folder,
            audit_cfg,
            {"inventory_id": pid, "notes": [], "decode_ok": False},
        )
        if not query["decode_ok"] or not query.get("audio_fingerprint"):
            return {
                "duplicate_parent_groups": [],
                "duplicate_screen_status": "unavailable; heuristic independence not established",
            }
        if not hasattr(self, "_fingerprints"):
            self._fingerprints = []
            self._fingerprint_rows = []
            for row in self.state["rows"]:
                fp = row.get("source_fingerprint")
                if not fp:
                    continue
                if file_hash(fp["source_path"]) != fp["sha256"]:
                    raise ValueError("Source fingerprint changed")
                self._fingerprints.append(np.fromfile(fp["source_path"], dtype="<u4"))
                self._fingerprint_rows.append(row)
            self._fingerprint_lookup = inverted(self._fingerprints)
        values = np.fromfile(query["audio_fingerprint"]["path"], dtype="<u4")
        hits = tile_matches(
            values,
            self._fingerprints,
            self._fingerprint_lookup,
            match_cfg,
            128,
            64,
            find_subclip,
        )
        matches = [
            {
                "performance_id": self._fingerprint_rows[h["reference_index"]][
                    "performance_id"
                ],
                "parent_group_id": self._fingerprint_rows[h["reference_index"]][
                    "parent_group_id"
                ],
                "minimum_bit_error": h["minimum_bit_error"],
            }
            for h in hits
        ]
        result = {
            "duplicate_parent_groups": sorted({r["parent_group_id"] for r in matches}),
            "duplicate_screen_status": "heuristic_matches_excluded; not certified independence",
            "duplicate_matches": matches,
        }
        save_json(folder / "screen.json", result)
        return result

    def audio(self, pid, start, end):
        from ragsense.audio.stream import blocks

        row = self.interval(pid, start, end)
        if file_hash(row["source_path"]) != row["audio_sha256"]:
            raise ValueError("Source audio checksum changed")
        sr = 22050
        lo = round(start * sr)
        hi = round(end * sr)
        parts = []
        offset = 0
        stream = blocks(row["source_path"], sr)
        try:
            for block in stream:
                a = max(0, lo - offset)
                b = min(len(block), hi - offset)
                if b > a:
                    parts.append(block[a:b])
                offset += len(block)
                if offset >= hi:
                    break
        finally:
            stream.close()
        audio = np.concatenate(parts) if parts else np.empty(0, np.float32)
        if len(audio) != hi - lo:
            raise ValueError("Recording shorter than interval")
        return audio, sr
