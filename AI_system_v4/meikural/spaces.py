"""Add native pretrained spaces without changing frozen CNN numerical sources."""

import numpy as np

from meikural import pretrained
from meikural.common import gpu_inference
from meikural.geometry import Geometry as CNNGeometry


class Geometry(CNNGeometry):
    def spaces(self):
        result = super().spaces()
        for choice in pretrained.CHOICES:
            try:
                folder, identity, _ = pretrained.location(choice, self.state)
                indexed = (folder / "COMPLETE.json").exists()
                if indexed:
                    pretrained.load_index(self.registry, choice)
                result.append(
                    {
                        "choice": choice,
                        "space_id": choice + "-" + identity[:16],
                        "dimension": pretrained.settings()["models"][choice][
                            "dimension"
                        ],
                        "kind": "frozen_pretrained",
                        "index_ready": indexed,
                    }
                )
            except (FileNotFoundError, ImportError, ValueError, OSError):
                continue
        return result

    def space(self, choice):
        for space in self.spaces():
            if choice in (space["choice"], space["space_id"]):
                return space
        raise FileNotFoundError(
            "Selected encoder is unavailable; provision its pinned weights/runtime first"
        )

    def memory(self, space):
        selected = self.space(space)
        if selected["choice"] not in pretrained.CHOICES:
            return super().memory(space)
        try:
            arrays, meta = pretrained.load_index(self.registry, selected["choice"])
        except FileNotFoundError as error:
            raise FileNotFoundError(
                "Pretrained fitting index not built; run the selected encoder index script"
            ) from error
        return selected, arrays, meta

    def encode(self, pid, space, start=None, end=None):
        selected = self.space(space)
        if selected["choice"] not in pretrained.CHOICES:
            return super().encode(pid, space, start, end)
        return self._native_encode(pid, selected["choice"], start, end)

    @gpu_inference
    def _native_encode(self, pid, choice, start, end):
        row = self.registry.row(pid)
        pretrained.validate_row(row)
        folder, expected = pretrained.feature_location(self.registry, pid, choice)
        dim = pretrained.settings()["models"][choice]["dimension"]
        cached = None
        if (folder / "COMPLETE.json").exists():
            cached, _ = pretrained.read_features(folder, expected, dim)
        if start is None:
            if end is not None:
                raise ValueError("Supply both passage bounds")
            if cached is None:
                if row["duration_seconds"] > 120:
                    raise FileNotFoundError(
                        "Long recording requires Prepare audio with this encoder before investigation"
                    )
                cached, _ = pretrained.prepare(self.registry, pid, choice)
            return cached["performance_vector"], np.ones(1, bool)
        self.registry.interval(pid, start, end)
        if cached is not None:
            match = np.flatnonzero(
                np.all(
                    np.isclose(cached["intervals"], [start, end], atol=1e-6, rtol=0),
                    axis=1,
                )
            )
            if len(match):
                return cached["chunk_vectors"][match[0]], np.ones(1, bool)
        sr = pretrained.settings()["sample_rate"]
        audio = pretrained.decode(row)[round(start * sr) : round(end * sr)]
        backend = pretrained.NativeEncoder(choice)
        try:
            vector = backend.encode(audio)
        finally:
            backend.close()
        pretrained.validate_row(row)
        return vector, np.ones(1, bool)

    @gpu_inference
    def prepare_encoder(self, pid, choice, progress=print):
        if choice not in pretrained.CHOICES:
            return {"status": "not_required_for_this_encoder"}
        arrays, _ = pretrained.prepare(self.registry, pid, choice, progress=progress)
        return {
            "status": "prepared_query_features_not_learning",
            "performance_id": pid,
            "encoder": choice,
            "chunks": len(arrays["chunk_ids"]),
        }

    def encoder_info(self, choice):
        if choice not in pretrained.CHOICES:
            return {
                "space": self.space(choice),
                "raw_audio": False,
                "classifier": choice.startswith("D"),
                "note": "Existing masked STFT CNN or experimental melodic baseline",
            }
        cfg = pretrained.settings()
        spec = cfg["models"][choice]
        ready = next((s for s in self.spaces() if s["choice"] == choice), None)
        return {
            "choice": choice,
            "model": spec,
            "weights_ready": ready is not None,
            "index_ready": bool(ready and ready["index_ready"]),
            "raw_audio": True,
            "dimension": spec["dimension"],
            "context_seconds": cfg["context_seconds"],
            "sample_rate": cfg["sample_rate"],
            "precision": cfg["precision"],
            "frozen": True,
            "classifier": False,
            "tonic_invariant": False,
            "compatible_tools": "embeddings, cosine, neighbours, trajectories, changes, PCA, coordinates; reference tools require full fitting index",
            "incompatible_tools": [
                "classification_baseline for this encoder; no supervised head fitted"
            ],
            "pretraining_overlap": "unknown; no pristine/independent benchmark claim",
            "musical_meaning": "coordinates are learned acoustic features, not named swaras or verified raag rules",
        }
