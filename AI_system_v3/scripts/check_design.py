"""Check the architecture artifacts without audio, checkpoint loading or network access."""

import copy
import json
import re
import subprocess
from pathlib import Path

from jsonschema import Draft202012Validator

BASE = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((BASE / relative).read_text())


def check_example(name, schema_name):
    schema = read(f"schemas/{schema_name}.schema.json")
    Draft202012Validator.check_schema(schema)
    value = read(f"examples/{name}.synthetic.json")
    validator = Draft202012Validator(schema)
    validator.validate(value)
    return validator, value


def check_parameters(cfg, budget):
    """Independently count corresponding module shapes on Torch's meta device."""
    import torch
    from torch import nn

    c = cfg["perception"]
    d = c["d_model"]
    with torch.device("meta"):
        modules = {
            "acoustic_projection": nn.Linear(c["acoustic_input_dim"], d),
            "melody_stem": nn.Sequential(
                nn.Conv1d(c["melody_input_dim"], 128, 5, stride=2, padding=2),
                nn.Conv1d(128, 128, 5, stride=2, padding=2),
                nn.Conv1d(128, d, 1),
            ),
            "rhythm_stem": nn.Sequential(
                nn.Conv1d(c["rhythm_input_dim"], 64, 5, stride=2, padding=2),
                nn.Conv1d(64, 128, 5, stride=2, padding=2),
                nn.Conv1d(128, d, 1),
            ),
            "fusion_gate": nn.Linear(3 * d + 3, 3),
            "modality_embeddings": nn.Embedding(3, d),
            "embedding_projection": nn.Sequential(
                nn.Linear(d, c["embedding_dim"]), nn.LayerNorm(c["embedding_dim"])
            ),
            "phrase_and_performance_pool": nn.ModuleList(
                [nn.Linear(d, 1), nn.Linear(d, 1)]
            ),
            "known_class_weights": nn.Linear(
                c["embedding_dim"], c["reference_class_count"], bias=False
            ),
        }
        for name, layers in (
            ("local_transformer", c["local_layers"]),
            ("performance_transformer", c["performance_layers"]),
        ):
            modules[name] = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d, c["heads"], c["ffn_dim"], batch_first=True, norm_first=True
                ),
                layers,
                enable_nested_tensor=False,
            )
        for name, width in (
            ("section_head", c["section_classes"]),
            ("role_head", c["role_classes"]),
        ):
            modules[name] = nn.Sequential(nn.Linear(d, 128), nn.Linear(128, width))
        for name, width in (
            ("boundary_head", c["boundary_outputs"]),
            ("rhythm_head", c["rhythm_outputs"]),
            ("quality_head", c["quality_outputs"]),
        ):
            modules[name] = nn.Linear(d, width)
    counts = {k: sum(p.numel() for p in m.parameters()) for k, m in modules.items()}
    counts["cosine_log_scale"] = 1
    assert counts == budget["modules"], "Parameter module ledger drift"
    assert sum(counts.values()) == budget["custom_parameters_per_member"]
    assert (
        sum(counts.values()) * len(c["ensemble_seeds"])
        == budget["custom_parameters_three_members"]
    )


def main():
    json_paths = [p for p in BASE.rglob("*.json") if "artifacts" not in p.parts]
    for p in json_paths:
        json.loads(p.read_text())
    links = 0
    for p in BASE.rglob("*.md"):
        if "artifacts" in p.parts:
            continue
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text()):
            if target.startswith(("https://", "http://", "#")):
                continue
            target = target.split("#", 1)[0]
            assert (p.parent / target).exists(), f"Broken link: {p}: {target}"
            links += 1
    analysis_validator, analysis = check_example("analysis", "analysis")
    request_validator, request = check_example("tool_request", "tool_request")
    result_validator, result = check_example("tool_result", "tool_result")
    successful = dict(
        result,
        tool="get_decision",
        status="ok",
        error_code=None,
        data={"decision": analysis["decision"]},
    )
    result_validator.validate(successful)
    negative_cases = []
    for path, value in (
        (("permissions", "fit"), True),
        (("decision", "accepted_identity"), "synthetic:known_a"),
        (("decision", "state"), "supported_known"),
    ):
        bad = copy.deepcopy(analysis)
        bad[path[0]][path[1]] = value
        negative_cases.append((analysis_validator, bad))
    bad = copy.deepcopy(request)
    bad["tool"] = "consolidate_feedback"
    negative_cases.append((request_validator, bad))
    bad = copy.deepcopy(request)
    bad["arguments"]["path"] = "/unapproved/path"
    negative_cases.append((request_validator, bad))
    bad = dict(successful, data={"arbitrary_payload": True})
    negative_cases.append((result_validator, bad))
    assert all(list(v.iter_errors(bad)) for v, bad in negative_cases)
    evidence_ids = {r["id"] for r in analysis["evidence"]}
    for claim in analysis["explanation"]["claims"]:
        assert set(claim["evidence_ids"]) <= evidence_ids
    for segment in analysis["segments"]:
        span = segment["span"]
        assert 0 <= span["start_s"] < span["end_s"] <= analysis["duration_s"]
    cfg = read("configs/design_v0_1.json")
    assert cfg["status"] == "design_only_not_runnable"
    assert (
        len(cfg["perception"]["section_labels"]) == cfg["perception"]["section_classes"]
    )
    assert len(cfg["perception"]["role_labels"]) == cfg["perception"]["role_classes"]
    assert not cfg["open_world"]["protected_memory_allowed"]
    assert not cfg["llm"]["can_accept_identity"]
    assert not cfg["llm"]["can_consolidate"]
    assert (
        cfg["learning"]["replay_old_fraction"] + cfg["learning"]["replay_new_fraction"]
        == 1
    )
    pins = read("references/model_pins.json")
    llm = next(r for r in pins["models"] if r["model_id"] == cfg["llm"]["model_id"])
    assert llm["revision"] == cfg["llm"]["revision"]
    assert all(re.fullmatch(r"[a-f0-9]{40}", r["revision"]) for r in pins["models"])
    budget = read("references/parameter_budget.json")
    check_parameters(cfg, budget)
    diagrams = sorted((BASE / "diagrams").glob("*.dot"))
    assert len(diagrams) == 6
    for p in diagrams:
        rendered = subprocess.check_output(["dot", "-Tsvg", str(p)])
        assert rendered == p.with_suffix(".svg").read_bytes(), f"Stale SVG: {p}"
        graph = json.loads(subprocess.check_output(["dot", "-Tjson", str(p)]))
        assert all(r.get("label") not in (None, "\\N") for r in graph["objects"]), (
            f"Implicit unlabelled diagram node: {p}"
        )
    print(
        json.dumps(
            {
                "json_files": len(json_paths),
                "local_links": links,
                "schemas_and_positive_examples": 3,
                "negative_schema_cases": len(negative_cases),
                "rendered_diagrams": len(diagrams),
                "custom_parameters_per_member": budget["custom_parameters_per_member"],
                "scope": "Design consistency only; no audio, fitting or network access",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
