"""One resumable campaign: corrected hierarchy, real LoRA, novelty, tools and audits."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / p) for p in ("AI_system_v3/src", "AI_system_v2/src", "AI_system/src")
]

from meikural_v3.common import (
    config,
    digest,
    file_hash,
    freeze_json,
    output,
    save_json,
    sources,
    writer,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cfg = config()
    base = output(cfg) / "master"
    plan = {
        "version": cfg["version"],
        "config": digest(cfg),
        "sources": sources(),
        "launcher": file_hash(__file__),
        "stages": [
            "preflight",
            "prepare-local-llm",
            "prepare",
            "controls",
            "three-seed-hierarchy",
            "three-seed-lora",
            "memory",
            "calibration",
            "passage-memory",
            "novelty-crossfit",
            "policy-and-audit",
            "task-audits",
            "external-development",
            "actual-local-llm-evaluation",
        ],
        "frozen_epochs_max": cfg["training"]["max_epochs"],
        "adapter_epochs_max": 15,
        "novelty_folds": 3,
        "novelty_seeds_per_fold": 1,
        "limitations": [
            "Reviewed task annotations absent: those heads remain unavailable",
            "LLM is pretrained and system prompted, not fine-tuned without reviewed traces",
            "Sparse policy support may prevent accepted identities",
        ],
    }
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    with writer(base / ".writer.lock"):
        freeze_json(base / "plan.json", plan)
        state_path = base / "status.json"
        state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {"complete_steps": [], "state": "running"}
        )
        prefix = [str(ROOT / ".venv/bin/python3"), str(ROOT / "AI_system_v3/run.py")]

        def run(name, command):
            if name in state["complete_steps"]:
                print("Already completed:", name, flush=True)
                return
            state.update(state="running", current=name)
            save_json(state_path, state)
            log = base / "logs" / (name + ".log")
            log.parent.mkdir(parents=True, exist_ok=True)
            print(f"\n{name} — {log}", flush=True)
            with log.open("w") as stream:
                proc = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                try:
                    for line in proc.stdout:
                        stream.write(line)
                        stream.flush()
                        if not line.startswith((" ", "{", "}", "[", "]")):
                            print(line.rstrip(), flush=True)
                    code = proc.wait()
                except BaseException:
                    proc.terminate()
                    proc.wait()
                    raise
            if code:
                state.update(state="failed", failed=name, log=str(log))
                save_json(state_path, state)
                raise RuntimeError(
                    f"{name} failed; inspect {log}. Rerun the same master command to resume."
                )
            state["complete_steps"].append(name)
            save_json(state_path, state)

        run("preflight", prefix + ["preflight"])
        run("llm-weights", prefix + ["prepare-llm"])
        run("prepare-frozen", prefix + ["prepare", "--all"])
        run("controls", prefix + ["evaluate-controls", "--all"])
        run("hierarchy", prefix + ["train", "--all", "--resume"])

        from meikural_v3.planning import plan_lora

        adapted = plan_lora(cfg, output(cfg) / "models", epochs=15)
        final_path = ROOT / adapted["config"]
        final = config(final_path)
        save_json(
            base / "active_config.json",
            {"path": str(final_path), "sha256": file_hash(final_path)},
        )
        final_prefix = prefix + ["--config", str(final_path)]
        for name, command in [
            ("prepare-adapter", ["prepare", "--all"]),
            ("adapters", ["train", "--all", "--resume"]),
            ("memory", ["memory"]),
            ("calibration", ["calibrate"]),
            ("selection", ["evaluate", "--role", "selection", "--all"]),
            ("passage-memory", ["geometry"]),
            ("novelty", ["train-novelty", "--all"]),
            ("policy", ["fit-policy"]),
            ("policy-audit", ["evaluate-open-world", "--audit"]),
            ("annotation-worklist", ["annotation-worklist"]),
            ("task-selection", ["evaluate-tasks", "--role", "selection"]),
            ("task-audit", ["evaluate-tasks", "--role", "release_audit"]),
            ("external-freeze", ["freeze-handpicked"]),
            ("external-evaluation", ["evaluate-handpicked", "--all"]),
        ]:
            run(name, final_prefix + command)

        from meikural_v3.local_llm import llm_health

        service = None
        with (base / "logs/local-llm.log").open("a") as log:
            try:
                if llm_health(final)["status"] != "ready":
                    service = subprocess.Popen(
                        final_prefix + ["serve-llm"],
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    for _ in range(180):
                        if service.poll() is not None:
                            raise RuntimeError(
                                "Local LLM exited; inspect master/logs/local-llm.log"
                            )
                        if llm_health(final)["status"] == "ready":
                            break
                        time.sleep(1)
                    else:
                        raise RuntimeError("Local LLM failed to become ready")
                run("local-llm-evaluation", final_prefix + ["evaluate-llm", "--all"])
                reports = list((output(final) / "llm_evaluation").glob("*.json"))
                check = json.loads(
                    max(reports, key=lambda p: p.stat().st_mtime_ns).read_text()
                )
                state["llm_evaluation"] = {
                    k: check[k]
                    for k in ("status", "actual_model_responses", "fallbacks")
                }
                if not check["actual_model_responses"]:
                    state["complete_steps"].remove("local-llm-evaluation")
                    state.update(state="failed", failed="local-llm-evaluation")
                    save_json(state_path, state)
                    raise RuntimeError(
                        "Every local LLM answer fell back; inspect saved LLM evaluation before retrying"
                    )
            finally:
                if service is not None:
                    service.terminate()
                    service.wait(timeout=30)
        state.update(
            state="complete_with_disclosed_research_limits",
            active_config=str(final_path),
            limitations=plan["limitations"],
        )
        save_json(state_path, state)
        print(
            "Master campaign finished. Start the interface: bash AI_system_v3/scripts/studio.sh",
            flush=True,
        )


if __name__ == "__main__":
    main()
