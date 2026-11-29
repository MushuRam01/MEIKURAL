"""Start the local Qwen service and Studio with the completed master profile."""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / p) for p in ("AI_system_v3/src", "AI_system_v2/src", "AI_system/src")
]

from meikural_v3.common import config, file_hash, output
from meikural_v3.local_llm import llm_health


def main():
    base_cfg = config()
    state_path = output(base_cfg) / "master/active_config.json"
    cfg_path = ROOT / "AI_system_v3/configs/system.json"
    if state_path.exists():
        status = json.loads((state_path.parent / "status.json").read_text())
        if status["state"] != "complete_with_disclosed_research_limits":
            raise ValueError(
                "Finish or resume the master campaign before starting final inference"
            )
        state = json.loads(state_path.read_text())
        cfg_path = Path(state["path"])
        if file_hash(cfg_path) != state["sha256"]:
            raise ValueError("Active master configuration changed")
    cfg = config(cfg_path)
    prefix = [
        str(ROOT / ".venv/bin/python3"),
        str(ROOT / "AI_system_v3/run.py"),
        "--config",
        str(cfg_path),
    ]
    service = None
    log = (output(cfg) / "local_llm.log").open("a")
    try:
        if llm_health(cfg)["status"] != "ready":
            service = subprocess.Popen(
                prefix + ["serve-llm"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
            for _ in range(180):
                if service.poll() is not None:
                    raise RuntimeError(f"Local LLM exited. Inspect {log.name}")
                if llm_health(cfg)["status"] == "ready":
                    break
                time.sleep(1)
            else:
                raise RuntimeError("Local LLM startup timed out")
        print("Studio: http://127.0.0.1:8767", flush=True)
        subprocess.run(prefix + ["serve"], cwd=ROOT, check=True)
    finally:
        if service is not None:
            service.terminate()
            service.wait(timeout=30)
        log.close()


if __name__ == "__main__":
    main()
