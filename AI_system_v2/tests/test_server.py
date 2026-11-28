import time
from types import SimpleNamespace

from meikural_v2.common import config
from meikural_v2.learning import Ledger
from meikural_v2.server import create_app


def test_local_boundary_and_background_refusal(tmp_path):
    cfg = config()
    cfg["artifact_root"] = str(tmp_path)
    base = tmp_path / "models"
    base.mkdir()

    def refused(path, progress):
        raise ValueError("Protected evaluation source")

    engine = SimpleNamespace(
        base=base,
        model=SimpleNamespace(
            names={"a": "A"}, labels=["a"], meta={"kind": "pitch_mlp"}
        ),
        release={
            "metrics": {
                "selection": {"accuracy": 0.5},
                "calibration": {"accuracy": 0.5},
            }
        },
        analyse=refused,
    )
    ledger = Ledger(cfg, engine)
    app = create_app(cfg, engine, ledger)
    client = app.test_client()
    ext = app.extensions["meikural_v2"]
    headers = {"X-Meikural-Token": ext["token"]}
    try:
        response = client.get("/")
        assert response.status_code == 200 and b"__TOKEN__" not in response.data
        assert client.get("/api/state").json["learning"]["enabled"] is False
        assert (
            client.get("/api/state", headers={"Host": "evil.example"}).status_code
            == 403
        )
        assert client.post("/api/learning", json={"enabled": True}).status_code == 403
        assert (
            client.post(
                "/api/learning", headers=headers, json={"enabled": True}
            ).status_code
            == 200
        )
        assert client.get("/api/analysis/../../private").status_code == 404
        assert client.get("/api/jobs/missing").status_code == 404
        audio = tmp_path / "test.mp3"
        audio.write_bytes(b"fixture")
        job = client.post(
            "/api/analyse", headers=headers, json={"path": str(audio)}
        ).json["job_id"]
        for _ in range(100):
            value = client.get("/api/jobs/" + job).json
            if value["state"] != "running":
                break
            time.sleep(0.01)
        assert value["state"] == "refused" and "Protected evaluation" in value["error"]
        assert ledger.state()["active"] == "base"
    finally:
        ext["worker"].shutdown(wait=True)
