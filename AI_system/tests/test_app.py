import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.runtime import config
from ragsense.ui.server import create_app


def test_loopback_token_job_and_saved_analysis_boundaries(tmp_path):
    cfg = config()
    cfg["output_root"] = str(tmp_path)
    engine = SimpleNamespace(
        base=tmp_path / "combined",
        head=SimpleNamespace(
            names={"a": "A"},
            manifest={"configuration": cfg, "selection_metrics": {"accuracy": 0.0}},
        ),
        calibration={"status": "insufficient_groups"},
        analyse=lambda *a, **k: {"id": "a" * 24, "status": "fixture"},
    )
    state = {
        "learning_enabled": False,
        "active_release": "base",
        "feedback": [],
        "releases": [],
    }

    def learning(enabled):
        state["learning_enabled"] = enabled
        return state

    store = SimpleNamespace(
        active_path=lambda: engine.base, state=lambda: state, set_learning=learning
    )
    app = create_app(cfg, engine, store)
    client = app.test_client()
    ext = app.extensions["meikural"]
    token = ext["token"]
    headers = {"X-Meikural-Token": token}
    try:
        page = client.get("/")
        assert (
            page.status_code == 200
            and b"MEIKURAL" in page.data
            and b"__TOKEN__" not in page.data
        )
        assert (
            client.get("/api/state").json["calibration"]["status"]
            == "insufficient_groups"
        )
        assert (
            client.get("/api/state", headers={"Host": "malicious.example"}).status_code
            == 403
        )
        assert client.post("/api/learning", json={"enabled": True}).status_code == 403
        assert state["learning_enabled"] is False
        assert (
            client.post(
                "/api/learning", headers=headers, json={"enabled": True}
            ).status_code
            == 200
        )
        assert state["learning_enabled"] is True
        assert client.get("/api/analysis/not-an-id").status_code == 404
        audio = tmp_path / "fixture.wav"
        audio.write_bytes(b"fixture handled by mocked engine")
        response = client.post(
            "/api/analyse", headers=headers, json={"path": str(audio), "melody": False}
        )
        assert response.status_code == 202
        job = response.json["job_id"]
        for _ in range(100):
            result = client.get("/api/jobs/" + job).json
            if result["state"] != "running":
                break
            time.sleep(0.01)
        assert result["state"] == "complete" and result["result"]["id"] == "a" * 24
    finally:
        ext["worker"].shutdown(wait=True)


def test_frontend_controls_tabs_and_script_bindings():
    class Elements(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids = {}
            self.tabs = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if "id" in attrs:
                assert attrs["id"] not in self.ids, "Duplicate HTML id"
                self.ids[attrs["id"]] = attrs
            if attrs.get("role") == "tab":
                self.tabs.append(attrs)

    static = ROOT / "AI_system/src/ragsense/ui/static"
    page = Elements()
    page.feed((static / "index.html").read_text())
    assert len(page.tabs) == 3
    for tab in page.tabs:
        panel = page.ids[tab["aria-controls"]]
        assert panel["role"] == "tabpanel"
        assert panel["aria-labelledby"] == tab["id"]
        assert ("hidden" not in panel) == (tab["aria-selected"] == "true")
    assert "disabled" in page.ids["stage"]
    script = (static / "app.js").read_text()
    controls = set(re.findall(r'\$\(["\']([^"\']+)["\']\)', script))
    assert controls and controls <= page.ids.keys()
    assert 'event.key === "ArrowRight"' in script
    assert 'event.key === "ArrowLeft"' in script
    assert '[hidden]' in (static / "app.css").read_text()
