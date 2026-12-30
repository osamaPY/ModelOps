import json
import threading
import urllib.error
import urllib.request

import pytest

from modelops import Registry, build_status, render_dashboard, render_metrics
from modelops.monitor import DriftSummary, main, make_server


@pytest.fixture
def registry(tmp_path):
    registry = Registry(tmp_path / "store")
    registry.register(
        "churn", {"accuracy": 0.82, "f1": 0.80}, artifact="artifacts/v1.json"
    )
    registry.promote("churn", 1)
    registry.register("churn", {"accuracy": 0.85, "f1": 0.84})
    registry.promote("churn", 2)
    return registry


@pytest.fixture
def live_server(registry):
    server = make_server(registry.directory, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield base, registry
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _get(url):
    try:
        with urllib.request.urlopen(url) as response:
            return response.status, response.headers["Content-Type"], response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers["Content-Type"], exc.read()


def test_build_status_lists_versions_active_and_history(registry):
    status = build_status(registry.directory)
    json.dumps(status)
    assert [model["name"] for model in status["models"]] == ["churn"]
    model = status["models"][0]
    assert model["active"]["version"] == 2
    assert model["active"]["metrics"] == {"accuracy": 0.85, "f1": 0.84}
    assert model["previous"]["version"] == 1
    assert [version["version"] for version in model["versions"]] == [1, 2]
    assert [
        (event["event"], event["version"], event["previous"])
        for event in model["history"]
    ] == [("promote", 1, None), ("promote", 2, 1)]


def test_build_status_missing_directory_is_empty(tmp_path):
    assert build_status(tmp_path / "missing") == {"models": []}


def test_build_status_invalid_registry_raises(registry):
    registry.path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid registry file"):
        build_status(registry.directory)


def test_render_dashboard_shows_versions_history_and_metrics(registry):
    page = render_dashboard(build_status(registry.directory))
    assert page.startswith("<!doctype html>")
    assert "<title>ModelOps dashboard</title>" in page
    assert "<h2>churn</h2>" in page
    assert "2 versions, active version v2, previous version v1." in page
    assert "<h3>History</h3>" in page
    assert page.count("<table>") == 2
    for text in ("0.85", "0.84", "artifacts/v1.json", "promote", "v1", "v2"):
        assert text in page
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in page


def test_render_dashboard_empty_registry(tmp_path):
    page = render_dashboard(build_status(tmp_path / "missing"))
    assert "No models registered in this directory." in page
    assert page.count("<table>") == 0


def test_render_dashboard_knows_rollback_and_no_history(tmp_path):
    registry = Registry(tmp_path)
    registry.register("churn", {"accuracy": 0.8})
    page = render_dashboard(build_status(registry.directory))
    assert "1 version, no active version, no rollback target." in page
    assert "No promotions or rollbacks yet." in page
    registry.promote("churn", 1)
    registry.register("churn", {"accuracy": 0.9})
    registry.promote("churn", 2)
    registry.rollback("churn")
    page = render_dashboard(build_status(registry.directory))
    assert "active version v1, no rollback target." in page
    assert "rollback" in page


def test_render_dashboard_escapes_registry_text(tmp_path):
    registry = Registry(tmp_path)
    registry.register(
        "<script>alert(1)</script>",
        {"<b>acc</b>": 0.5},
        artifact="<img src=x>",
    )
    page = render_dashboard(build_status(registry.directory))
    assert "<script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "&lt;b&gt;acc&lt;/b&gt;" in page
    assert "&lt;img src=x&gt;" in page


def test_render_dashboard_lists_drift_summaries(registry):
    drift = [
        DriftSummary("clean", 0.03, 0.07, 0.22, False, "skipped retraining"),
        DriftSummary("shifted", 2.63, 0.25, 1e-12, True, "retrained v3"),
    ]
    page = render_dashboard(build_status(registry.directory), drift)
    assert "<h2>Drift checks</h2>" in page
    assert page.count("<table>") == 3
    for text in (
        (
            "<th>batch</th><th>PSI</th><th>KS</th><th>KS p-value</th>"
            "<th>drifted</th><th>action</th>"
        ),
        "0.0300",
        "2.6300",
        "1e-12",
        "skipped retraining",
        "retrained v3",
    ):
        assert text in page
    assert "<td>no</td>" in page
    assert "<td>yes</td>" in page


def test_render_metrics_lists_versions_active_and_event_counts(registry):
    registry.register("other", {"accuracy": 0.5})
    text = render_metrics(build_status(registry.directory))
    assert text.count("# TYPE modelops_model_versions gauge\n") == 1
    assert text.count("# TYPE modelops_model_active_version gauge\n") == 1
    assert text.count("# TYPE modelops_events_total counter\n") == 1
    assert 'modelops_model_versions{model="churn"} 2\n' in text
    assert 'modelops_model_active_version{model="churn"} 2\n' in text
    assert 'modelops_events_total{model="churn",event="promote"} 2\n' in text
    assert 'modelops_events_total{model="churn",event="rollback"} 0\n' in text
    assert 'modelops_model_versions{model="other"} 1\n' in text
    assert 'modelops_model_active_version{model="other"}' not in text
    assert 'modelops_events_total{model="other",event="promote"} 0\n' in text


def test_render_metrics_escapes_label_values(tmp_path):
    registry = Registry(tmp_path)
    name = 'churn "prod"\\a\nb'
    registry.register(name, {"accuracy": 0.8})
    text = render_metrics(build_status(registry.directory))
    label = 'churn \\"prod\\"\\\\a\\nb'
    assert f'modelops_model_versions{{model="{label}"}} 1\n' in text


def test_render_metrics_empty_registry(tmp_path):
    text = render_metrics(build_status(tmp_path / "missing"))
    assert text == (
        "# HELP modelops_model_versions Registered versions per model.\n"
        "# TYPE modelops_model_versions gauge\n"
        "# HELP modelops_model_active_version Active version number per model;"
        " models without an active version are omitted.\n"
        "# TYPE modelops_model_active_version gauge\n"
        "# HELP modelops_events_total Promotion and rollback events per model.\n"
        "# TYPE modelops_events_total counter\n"
    )


def test_server_serves_html_and_status_json(live_server):
    base, registry = live_server
    status, content_type, body = _get(base + "/")
    assert status == 200
    assert content_type == "text/html; charset=utf-8"
    assert "ModelOps dashboard" in body.decode("utf-8")
    assert "<h2>churn</h2>" in body.decode("utf-8")

    status, content_type, body = _get(base + "/status.json")
    assert status == 200
    assert content_type == "application/json; charset=utf-8"
    assert json.loads(body) == build_status(registry.directory)


def test_server_serves_prometheus_metrics(live_server):
    base, registry = live_server
    status, content_type, body = _get(base + "/metrics")
    assert status == 200
    assert content_type == "text/plain; version=0.0.4; charset=utf-8"
    text = body.decode("utf-8")
    assert text == render_metrics(build_status(registry.directory))
    assert 'modelops_model_versions{model="churn"} 2\n' in text
    assert 'modelops_model_active_version{model="churn"} 2\n' in text
    assert 'modelops_events_total{model="churn",event="promote"} 2\n' in text


def test_server_reads_registry_on_each_request(live_server):
    base, registry = live_server
    registry.register("churn", {"accuracy": 0.9})
    registry.promote("churn", 3)
    _, _, body = _get(base + "/status.json")
    assert json.loads(body)["models"][0]["active"]["version"] == 3
    _, _, body = _get(base + "/status.json?fresh=1")
    assert json.loads(body)["models"][0]["active"]["version"] == 3


def test_server_returns_404_for_unknown_path(live_server):
    base, _ = live_server
    status, content_type, body = _get(base + "/nope")
    assert status == 404
    assert content_type == "text/plain; charset=utf-8"
    assert body.decode("utf-8") == "not found\n"


def test_server_returns_500_for_invalid_registry(live_server):
    base, registry = live_server
    registry.path.write_text("{not json", encoding="utf-8")
    status, content_type, body = _get(base + "/")
    assert status == 500
    assert content_type == "text/plain; charset=utf-8"
    assert "invalid registry file" in body.decode("utf-8")


def test_main_requires_registry_argument():
    with pytest.raises(SystemExit):
        main([])
