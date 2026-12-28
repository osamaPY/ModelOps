import re
from pathlib import Path

from reports.build_report import build_report, render_report, run_scenario

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_scenario_promotes_after_drift_only():
    scenario = run_scenario()
    assert [model["name"] for model in scenario.status["models"]] == ["churn"]
    model = scenario.status["models"][0]
    assert model["active"]["version"] == 4
    assert model["previous"]["version"] == 1
    assert [version["version"] for version in model["versions"]] == [1, 2, 3, 4]
    assert [event["event"] for event in model["history"]] == [
        "promote",
        "promote",
        "rollback",
        "promote",
    ]
    clean, shifted = scenario.drift
    assert clean.drifted is False
    assert clean.action == "skipped retraining"
    assert shifted.drifted is True
    assert shifted.action == "retrained v4, promoted True"


def _table_headers(text):
    return re.findall(r"<thead>(.*?)</thead>", text, re.DOTALL)


def test_build_report_writes_self_contained_page(tmp_path):
    output = tmp_path / "out" / "index.html"
    assert build_report(output) == output
    page = output.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert "<title>ModelOps dashboard</title>" in page
    assert [heading for heading in re.findall(r"<h2>(.*?)</h2>", page)] == [
        "churn",
        "Drift checks",
    ]
    assert "<h3>History</h3>" in page
    assert page.count("<table>") == 3
    for text in ("retrained v4, promoted True", "skipped retraining"):
        assert text in page
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in page
    assert re.search(r"\b(?:nan|inf|infinity)\b", page, re.IGNORECASE) is None


def test_committed_report_matches_structure():
    committed = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    generated = render_report()
    assert committed.startswith("<!doctype html>")
    assert committed.count("<table>") == generated.count("<table>") == 3
    assert _table_headers(committed) == _table_headers(generated)
    assert re.findall(r"<h2>(.*?)</h2>", committed) == re.findall(
        r"<h2>(.*?)</h2>", generated
    )
    assert re.findall(r"<h3>(.*?)</h3>", committed) == re.findall(
        r"<h3>(.*?)</h3>", generated
    )
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in committed
