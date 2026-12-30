"""Read-only dashboard for a model registry directory."""

import argparse
import html
import json
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .registry import Registry


@dataclass(frozen=True)
class DriftSummary:
    """One drift check shown on the dashboard."""

    batch: str
    psi: float
    ks: float
    p_value: float
    drifted: bool
    action: str


def _version_record(version):
    if version is None:
        return None
    return {
        "version": version.version,
        "metrics": dict(version.metrics),
        "artifact": version.artifact,
        "created_at": version.created_at,
    }


def build_status(directory):
    """Return the registry in ``directory`` as plain JSON-serializable data."""
    registry = Registry(directory)
    models = []
    for name in registry.names():
        models.append(
            {
                "name": name,
                "active": _version_record(registry.active(name)),
                "previous": _version_record(registry.previous(name)),
                "versions": [
                    _version_record(version) for version in registry.versions(name)
                ],
                "history": [
                    {
                        "event": event.event,
                        "version": event.version,
                        "previous": event.previous,
                        "at": event.at,
                    }
                    for event in registry.history(name)
                ],
            }
        )
    return {"models": models}


def _table(headers, rows):
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in headers)
    body = "\n".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        f"<table>\n<thead><tr>{head}</tr></thead>\n<tbody>\n{body}\n</tbody>\n"
        "</table>"
    )


def _model_section(model):
    name = model["name"]
    active = model["active"]
    previous = model["previous"]
    active_version = None if active is None else active["version"]
    previous_version = None if previous is None else previous["version"]
    metric_names = sorted(
        {key for version in model["versions"] for key in version["metrics"]}
    )
    version_rows = []
    for version in model["versions"]:
        if version["version"] == active_version:
            status = "active"
        elif version["version"] == previous_version:
            status = "previous"
        else:
            status = ""
        version_rows.append(
            (
                str(version["version"]),
                status,
                version["artifact"] or "",
                version["created_at"],
            )
            + tuple(
                "" if key not in version["metrics"] else f"{version['metrics'][key]:g}"
                for key in metric_names
            )
        )
    if active is None:
        active_text = "no active version"
    else:
        active_text = f"active version v{active_version}"
    if previous is None:
        previous_text = "no rollback target"
    else:
        previous_text = f"previous version v{previous_version}"
    count = len(model["versions"])
    versions_text = f"{count} version" + ("" if count == 1 else "s")
    parts = [
        f"<h2>{html.escape(name)}</h2>",
        (
            f"<p>{versions_text}, {active_text}, "
            f"{previous_text}.</p>"
        ),
        _table(
            ("version", "status", "artifact", "created at", *metric_names),
            version_rows,
        ),
    ]
    history_rows = [
        (
            entry["at"],
            entry["event"],
            f"v{entry['version']}",
            "" if entry["previous"] is None else f"v{entry['previous']}",
        )
        for entry in model["history"]
    ]
    parts.append("<h3>History</h3>")
    if history_rows:
        parts.append(_table(("at", "event", "version", "previous"), history_rows))
    else:
        parts.append("<p>No promotions or rollbacks yet.</p>")
    return "\n".join(parts)


def render_dashboard(status, drift_summaries=()):
    """Render a status mapping from ``build_status`` as a plain HTML page."""
    sections = []
    if not status["models"]:
        sections.append("<p>No models registered in this directory.</p>")
    for model in status["models"]:
        sections.append(_model_section(model))
    drift_summaries = tuple(drift_summaries)
    if drift_summaries:
        rows = [
            (
                summary.batch,
                f"{summary.psi:.4f}",
                f"{summary.ks:.4f}",
                f"{summary.p_value:.4g}",
                "yes" if summary.drifted else "no",
                summary.action,
            )
            for summary in drift_summaries
        ]
        sections.append("<h2>Drift checks</h2>")
        sections.append(
            _table(
                ("batch", "PSI", "KS", "KS p-value", "drifted", "action"),
                rows,
            )
        )
    body = "\n".join(sections)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ModelOps dashboard</title>
<style>
body {{ max-width: 760px; margin: 2rem auto; padding: 0 1rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.5; color: #111; background: #fff; }}
h1 {{ font-size: 1.6rem; font-weight: 600; }}
h2 {{ font-size: 1.2rem; font-weight: 600; margin-top: 2rem; }}
h3 {{ font-size: 1rem; font-weight: 600; margin-top: 1.5rem; }}
table {{ border-collapse: collapse; margin: 1rem 0; font-size: 0.95rem; }}
th, td {{ border: 1px solid #bbb; padding: 0.3rem 0.6rem; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
p {{ margin: 0.6rem 0; }}
</style>
</head>
<body>
<h1>ModelOps dashboard</h1>
<p>Registry state from the file-backed store: active version, all versions with
their metrics, and promotion and rollback history. Drift checks appear below
when present.</p>
{body}
</body>
</html>
"""


def _prometheus_label(value):
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_metrics(status):
    """Render a status mapping from ``build_status`` as Prometheus text."""
    versions = []
    active = []
    events = []
    for model in status["models"]:
        label = _prometheus_label(model["name"])
        versions.append(
            f'modelops_model_versions{{model="{label}"}} '
            f'{len(model["versions"])}\n'
        )
        if model["active"] is not None:
            active.append(
                f'modelops_model_active_version{{model="{label}"}} '
                f'{model["active"]["version"]}\n'
            )
        counts = {"promote": 0, "rollback": 0}
        for entry in model["history"]:
            counts[entry["event"]] += 1
        for event in ("promote", "rollback"):
            events.append(
                f'modelops_events_total{{model="{label}",event="{event}"}} '
                f'{counts[event]}\n'
            )
    return (
        "# HELP modelops_model_versions Registered versions per model.\n"
        "# TYPE modelops_model_versions gauge\n"
        + "".join(versions)
        + "# HELP modelops_model_active_version Active version number per model;"
        " models without an active version are omitted.\n"
        "# TYPE modelops_model_active_version gauge\n"
        + "".join(active)
        + "# HELP modelops_events_total Promotion and rollback events per model.\n"
        "# TYPE modelops_events_total counter\n"
        + "".join(events)
    )


def _make_handler(directory):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            try:
                status = build_status(directory)
            except (OSError, ValueError) as exc:
                self._send(500, "text/plain; charset=utf-8", f"{exc}\n")
                return
            if path == "/":
                self._send(200, "text/html; charset=utf-8", render_dashboard(status))
            elif path == "/status.json":
                payload = json.dumps(status, indent=2, sort_keys=True) + "\n"
                self._send(200, "application/json; charset=utf-8", payload)
            elif path == "/metrics":
                self._send(
                    200,
                    "text/plain; version=0.0.4; charset=utf-8",
                    render_metrics(status),
                )
            else:
                self._send(404, "text/plain; charset=utf-8", "not found\n")

        def _send(self, code, content_type, body):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def make_server(directory, host="127.0.0.1", port=8000):
    """Create an HTTP server that serves the dashboard for ``directory``."""
    return ThreadingHTTPServer((host, port), _make_handler(directory))


def serve(directory, host="127.0.0.1", port=8000):
    """Serve the dashboard until interrupted."""
    server = make_server(directory, host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m modelops.monitor",
        description="Serve a read-only dashboard for a model registry directory.",
    )
    parser.add_argument(
        "--registry", required=True, help="directory containing registry.json"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    print(f"serving {args.registry} on http://{args.host}:{args.port}")
    serve(args.registry, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
