"""The container health check script and its compose wiring."""

import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("healthcheck", ROOT / "infra" / "healthcheck.py")
healthcheck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(healthcheck)


def serve(status: int):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(status)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_healthy_and_unhealthy_responses():
    for status, expected in ((200, 0), (503, 1)):
        server = serve(status)
        try:
            assert healthcheck.main(f"http://127.0.0.1:{server.server_port}/_stcore/health", 2) == expected
        finally:
            server.shutdown()


def test_nothing_listening_is_unhealthy():
    server = serve(200)
    port = server.server_port
    server.shutdown()
    server.server_close()
    assert healthcheck.main(f"http://127.0.0.1:{port}/", 1) == 1


def test_compose_healthcheck_is_a_plain_unquoted_command():
    """Regression: podman-compose 1.3 turned an exec-form python -c test into an
    invalid shell line, so the container was reported unhealthy forever."""
    test = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))["services"]["app"]["healthcheck"]["test"]
    assert test[0] == "CMD-SHELL" and len(test) == 2
    assert not set("'\"();$`\\") & set(test[1])
    assert "COPY --chown=app:app infra/healthcheck.py ./healthcheck.py" in (ROOT / "Containerfile").read_text()
