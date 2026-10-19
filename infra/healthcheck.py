"""Container health check: exit 0 if Streamlit answers on its health endpoint.

Kept as a script so the compose healthcheck is a plain command without
quotes: podman-compose 1.3 (on the server) mangles the quoting of an exec-form
``["CMD", "python", "-c", "..."]`` test into an invalid shell line.
"""

import sys
import urllib.request

URL = "http://127.0.0.1:8501/_stcore/health"


def main(url: str = URL, timeout: float = 4.0) -> int:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return 0 if response.status == 200 else 1
    except OSError:
        return 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
