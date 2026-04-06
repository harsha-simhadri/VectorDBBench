import atexit
import logging
import socket
import subprocess
import time
from pathlib import Path

import requests

log = logging.getLogger(__name__)

_DOTNET_PROJECT_DIR = Path(__file__).parent / "dotnet" / "CosmosDBBenchServer"
_HEALTH_TIMEOUT = 120  # seconds to wait for server to become ready
_HEALTH_INTERVAL = 1.0


class CosmosDBBridge:
    """Manages the lifecycle of the .NET CosmosDBBenchServer process.

    The server is shared across all Python worker processes via HTTP.
    """

    _instance: "CosmosDBBridge | None" = None
    _server_port: int | None = None

    def __init__(self):
        self._process: subprocess.Popen | None = None
        self._port: int | None = None

    @classmethod
    def get_or_create(cls, port: int | None = None) -> "CosmosDBBridge":
        if cls._instance is not None and cls._server_port is not None:
            # Check if server is still alive
            try:
                resp = requests.get(f"http://localhost:{cls._server_port}/api/health", timeout=3)
                if resp.status_code == 200:
                    return cls._instance
            except requests.ConnectionError:
                log.warning("Existing bridge server not responding, restarting")
                cls._instance = None
                cls._server_port = None

        instance = cls()
        actual_port = port or _find_free_port()
        instance.start_server(actual_port)
        cls._instance = instance
        cls._server_port = actual_port
        return instance

    @property
    def base_url(self) -> str:
        if self._port is None:
            msg = "Bridge server not started"
            raise RuntimeError(msg)
        return f"http://localhost:{self._port}"

    @classmethod
    def get_base_url_if_running(cls) -> str | None:
        if cls._server_port is not None:
            return f"http://localhost:{cls._server_port}"
        return None

    def start_server(self, port: int) -> None:
        log.info(f"Starting .NET bridge server on port {port}")
        self._port = port

        self._process = subprocess.Popen(
            ["dotnet", "run", "--project", str(_DOTNET_PROJECT_DIR), "--", str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        atexit.register(self._cleanup)
        self._wait_for_ready()
        log.info(f".NET bridge server ready on port {port}, pid={self._process.pid}")

    def _wait_for_ready(self) -> None:
        deadline = time.monotonic() + _HEALTH_TIMEOUT
        url = f"{self.base_url}/api/health"
        while time.monotonic() < deadline:
            try:
                resp = requests.get(url, timeout=3)
                if resp.status_code == 200:
                    return
            except requests.ConnectionError:
                pass

            if self._process and self._process.poll() is not None:
                stdout = self._process.stdout.read().decode() if self._process.stdout else ""
                stderr = self._process.stderr.read().decode() if self._process.stderr else ""
                msg = f".NET server exited with code {self._process.returncode}. stdout={stdout}, stderr={stderr}"
                raise RuntimeError(msg)

            time.sleep(_HEALTH_INTERVAL)

        msg = f".NET bridge server did not become ready within {_HEALTH_TIMEOUT}s"
        raise TimeoutError(msg)

    def stop_server(self) -> None:
        if self._port is not None:
            try:
                requests.post(f"{self.base_url}/api/shutdown", timeout=5)
            except Exception:
                pass

        if self._process is not None:
            try:
                self._process.terminate()
                self._process.wait(timeout=10)
            except Exception:
                self._process.kill()
            self._process = None

        self._port = None
        CosmosDBBridge._instance = None
        CosmosDBBridge._server_port = None
        log.info(".NET bridge server stopped")

    def _cleanup(self):
        try:
            self.stop_server()
        except Exception:
            pass


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]
