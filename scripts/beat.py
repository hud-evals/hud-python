import os
from pathlib import Path


def pytest_runtest_logstart(nodeid, location):
    if worker := os.environ.get("PYTEST_XDIST_WORKER"):
        Path(f"/var/beat/{worker}").write_text(nodeid + "\n")
