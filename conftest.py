"""Test setup: let TorchTitan import on machines without triton (macOS). See launch/compat.py."""
import socket

import pytest

from launch import compat

compat.install()


@pytest.fixture
def single_process_env(monkeypatch):
    """Give each single-rank CPU test its own local rendezvous port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address, port = sock.getsockname()
    settings = {
        "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1",
        "MASTER_ADDR": address, "MASTER_PORT": str(port),
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
