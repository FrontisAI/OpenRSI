"""Prevent accidental external model/network access during offline validation."""
import os
import socket

import pytest


@pytest.fixture(autouse=True)
def offline_network_guard(monkeypatch):
    if os.environ.get('NANOGPT_OFFLINE_VALIDATION') == '1':
        def denied(*args, **kwargs):
            raise AssertionError('Network access is forbidden in offline validation')
        monkeypatch.setattr(socket.socket, 'connect', denied)
        monkeypatch.setattr(socket.socket, 'connect_ex', denied)
