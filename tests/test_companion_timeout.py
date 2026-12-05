import os
import socket
import time

import pytest

from dosbox_mcp.companion import CompanionError, exchange


class SilentPipe:
    """A stream whose reads block until cancelled, like an emulator that never answers."""

    def __init__(self) -> None:
        self.read_end, self.write_end = os.pipe()

    def write(self, data: bytes) -> int:
        return len(data)

    def read(self, size: int) -> bytes:
        return os.read(self.read_end, size)


def test_an_unanswered_request_times_out_instead_of_hanging():
    if os.name == "nt":
        stream = SilentPipe()
    else:
        ours, _theirs = socket.socketpair()
        ours.settimeout(0.3)
        stream = ours.makefile("rwb", buffering=0)
    started = time.monotonic()
    with pytest.raises(CompanionError, match="within"):
        exchange(stream, b"\x02\x00\x00\x00{}", 0.3)
    assert time.monotonic() - started < 2.0
