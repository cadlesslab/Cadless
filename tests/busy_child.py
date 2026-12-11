"""A child that keeps every processor it may run on busy, for the CPU limit's tests."""

import sys
from pathlib import Path

_SCRIPT = """
import hashlib, os, threading, time

block = bytes(1 << 22)


def spin():
    while True:
        # Hashing a block this size lets go of the GIL, so the threads run at once.
        hashlib.sha256(block).digest()


for _ in range(len(os.sched_getaffinity(0))):
    threading.Thread(target=spin, daemon=True).start()
time.sleep(600)
"""


def busy_on_every_processor(where: Path) -> Path:
    """An executable at ``where`` that runs a busy thread on every processor, whatever it is passed."""
    where.write_text(f"#!{sys.executable}\n{_SCRIPT}")
    where.chmod(0o755)
    return where
