"""The mark for a test that starts a measurement."""

import sys

import pytest

#: A measurement holds itself to a limit set from the memory it holds, which it
#: reads from /proc; where there is none it refuses every request, as it is meant
#: to, so there is nothing to measure.
measures = pytest.mark.skipif(
    sys.platform != "linux", reason="a measurement's memory limit is read from /proc"
)
