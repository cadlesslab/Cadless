"""An OBJ's vertex lines read one way, whichever of the engine's readers reads them."""

import numpy as np
import pytest

from backend.routers import versions
from cadless.catalog.thumbnail import load_mesh

# Each line sits between vertices the file always holds, and gives the point read
# from it, None where it is passed over, or "refused" where the mesh is.
_VERTEX_LINES = [
    pytest.param(b"v 50 2 3", (50, 2, 3), id="a vertex"),
    pytest.param(b"v\t50\t2\t3", (50, 2, 3), id="tabs between its numbers"),
    pytest.param(b"  v 50 2 3", (50, 2, 3), id="indented"),
    pytest.param(b"\tv 50 2 3", (50, 2, 3), id="indented by a tab"),
    pytest.param(b"v  50   2   3  ", (50, 2, 3), id="spaced out"),
    pytest.param(b"v 50 2 3 1.0", (50, 2, 3), id="a weight after it"),
    pytest.param(b"v 50 2 3 0.5 0.5 0.5", (50, 2, 3), id="colours after it"),
    pytest.param(b"v 50 2 3 # a note", (50, 2, 3), id="a comment after it"),
    pytest.param(b"v 50 2 3\x0bfoo", (50, 2, 3), id="a vertical tab after it"),
    pytest.param(b"v 5e1 -2.5E-1 +3", (50, -0.25, 3), id="exponents and signs"),
    pytest.param(b"v .5e2 2. 3", (50, 2, 3), id="a point at either end"),
    pytest.param(b"v 50 2", "refused", id="short of three numbers"),
    pytest.param(b"v", "refused", id="no numbers"),
    pytest.param(b"v 5,0 2 3", "refused", id="a decimal comma"),
    pytest.param(b"v 50 2 3x", "refused", id="a number run into a word"),
    pytest.param(b"vn 50 0 1", None, id="a normal"),
    pytest.param(b"#v 50 2 3", None, id="commented out"),
    pytest.param(b"V 50 2 3", None, id="in capitals"),
]


@pytest.mark.parametrize("line, point", _VERTEX_LINES)
def test_a_vertex_line_reads_the_same_to_the_thumbnail_and_the_rerun(tmp_path, line, point):
    drawn = tmp_path / "drawn.obj"
    drawn.write_bytes(b"v 0 0 0\n" + line + b"\nv 10 10 10\nv 20 20 20\nf -3 -2 -1\n")
    measured = tmp_path / "measured.obj"
    measured.write_bytes(b"v 0 0 0\n" + line + b"\nv 1 1 1\n")

    if point == "refused":
        with pytest.raises(ValueError):
            load_mesh(drawn)
        assert versions._measured("obj", [measured]) is None
        return
    corner = (0, 0, 0) if point is None else point
    assert load_mesh(drawn)[0][0].tolist() == pytest.approx(list(corner))
    box = np.array([(0, 0, 0), (1, 1, 1), *([] if point is None else [point])], dtype=float)
    assert versions._measured("obj", [measured]) == pytest.approx(float(np.ptp(box, axis=0).max()))


@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b"\r"], ids=["LF", "CRLF", "CR"])
@pytest.mark.parametrize("block", [1, 2, 1 << 22])
def test_an_obj_is_measured_the_same_wherever_its_blocks_are_cut(
    tmp_path, monkeypatch, ending, block
):
    lines = [b"v 0 0 0", b"\tv -3 4.5 2", b"vn 0 0 1", b"  v 12.25 -1 7 1.0", b"f 1 2 3"]
    path = tmp_path / "model.obj"
    path.write_bytes(ending.join([*lines, b"v 1e1 2 3 # last"]) + ending)
    monkeypatch.setattr(versions, "_OBJ_BLOCK", block)

    assert versions._measured("obj", [path]) == pytest.approx(15.25)


def test_an_obj_s_last_line_is_read_with_no_line_ending_after_it(tmp_path):
    path = tmp_path / "model.obj"
    path.write_bytes(b"v 0 0 0\nv 1 2 3")

    assert versions._measured("obj", [path]) == pytest.approx(3.0)


@pytest.mark.parametrize("ending", [b"\n", b"\r"], ids=["LF", "CR"])
def test_an_obj_longer_than_its_longest_line_is_read_line_by_line(tmp_path, ending):
    path = tmp_path / "model.obj"
    path.write_bytes(ending.join([b"v 0 0 0"] * 100 + [b"v 1 2 3"]) + ending)

    assert versions._measured("obj", [path]) == pytest.approx(3.0)


def _lines_of(length: int) -> bytes:
    """Short lines, ``length`` bytes of them in all."""
    whole, rest = divmod(length, 10)
    return b"#########\n" * whole + (b"#" * (rest - 1) + b"\n" if rest else b"")


@pytest.mark.parametrize(
    "opens", [0, 255, 767], ids=["first", "on a slice's last byte", "on a later one's"]
)
def test_a_line_too_long_is_found_wherever_it_opens_against_the_slices(
    tmp_path, monkeypatch, opens
):
    path = tmp_path / "model.obj"
    path.write_bytes(_lines_of(opens) + b"#" * 513 + b"\nv 1 2 3\n")
    monkeypatch.setattr(versions, "_LINE_SLICE", 256)

    assert versions._measured("obj", [path]) is None


def test_a_line_past_the_bound_is_refused_at_the_block_that_shows_it(tmp_path, monkeypatch):
    path = tmp_path / "model.obj"
    path.write_bytes(b"v 0 0 0\n" + b"x" * (64 * 1024))
    monkeypatch.setattr(versions, "_OBJ_BLOCK", 1024)
    opened = versions.open_plain
    read: list[int] = []

    def counted(where):
        held = opened(where)
        reading = held.read
        held.read = lambda size=-1: read.append(size) or reading(size)
        return held

    monkeypatch.setattr(versions, "open_plain", counted)

    assert versions._measured("obj", [path]) is None
    assert len(read) == 1


@pytest.mark.parametrize("length, measured", [(512, 3.0), (513, None)])
@pytest.mark.parametrize("cut", [False, True], ids=["in a block", "carried"])
def test_a_line_is_read_up_to_the_longest_an_exporter_writes(
    tmp_path, monkeypatch, length, measured, cut
):
    path = tmp_path / "model.obj"
    path.write_bytes(b"v 0 0 0\n" + b"#" * length + b"\nv 1 2 3\n")
    if cut:  # the block ends with the line, before its ending
        monkeypatch.setattr(versions, "_OBJ_BLOCK", 8 + length)

    assert versions._measured("obj", [path]) == measured


@pytest.mark.parametrize(
    "text",
    [b"v 0 0 0\nv 1 1 1\nv", b"v 0 0 0\rv\rv 1 1 1\r"],
    ids=["last, with no ending", "between carriage returns"],
)
def test_a_bare_v_is_refused_by_both_readers_however_it_ends(tmp_path, text):
    path = tmp_path / "model.obj"
    path.write_bytes(text)

    with pytest.raises(ValueError):
        load_mesh(path)
    assert versions._measured("obj", [path]) is None
