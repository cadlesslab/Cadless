"""The slicing step: finding the binary, calling it, and reading what it said.

The slicer itself is not installed in CI, so the subprocess is replaced. What is
worth pinning is the argument vector (a profile value silently dropped changes
what gets printed), the failure classification (a missing binary and a refused
model want different answers from the reader), and that nothing is left under
the final name unless the slicer finished.
"""

from __future__ import annotations

import os
import signal
import struct
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path

import pytest

from cadless import binary_stl, config, printer_profile, slicing
from cadless.server_paths import TOLD_MOST
from tests.busy_child import busy_on_every_processor


@pytest.fixture
def mesh(tmp_path):
    path = tmp_path / "model.stl"
    path.write_bytes(b"solid x\nendsolid x\n")
    return str(path)


@pytest.fixture
def out(tmp_path):
    return str(tmp_path / "print.gcode")


@pytest.fixture
def installed(monkeypatch):
    monkeypatch.setattr(slicing, "find_slicer", lambda: "/usr/bin/prusa-slicer")


def _output_path(argv: list[str]) -> str:
    """Where the slicer was told to write. Not the final name -- see PART_SUFFIX."""
    return argv[argv.index("--output") + 1]


def _writes(text: str, code: int = 0):
    """A fake slicer that writes `text` where it was told to."""

    def run(argv, **_kwargs):
        with open(_output_path(argv), "w") as handle:
            handle.write(text)
        return subprocess.CompletedProcess(argv, code, "", "")

    return run


def _started(monkeypatch) -> dict:
    """What the slicer's process is started with, recorded where it is started;
    the start then fails as a binary gone missing would."""
    seen: dict = {}

    def popen(argv, **kwargs):
        seen["argv"], seen["kwargs"] = argv, kwargs
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(slicing.subprocess, "Popen", popen)
    return seen


class TestFindingTheBinary:
    def test_none_when_the_path_has_no_slicer(self, monkeypatch):
        monkeypatch.setattr(slicing.shutil, "which", lambda _name: None)
        assert slicing.find_slicer() is None

    def test_the_first_name_that_resolves_wins(self, monkeypatch):
        monkeypatch.setattr(
            slicing.shutil,
            "which",
            lambda name: "/usr/bin/prusa-slicer" if name == "prusa-slicer" else None,
        )
        assert slicing.find_slicer() == "/usr/bin/prusa-slicer"

    def test_an_upstream_build_under_another_name_is_found(self, monkeypatch):
        monkeypatch.setattr(
            slicing.shutil,
            "which",
            lambda name: "/opt/PrusaSlicer" if name == "PrusaSlicer" else None,
        )
        assert slicing.find_slicer() == "/opt/PrusaSlicer"


class TestTheCommand:
    def test_every_profile_value_is_passed(self):
        argv = slicing.build_command("/s", "in.stl", "out.gcode", printer_profile.DEFAULT_PROFILE)
        for key, value in printer_profile.DEFAULT_PROFILE.items():
            assert f"--{key}" in argv
            assert argv[argv.index(f"--{key}") + 1] == value

    def test_the_mesh_is_the_final_positional(self):
        argv = slicing.build_command("/s", "in.stl", "out.gcode", {"layer-height": "0.2"})
        assert argv[-1] == "in.stl"
        assert argv[0] == "/s"

    def test_the_output_path_is_named(self):
        argv = slicing.build_command("/s", "in.stl", "out.gcode", {})
        assert _output_path(argv) == "out.gcode"

    def test_a_laid_out_plate_is_kept_where_it_was_put(self):
        argv = slicing.build_command("/s", "plate.3mf", "out.gcode", {}, arrange=False)
        assert "--dont-arrange" in argv
        assert argv[-1] == "plate.3mf"

    def test_the_slicer_arranges_unless_told_not_to(self):
        argv = slicing.build_command("/s", "in.stl", "out.gcode", {})
        assert "--dont-arrange" not in argv

    def test_a_model_is_centred_where_it_is_told(self):
        """PrusaSlicer's own arrange puts a model with a side over 1000 mm at the
        bed's corner, its skirt off the bed; given the centre, it puts it there."""
        argv = slicing.build_command("/s", "in.stl", "out.gcode", {}, center=(600.0, 450.5))
        assert argv[argv.index("--center") + 1] == "600,450.5"
        assert argv[-1] == "in.stl"

    def test_the_profile_covers_what_a_print_needs(self):
        """A missing one of these makes the slicer fall back to its own default,
        which would make output depend on the installed build."""
        for key in ("layer-height", "nozzle-diameter", "filament-diameter", "bed-shape"):
            assert key in printer_profile.DEFAULT_PROFILE


class TestSlicing:
    def test_a_missing_binary_is_its_own_outcome(self, monkeypatch, mesh, out):
        monkeypatch.setattr(slicing, "find_slicer", lambda: None)
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert outcome.missing is True
        assert outcome.detail == slicing.INSTALL_HINT

    def test_a_missing_mesh_is_not_reported_as_a_missing_slicer(self, installed, tmp_path, out):
        outcome = slicing.slice_mesh(str(tmp_path / "gone.stl"), out)
        assert not outcome.ok
        assert outcome.missing is False

    def test_the_slicers_own_words_reach_the_reader(self, installed, monkeypatch, mesh, out):
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **k: subprocess.CompletedProcess(
                argv, 1, "", "Object too tall for the print volume"
            ),
        )
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert "too tall" in outcome.detail

    def test_success_without_a_file_is_still_a_failure(self, installed, monkeypatch, mesh, out):
        """A zero exit with nothing written must not read as a print-ready job.

        The silent case: nothing on either stream, so there is nothing to quote
        and the generic sentence is all there is to say.
        """
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **k: subprocess.CompletedProcess(argv, 0, "", ""),
        )
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert "wrote no G-code" in outcome.detail

    def test_a_zero_exit_that_explained_itself_is_quoted(self, installed, monkeypatch, mesh, out):
        """The usual case, and the one that made this branch worth fixing.

        Measured against the real binary on a model larger than the bed:
        PrusaSlicer writes "All objects are outside of the print volume." to
        stderr, exits 0, and creates no file. Reading stderr only on the
        non-zero branch turned that into "wrote no G-code" -- true, and naming
        nothing the reader could act on.
        """
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **k: subprocess.CompletedProcess(
                argv, 0, "", "All objects are outside of the print volume."
            ),
        )
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert "outside of the print volume" in outcome.detail

    def test_a_zero_exit_that_only_spoke_on_stdout_is_quoted_too(
        self, installed, monkeypatch, mesh, out
    ):
        # Same rule as the non-zero branch: stderr first, stdout when that is
        # empty. Which stream a slicer build chooses is not the reader's problem.
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **k: subprocess.CompletedProcess(argv, 0, "nothing to slice", ""),
        )
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert "nothing to slice" in outcome.detail

    @pytest.mark.parametrize(
        ("returncode", "said"),
        [(-11, "crashed (SIGSEGV)"), (-24, "ran out of CPU time")],
        ids=["a crash", "the CPU limit"],
    )
    def test_a_slicer_a_signal_ended_is_not_said_to_have_refused_the_model(
        self, installed, monkeypatch, mesh, out, returncode, said
    ):
        # A slicer that crashed, ran into the CPU limit it runs under or was
        # killed did not refuse the model: saying so sends the user to fix a
        # model that may be fine.
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **k: subprocess.CompletedProcess(argv, returncode, "", ""),
        )
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert said in outcome.detail and "refused" not in outcome.detail

    def test_a_saved_profile_reaches_the_command(self, installed, monkeypatch, mesh, out):
        # The profile is a parameter, so the route can hand it the user's own
        # printer. Asserted on the argv rather than on the outcome, because the
        # argv is the whole of what the slicer is told.
        seen: list[list[str]] = []

        def run(argv, **_kwargs):
            seen.append(argv)
            with open(_output_path(argv), "w") as handle:
                handle.write("G28\n")
            return subprocess.CompletedProcess(argv, 0, "", "")

        monkeypatch.setattr(slicing, "_run_bounded", run)
        profile = printer_profile.profile_from_settings({"printer_bed_width": 300})
        slicing.slice_mesh(mesh, out, profile=profile)

        argv = seen[0]
        assert "0x0,300x0,300x200,0x200" in argv

    def test_keeping_the_layout_reaches_the_command(self, installed, monkeypatch, mesh, out):
        seen: list[list[str]] = []

        def run(argv, **_kwargs):
            seen.append(argv)
            with open(_output_path(argv), "w") as handle:
                handle.write("G28\n")
            return subprocess.CompletedProcess(argv, 0, "", "")

        monkeypatch.setattr(slicing, "_run_bounded", run)
        slicing.slice_mesh(mesh, out, arrange=False)

        assert "--dont-arrange" in seen[0]

    def test_a_mesh_is_arranged_unless_told_otherwise(self, installed, monkeypatch, mesh, out):
        seen: list[list[str]] = []

        def run(argv, **_kwargs):
            seen.append(argv)
            with open(_output_path(argv), "w") as handle:
                handle.write("G28\n")
            return subprocess.CompletedProcess(argv, 0, "", "")

        monkeypatch.setattr(slicing, "_run_bounded", run)
        slicing.slice_mesh(mesh, out)

        assert "--dont-arrange" not in seen[0]

    def test_the_centre_reaches_the_slicer(self, installed, monkeypatch, mesh, out):
        seen: list[list[str]] = []

        def run(argv, **_kwargs):
            seen.append(argv)
            with open(_output_path(argv), "w") as handle:
                handle.write("G28\n")
            return subprocess.CompletedProcess(argv, 0, "", "")

        monkeypatch.setattr(slicing, "_run_bounded", run)
        slicing.slice_mesh(mesh, out, center=(105.0, 100.0))

        assert seen[0][seen[0].index("--center") + 1] == "105,100"

    def test_a_timeout_is_reported_rather_than_raised(self, installed, monkeypatch, mesh, out):
        def boom(*_a, **_k):
            raise subprocess.TimeoutExpired("prusa-slicer", 1)

        monkeypatch.setattr(slicing, "_run_bounded", boom)
        outcome = slicing.slice_mesh(mesh, out, timeout=1)
        assert not outcome.ok
        assert "did not finish" in outcome.detail

    def test_a_sliced_job_reports_its_stats(self, installed, monkeypatch, mesh, out):
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            _writes(
                "G28\n"
                "; estimated printing time (normal mode) = 1h 2m 3s\n"
                "; filament used [g] = 12.34\n"
            ),
        )
        outcome = slicing.slice_mesh(mesh, out)
        assert outcome.ok, outcome.detail
        assert outcome.stats["estimated_time"] == "1h 2m 3s"
        assert outcome.stats["filament_grams"] == "12.34"

    def test_the_command_never_goes_through_a_shell(self, installed, monkeypatch, mesh, out):
        """A mesh path is a filename from disk; running it through a shell would
        make its contents executable."""
        seen = _started(monkeypatch)
        slicing.slice_mesh(mesh, out)
        assert isinstance(seen["argv"], list)
        assert seen["kwargs"].get("shell") in (None, False)

    def test_the_child_is_cpu_limited(self, installed, monkeypatch, mesh, out):
        """The mesh is untrusted input to a large C++ parser, and a wall clock
        does not stop it burning a core."""
        seen = _started(monkeypatch)
        slicing.slice_mesh(mesh, out)
        assert callable(seen["kwargs"].get("preexec_fn"))


class TestAdviceAboutAPrintItStillMade:
    """The slicer warns and exits zero, so nothing used to read it."""

    #: The real output, from running the scaled dining table in the API image.
    REAL = """10 => Processing triangulated mesh
65 => Searching support spots
69 => Alert if supports needed
print warning: Detected print stability issues:

model.stl
Floating bridge anchors, Low bed adhesion, Long bridging extrusions

Consider enabling supports.
Also consider enabling brim.
89 => Calculating overhanging perimeters
90 => Exporting G-code to /tmp/out.gcode
Slicing result exported to /tmp/out.gcode"""

    def _writes_saying(self, said: str):
        def run(argv, **_kwargs):
            with open(_output_path(argv), "w") as handle:
                handle.write("G28\n")
            return subprocess.CompletedProcess(argv, 0, said, "")

        return run

    def test_the_advice_reaches_the_outcome(self, installed, monkeypatch, mesh, out):
        monkeypatch.setattr(slicing, "_run_bounded", self._writes_saying(self.REAL))
        outcome = slicing.slice_mesh(mesh, out)
        assert outcome.ok is True
        assert "stability issues" in outcome.warning
        assert "Consider enabling supports." in outcome.warning

    def test_the_progress_around_it_is_not_carried_with_it(self):
        # Its output interleaves the two, so taking the last few lines -- which
        # is what the failure branches do -- picks up progress rather than the
        # thing worth reading.
        monkeypatched = subprocess.CompletedProcess([], 0, self.REAL, "")
        said = slicing._warning_from(monkeypatched)
        assert "Exporting G-code" not in said
        assert "Processing triangulated mesh" not in said

    def test_the_containers_noise_is_not_read_out_as_advice(self):
        # A block that runs to the end of stdout used to continue into stderr,
        # where this container's own graphics complaints live -- and what comes
        # back here is put in front of the reader verbatim.
        said = slicing._warning_from(
            subprocess.CompletedProcess(
                [],
                0,
                "10 => Processing\nprint warning: Low bed adhesion.\nConsider a brim.",
                "libGL error: MESA-LOADER: failed to open swrast\n"
                "Gtk-Message: Failed to load module\n"
                "QStandardPaths: XDG_RUNTIME_DIR not set",
            )
        )
        assert said == "Low bed adhesion. Consider a brim."

    def test_advice_on_stderr_is_still_read(self):
        # Whichever stream holds it. Only the reading of one past its end stops.
        said = slicing._warning_from(
            subprocess.CompletedProcess([], 0, "10 => Processing\n", "print warning: Warped.")
        )
        assert said == "Warped."

    def test_every_block_survives_not_just_the_first(self):
        # The slicer says its piece, carries on slicing, and says another.
        said = slicing._warning_from(
            subprocess.CompletedProcess(
                [],
                0,
                "print warning: First problem.\n50 => Slicing\nprint warning: Second problem.\n"
                "60 => Done",
                "",
            )
        )
        assert said == "First problem. Second problem."

    def test_the_label_is_not_read_out_and_the_case_is_not_load_bearing(self):
        # "print warning:" is how the slicer marks it, not part of what it says.
        said = slicing._warning_from(
            subprocess.CompletedProcess([], 0, "Print Warning: Low bed adhesion.", "")
        )
        assert said == "Low bed adhesion."

    def test_a_clean_run_says_nothing(self, installed, monkeypatch, mesh, out):
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            self._writes_saying("10 => Processing\n90 => Exporting\nSlicing result exported."),
        )
        assert slicing.slice_mesh(mesh, out).warning == ""


class TestNothingHalfWrittenSurvives:
    """The caller treats the file's presence as evidence of a finished slice."""

    def test_a_timeout_leaves_nothing_under_the_final_name(self, installed, monkeypatch, mesh, out):
        def die(argv, **_k):
            # What a killed slicer leaves: a part-file with a truncated job.
            with open(_output_path(argv), "w") as handle:
                handle.write("G28\nG1 X1 ; cut off here")
            raise subprocess.TimeoutExpired("prusa-slicer", 1)

        monkeypatch.setattr(slicing, "_run_bounded", die)
        outcome = slicing.slice_mesh(mesh, out, timeout=1)
        assert not outcome.ok
        assert not os.path.exists(out)
        assert not os.path.exists(out + slicing.PART_SUFFIX)

    def test_a_timeout_leaves_nothing_where_the_slicer_writes_before_renaming(
        self, installed, monkeypatch, mesh, out
    ):
        def die(argv, **_k):
            with open(_output_path(argv) + ".tmp", "w") as handle:
                handle.write("G28\nG1 X1 ; cut off here")
            raise subprocess.TimeoutExpired("prusa-slicer", 1)

        monkeypatch.setattr(slicing, "_run_bounded", die)

        assert not slicing.slice_mesh(mesh, out, timeout=1).ok
        assert not os.path.exists(out + slicing.PART_SUFFIX + ".tmp")

    def test_a_slicer_a_signal_ended_leaves_nothing_where_it_writes_before_renaming(
        self, installed, monkeypatch, mesh, out
    ):
        def die(argv, **_k):
            with open(_output_path(argv) + ".tmp", "w") as handle:
                handle.write("G28\nG1 X1 ; cut off here")
            return subprocess.CompletedProcess(argv, -signal.SIGKILL, "", "")

        monkeypatch.setattr(slicing, "_run_bounded", die)

        assert not slicing.slice_mesh(mesh, out).ok
        assert not os.path.exists(out + slicing.PART_SUFFIX + ".tmp")

    def test_a_slicer_its_limits_cannot_be_set_on_fails_rather_than_raising(
        self, installed, monkeypatch, mesh, out
    ):
        # A process already held to a lower hard limit cannot raise it for the child.
        def refuse(argv, **_k):
            raise subprocess.SubprocessError("Exception occurred in preexec_fn.")

        monkeypatch.setattr(slicing, "_run_bounded", refuse)

        outcome = slicing.slice_mesh(mesh, out)

        assert not outcome.ok
        assert "limits" in outcome.detail

    def test_a_refused_model_leaves_nothing_under_the_final_name(
        self, installed, monkeypatch, mesh, out
    ):
        monkeypatch.setattr(slicing, "_run_bounded", _writes("G28\npartial", code=1))
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert not os.path.exists(out)
        assert not os.path.exists(out + slicing.PART_SUFFIX)

    def test_what_an_earlier_slice_left_is_not_taken_for_this_one(
        self, installed, monkeypatch, mesh, out
    ):
        # A stopped slice of an earlier release left its file past the cap.
        with open(out + slicing.PART_SUFFIX + ".tmp", "wb") as handle:
            handle.write(bytes(200))
        monkeypatch.setattr(slicing, "_run_bounded", _writes("", code=1))

        outcome = slicing.slice_mesh(mesh, out, max_bytes=100)

        assert not outcome.ok
        assert "cap" not in outcome.detail

    def test_a_failed_slice_does_not_disturb_the_last_good_one(
        self, installed, monkeypatch, mesh, out
    ):
        """A retry that fails must not take away what was already printable."""
        with open(out, "w") as handle:
            handle.write("G28\n; the good one\n")
        monkeypatch.setattr(slicing, "_run_bounded", _writes("G28\npartial", code=1))
        assert not slicing.slice_mesh(mesh, out).ok
        with open(out) as handle:
            assert "the good one" in handle.read()

    def test_success_moves_the_part_file_into_place(self, installed, monkeypatch, mesh, out):
        monkeypatch.setattr(slicing, "_run_bounded", _writes("G28\n; done\n"))
        outcome = slicing.slice_mesh(mesh, out)
        assert outcome.ok, outcome.detail
        assert os.path.exists(out)
        assert not os.path.exists(out + slicing.PART_SUFFIX)


class TestTheGCodeCap:
    """The slicer writes no more G-code than a cap, held while it writes."""

    def test_g_code_past_the_cap_fails_names_the_cap_and_leaves_nothing(
        self, installed, monkeypatch, mesh, out
    ):
        monkeypatch.setattr(slicing, "_run_bounded", _writes("G" * 101))

        outcome = slicing.slice_mesh(mesh, out, max_bytes=100)

        assert not outcome.ok
        assert "100-byte cap" in outcome.detail
        assert "CADLESS_SLICER_MAX_BYTES" in outcome.detail
        assert not os.path.exists(out)
        assert not os.path.exists(out + slicing.PART_SUFFIX)

    def test_g_code_of_the_cap_s_size_is_kept(self, installed, monkeypatch, mesh, out):
        monkeypatch.setattr(slicing, "_run_bounded", _writes("G" * 100))

        assert slicing.slice_mesh(mesh, out, max_bytes=100).ok

    @pytest.mark.skipif(not hasattr(signal, "SIGXFSZ"), reason="the file-size signal is POSIX's")
    def test_a_slicer_the_file_size_signal_ended_is_past_the_cap(
        self, installed, monkeypatch, mesh, out
    ):
        # Wherever it was writing: only the limit the cap sets sends that signal.
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **_k: subprocess.CompletedProcess(argv, -signal.SIGXFSZ, "", ""),
        )

        assert "100-byte cap" in slicing.slice_mesh(mesh, out, max_bytes=100).detail

    def test_the_cap_is_the_setting_s_unless_one_is_given(self, installed, monkeypatch, mesh, out):
        monkeypatch.setattr(config.settings, "slicer_max_bytes", 100)
        monkeypatch.setattr(slicing, "_run_bounded", _writes("G" * 101))

        assert "100-byte cap" in slicing.slice_mesh(mesh, out).detail

    @pytest.mark.skipif(sys.platform != "linux", reason="the file-size limit is POSIX's")
    @pytest.mark.parametrize(
        "script",
        [
            'while [ "$1" != "--output" ]; do shift; done\nexec head -c 1000 /dev/zero > "$2.tmp"\n',
            "import sys\n"
            "with open(sys.argv[sys.argv.index('--output') + 1] + '.tmp', 'wb') as f:\n"
            "    f.write(bytes(1000))\n",
            'while [ "$1" != "--output" ]; do shift; done\n'
            'printf G28 > "$2.tmp"\n'
            'exec head -c 1000 /dev/zero > "$2.tmp.postprocess"\n',
        ],
        ids=["ended-by-the-signal", "failing-the-write", "while-post-processing"],
    )
    def test_the_cap_holds_while_the_slicer_writes(self, monkeypatch, mesh, out, tmp_path, script):
        # A slicer that would write ten times the cap, where PrusaSlicer writes
        # it, beside the path it was given until it is done: the limit it runs
        # under stops it one byte past the cap, so no more reaches the disk, and
        # what it wrote does not stay there. A C program ends on the limit's
        # signal; Python ignores it, and the write fails instead.
        slicer = tmp_path / "slicer"
        shebang = "#!/bin/sh\n" if script.startswith("while") else f"#!{sys.executable}\n"
        slicer.write_text(shebang + script)
        slicer.chmod(0o755)
        monkeypatch.setattr(slicing, "find_slicer", lambda: str(slicer))
        written: list[int] = []
        discard = slicing._discard

        def weighing(path):
            if os.path.exists(path):
                written.append(os.path.getsize(path))
            discard(path)

        monkeypatch.setattr(slicing, "_discard", weighing)

        outcome = slicing.slice_mesh(mesh, out, max_bytes=100)

        assert "100-byte cap" in outcome.detail
        assert 101 in written
        assert not [p for p in os.listdir(os.path.dirname(out)) if p.startswith("print")]


@pytest.mark.skipif(sys.platform != "linux", reason="the CPU limit's signals are Linux's")
def test_a_slicer_busy_on_every_processor_it_is_given_ends_on_the_clock(
    monkeypatch, mesh, out, tmp_path
):
    # The slicer runs threads of its own. Its CPU limit was its clock, as if it
    # ran one thread, so busy on every processor it ran out of CPU time long
    # before the clock.
    slicer = busy_on_every_processor(tmp_path / "slicer")
    monkeypatch.setattr(slicing, "find_slicer", lambda: str(slicer))

    outcome = slicing.slice_mesh(mesh, out, timeout=3)

    assert not outcome.ok
    assert "did not finish" in outcome.detail


def _script_slicer(tmp_path: Path, body: str) -> str:
    """A slicer written as a Python script: ``body`` runs with ``out`` bound to
    where it was told to write, and ``err`` and ``std`` to its streams as bytes."""
    slicer = tmp_path / "script-slicer"
    slicer.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "out = sys.argv[sys.argv.index('--output') + 1]\n"
        "err, std = sys.stderr.buffer, sys.stdout.buffer\n" + body
    )
    slicer.chmod(0o755)
    return str(slicer)


def _kept_started(monkeypatch) -> list:
    """Every process the slicer is started as, recorded as it is started."""
    started: list = []
    popen = subprocess.Popen

    def recording(*args, **kwargs):
        started.append(popen(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(slicing.subprocess, "Popen", recording)
    return started


def _gone(pid: int, within: float = 3.0) -> bool:
    """Whether process ``pid`` has ended within ``within`` seconds: no longer
    there, or, where ``/proc`` shows it, a zombie left for whoever adopted it to
    reap."""
    until = time.monotonic() + within
    while True:
        try:
            with open(f"/proc/{pid}/stat") as stat:
                if stat.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except FileNotFoundError:
            if os.path.isdir("/proc/self"):
                return True
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
        if time.monotonic() > until:
            return False
        time.sleep(0.05)


def _open_fds() -> int:
    """How many file descriptors this process holds."""
    return len(os.listdir("/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"))


#: What a flood writes: well past anything kept, written a block at a time, and
#: bounded, so a regression costs the test this much and no more.
_FLOOD_BYTES = 64 * 1024 * 1024


class TestWhatTheSlicerWritesBack:
    """The slicer's streams are read in the API process, whose memory every request shares."""

    @pytest.mark.parametrize("stream", ["err", "std"])
    def test_a_flood_costs_a_bounded_amount_and_its_last_words_still_reach_the_reader(
        self, monkeypatch, mesh, out, tmp_path, stream
    ):
        # A flood took the API to gigabytes. What the reader is told is the
        # slicer's last lines, so those must survive whatever came before them.
        slicer = _script_slicer(
            tmp_path,
            f"block = b'x' * (1024 * 1024) + b'\\n'\n"
            f"for _ in range({_FLOOD_BYTES // (1024 * 1024)}):\n"
            f"    {stream}.write(block)\n"
            f"{stream}.write(b'Slicing failed.\\nError:\\nObject too tall for the print volume\\n')\n"
            "sys.exit(1)\n",
        )
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)

        tracemalloc.start()
        try:
            outcome = slicing.slice_mesh(mesh, out)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert peak < 8 * 1024 * 1024, f"reading the slicer back held {peak} bytes"
        assert "refused" in outcome.detail and "too tall" in outcome.detail

    def test_bytes_that_are_not_utf_8_give_the_slicer_s_refusal(
        self, monkeypatch, mesh, out, tmp_path
    ):
        slicer = _script_slicer(
            tmp_path, "err.write(b'\\xff\\xfe Object too tall\\n')\nsys.exit(1)\n"
        )
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)

        outcome = slicing.slice_mesh(mesh, out)

        assert not outcome.ok
        assert "refused" in outcome.detail and "Object too tall" in outcome.detail

    def test_the_first_lines_of_a_flood_are_kept_as_well_as_its_last(self, tmp_path):
        slicer = _script_slicer(
            tmp_path,
            "err.write(b'Reading the model\\n')\n"
            f"err.write(b'x' * {4 * slicing.KEEP_BYTES})\n"
            "err.write(b'\\nObject too tall\\n')\n",
        )

        done = slicing._run_bounded([slicer, "--output", "unused"], timeout=30, preexec_fn=None)

        assert done.stderr.startswith("Reading the model\n")
        assert done.stderr.endswith("\nObject too tall\n")

    def test_a_slicer_past_its_clock_is_ended_on_it(self, monkeypatch, mesh, out, tmp_path):
        mine = tmp_path / "pid"
        slicer = _script_slicer(
            tmp_path,
            f"import os, time\nopen({str(mine)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n",
        )
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)
        started = time.monotonic()

        outcome = slicing.slice_mesh(mesh, out, timeout=1)

        assert "did not finish" in outcome.detail
        assert time.monotonic() - started < 5
        assert _gone(int(mine.read_text()))

    def test_what_the_slicer_started_is_ended_with_it(self, monkeypatch, mesh, out, tmp_path):
        # A program the slicer started holds its streams open past it. Read
        # until they closed, the slice waited on that program, a thread and a
        # pipe left behind for each slice; now it ends with the slicer.
        theirs = tmp_path / "pid"
        slicer = _script_slicer(
            tmp_path,
            "import os, time\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    time.sleep(60)\n"
            "    os._exit(0)\n"
            f"open({str(theirs)!r}, 'w').write(str(pid))\n"
            "open(out, 'w').write('G28\\n')\n",
        )
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)
        started_as = _kept_started(monkeypatch)
        threads, fds = threading.active_count(), _open_fds()
        started = time.monotonic()

        outcome = slicing.slice_mesh(mesh, out, timeout=10)

        assert outcome.ok, outcome.detail
        assert time.monotonic() - started < 5
        assert _gone(int(theirs.read_text()))
        assert threading.active_count() == threads
        assert _open_fds() == fds
        assert started_as[0].stdout.closed and started_as[0].stderr.closed

    def test_what_a_slicer_that_closed_its_streams_started_is_ended_with_it(
        self, monkeypatch, mesh, out, tmp_path
    ):
        # Its streams closed before it exited, so the read ended first: its
        # exit is still waited on, and its group killed, before it is reaped.
        theirs = tmp_path / "pid"
        slicer = _script_slicer(
            tmp_path,
            "import os, time\n"
            "open(out, 'w').write('G28\\n')\n"
            "os.close(1)\n"
            "os.close(2)\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    time.sleep(60)\n"
            "    os._exit(0)\n"
            f"open({str(theirs)!r}, 'w').write(str(pid))\n"
            "time.sleep(0.5)\n"
            "os._exit(0)\n",
        )
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)

        outcome = slicing.slice_mesh(mesh, out, timeout=10)

        assert outcome.ok, outcome.detail
        assert _gone(int(theirs.read_text()))

    def test_a_slicer_that_closed_its_streams_is_still_held_to_its_clock(
        self, monkeypatch, mesh, out, tmp_path
    ):
        mine = tmp_path / "pid"
        slicer = _script_slicer(
            tmp_path,
            "import os, time\n"
            f"open({str(mine)!r}, 'w').write(str(os.getpid()))\n"
            "os.close(1)\n"
            "os.close(2)\n"
            "time.sleep(60)\n",
        )
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)
        started = time.monotonic()

        outcome = slicing.slice_mesh(mesh, out, timeout=1)

        assert "did not finish" in outcome.detail
        assert time.monotonic() - started < 5
        assert _gone(int(mine.read_text()))

    def test_a_slicer_reaped_elsewhere_is_read_as_having_exited(
        self, monkeypatch, mesh, out, tmp_path
    ):
        # Where SIGCHLD is ignored the kernel reaps it, and asking after it
        # fails once it has exited: that is its exit, not a slicer that could
        # not be started. Ignored for real, so a slicer still running is read
        # as running, and is not killed part-way through.
        slicer = _script_slicer(
            tmp_path, "import time\ntime.sleep(0.2)\nopen(out, 'w').write('G28\\n')\n"
        )
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)
        was = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        try:
            outcome = slicing.slice_mesh(mesh, out, timeout=10)
        finally:
            signal.signal(signal.SIGCHLD, was)

        assert outcome.ok, outcome.detail

    def test_a_group_that_cannot_be_signalled_once_the_slicer_exited_still_slices(
        self, monkeypatch, mesh, out, tmp_path
    ):
        # macOS answers a kill of a group holding only its exited, unreaped
        # slicer with EPERM rather than ESRCH. The slice was made all the same.
        slicer = _script_slicer(tmp_path, "open(out, 'w').write('G28\\n')\n")
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)

        def refused(_pgid, _sig):
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(slicing.os, "killpg", refused)

        outcome = slicing.slice_mesh(mesh, out, timeout=10)

        assert outcome.ok, outcome.detail
        assert Path(out).read_text() == "G28\n"

    def test_a_fault_after_the_slicer_started_is_not_read_as_a_missing_slicer(
        self, monkeypatch, mesh, out, tmp_path
    ):
        # Only the start can say the slicer is not there; a fault while it is
        # read back -- out of descriptors here -- leaves it reaped and is no
        # install hint.
        slicer = _script_slicer(tmp_path, "import time\ntime.sleep(60)\n")
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)
        started_as = _kept_started(monkeypatch)

        def no_descriptors():
            raise OSError(24, "Too many open files")

        monkeypatch.setattr(slicing.selectors, "DefaultSelector", no_descriptors)

        outcome = slicing.slice_mesh(mesh, out, timeout=10)

        assert not outcome.ok
        assert not outcome.missing, outcome.detail
        assert started_as[0].returncode is not None

    def test_a_cleanup_that_fails_still_reaps_the_slicer_and_reports_the_first_fault(
        self, monkeypatch, mesh, out, tmp_path
    ):
        slicer = _script_slicer(tmp_path, "import time\ntime.sleep(0.2)\n")
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)
        started_as = _kept_started(monkeypatch)

        def no_descriptors():
            raise OSError(24, "Too many open files")

        def refused(_pgid, _sig):
            raise OSError(22, "Invalid argument")

        monkeypatch.setattr(slicing.selectors, "DefaultSelector", no_descriptors)
        monkeypatch.setattr(slicing.os, "killpg", refused)

        outcome = slicing.slice_mesh(mesh, out, timeout=10)

        assert "Too many open files" in outcome.detail
        assert started_as[0].returncode is not None

    def test_a_slicer_not_there_when_started_is_reported_missing(
        self, monkeypatch, mesh, out, tmp_path
    ):
        gone = str(tmp_path / "vanished-slicer")
        monkeypatch.setattr(slicing, "find_slicer", lambda: gone)

        outcome = slicing.slice_mesh(mesh, out, timeout=10)

        assert outcome.missing, outcome.detail
        assert "could not be started" in outcome.detail

    def test_a_running_slicer_is_ended_when_the_server_shuts_down(self, tmp_path, monkeypatch):
        # It runs in a worker thread and a session of its own, so neither an
        # interrupt nor the terminal's SIGINT reaches it.
        slicer = _script_slicer(tmp_path, "import time\ntime.sleep(60)\n")
        started_as = _kept_started(monkeypatch)
        done: list = []
        reading = threading.Thread(
            target=lambda: done.append(
                slicing._run_bounded([slicer, "--output", "unused"], timeout=60, preexec_fn=None)
            )
        )
        reading.start()
        until = time.monotonic() + 5
        while not (started_as and started_as[0] in slicing._running):
            assert time.monotonic() < until, "the slicer was never registered"
            time.sleep(0.01)

        slicing.end_running()
        reading.join(1)

        assert not reading.is_alive()
        assert done[0].returncode == -signal.SIGKILL

    @pytest.mark.parametrize(
        ("body", "timeout", "fault"),
        [
            ("open(out, 'w').write('G28\\n')\n", 10, False),
            ("err.write(b'Object too tall\\n')\nsys.exit(1)\n", 10, False),
            ("import time\ntime.sleep(60)\n", 1, False),
            ("import time\ntime.sleep(60)\n", 10, True),
        ],
        ids=["sliced", "refused", "timed-out", "failed"],
    )
    def test_no_slicer_is_left_registered_however_its_run_ends(
        self, monkeypatch, mesh, out, tmp_path, body, timeout, fault
    ):
        # One left behind is one end_running would signal once its group's ID
        # could be another's.
        monkeypatch.setattr(slicing, "_running", set())
        monkeypatch.setattr(slicing, "find_slicer", lambda: _script_slicer(tmp_path, body))
        started_as = _kept_started(monkeypatch)
        if fault:

            def no_descriptors():
                raise OSError(24, "Too many open files")

            monkeypatch.setattr(slicing.selectors, "DefaultSelector", no_descriptors)

        slicing.slice_mesh(mesh, out, timeout=timeout)

        assert started_as[0].returncode is not None
        assert slicing._running == set()

    def test_a_slicer_is_no_longer_registered_when_it_is_reaped(
        self, monkeypatch, mesh, out, tmp_path
    ):
        slicer = _script_slicer(tmp_path, "open(out, 'w').write('G28\\n')\n")
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)
        registered_when_reaped: list[bool] = []
        popen = subprocess.Popen

        def started(*args, **kwargs):
            proc = popen(*args, **kwargs)
            wait = proc.wait

            def reaped(*a, **k):
                registered_when_reaped.append(proc in slicing._running)
                return wait(*a, **k)

            proc.wait = reaped
            return proc

        monkeypatch.setattr(slicing.subprocess, "Popen", started)

        outcome = slicing.slice_mesh(mesh, out, timeout=10)

        assert outcome.ok, outcome.detail
        assert registered_when_reaped and not any(registered_when_reaped)

    def test_a_reaped_slicer_s_group_is_not_signalled_at_shutdown(self, monkeypatch):
        reaped = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
        reaped.wait()
        monkeypatch.setattr(slicing, "_running", {reaped})
        signalled: list = []
        monkeypatch.setattr(slicing.os, "killpg", lambda *a: signalled.append(a))

        slicing.end_running()

        assert signalled == []

    def test_a_slice_of_absolute_paths_runs_where_the_working_directory_was_removed(
        self, monkeypatch, mesh, out, tmp_path
    ):
        slicer = _script_slicer(tmp_path, "open(out, 'w').write('G28\\n')\n")
        monkeypatch.setattr(slicing, "find_slicer", lambda: slicer)
        gone = tmp_path / "gone"
        gone.mkdir()
        monkeypatch.chdir(gone)
        gone.rmdir()

        outcome = slicing.slice_mesh(mesh, out)

        assert outcome.ok, outcome.detail
        assert Path(out).read_text() == "G28\n"


def test_the_api_ends_running_slicers_as_it_shuts_down(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import backend.app as backend_app
    from cadless.store import Store

    ended: list[bool] = []
    monkeypatch.setattr(slicing, "end_running", lambda: ended.append(True))
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(backend_app.create_app(store=store)):
        assert ended == []

    assert ended == [True]


class TestWhatIsKeptOfAStream:
    """Each of the slicer's streams is kept to its head and its tail."""

    K = slicing.KEEP_BYTES

    @staticmethod
    def _kept(data: bytes) -> str:
        kept = slicing._Kept()
        for at in range(0, len(data), 1000):
            kept.take(data[at : at + 1000])
        return kept.text()

    def test_a_stream_of_both_ends_size_is_kept_whole(self):
        data = b"h" * self.K + b"t" * self.K
        assert self._kept(data) == data.decode()

    def test_one_byte_more_drops_the_middle_and_keeps_both_ends_on_lines_of_their_own(self):
        data = b"H" + b"m" * (2 * self.K - 1) + b"T"
        text = self._kept(data)
        assert text == "H" + "m" * (self.K - 1) + "\n" + "m" * (self.K - 1) + "T"

    def test_a_character_across_where_the_ends_meet_is_read_whole(self):
        data = b"a" * (self.K - 1) + "\u00e9".encode() + b"\nObject too tall\n"
        assert self._kept(data) == data.decode()

    def test_a_byte_that_is_not_utf_8_in_the_tail_is_replaced(self):
        data = b"a" * (3 * self.K) + b"\xff Object too tall\n"
        assert self._kept(data).endswith("\ufffd Object too tall\n")

    def test_control_characters_are_dropped_and_line_ends_read_as_newlines(self):
        # What the slicer writes reaches a person: a terminal escape, a carriage
        # return that rewrites the line before it or a NUL is never its sentence.
        text = self._kept(b"one\r\ntwo\rthree\x1b[31m\x00\tfour\x1b[0m\n")
        assert text == "one\ntwo\nthree\tfour\n"

    def test_c1_controls_and_characters_that_reorder_text_are_dropped(self):
        # A right-to-left override shows a sentence other than the one written.
        written = "a\u0080b\u202ec\u2066d\u2069e\n"
        assert self._kept(written.encode()) == "abcde\n"

    @pytest.mark.parametrize(
        "written",
        ["a\x1b]0;title\x07b\n", "a\x1b]0;title\x1b\\b\n", "a\u009b31mb\n", "a\u009d0;t\u009cb\n"],
        ids=["osc-bel", "osc-st", "c1-csi", "c1-osc"],
    )
    def test_a_title_or_a_one_character_escape_leaves_no_text_behind(self, written):
        assert self._kept(written.encode()) == "ab\n"

    def test_characters_that_break_a_line_are_read_as_line_ends(self):
        # Where they were dropped, the two lines they part read as one.
        written = "a\x0bb\x0cc\x1cd\x1de\x1ef\u0085g\u2028h\u2029i\n"
        assert self._kept(written.encode()) == "a\nb\nc\nd\ne\nf\ng\nh\ni\n"

    def test_where_the_middle_was_dropped_the_tail_starts_at_a_whole_line(self):
        # Its first line is what was left of one cut in two, which an open
        # warning block would read on as advice.
        data = b"head\n" + b"x" * (3 * self.K) + b"print warning fragment\nlast\n"
        assert self._kept(data) == "head\n" + "x" * (self.K - 5) + "\nlast\n"

    @pytest.mark.parametrize(
        "end",
        [b"\n ", b"\r\n\r\n", b"\n\x1b[0m"],
        ids=["a-space", "crlf", "an-escape"],
    )
    def test_the_end_of_one_long_line_is_kept_whatever_blank_follows_it(self, end):
        data = b"x" * (3 * self.K) + b" Object too tall" + end
        assert "Object too tall" in self._kept(data)

    def test_a_tail_that_starts_where_a_line_does_keeps_that_line(self):
        # The middle dropped ends on a line end, so the tail's first line is whole.
        first = b"Error: Object too tall\n"
        tail = first + b"q" * (self.K - len(first) - 1) + b"\n"
        data = b"x" * (2 * self.K - 1) + b"\n" + tail
        assert "\nError: Object too tall\n" in self._kept(data)


class TestReadingStats:
    def test_an_unreadable_file_yields_nothing(self, tmp_path):
        assert slicing.read_stats(str(tmp_path / "absent.gcode")) == {}

    def test_a_file_without_a_summary_yields_nothing(self, tmp_path):
        path = tmp_path / "plain.gcode"
        path.write_text("G28\nG1 X1\n")
        assert slicing.read_stats(str(path)) == {}

    def test_the_summary_is_found_at_the_tail_of_a_large_file(self, tmp_path):
        path = tmp_path / "big.gcode"
        path.write_text("G1 X1 Y1\n" * 50_000 + "; filament used [g] = 7.5\n")
        assert slicing.read_stats(str(path))["filament_grams"] == "7.5"

    def test_the_summary_is_found_before_the_config_block(self, tmp_path):
        """PrusaSlicer writes the summary and *then* dumps every setting.

        A window sized for "the last few lines" lands inside that dump and finds
        nothing, and the confirmation dialog loses the numbers it exists for.
        """
        path = tmp_path / "real-shaped.gcode"
        path.write_text(
            "G1 X1 Y1\n" * 10_000
            + "; estimated printing time (normal mode) = 2h 30m 0s\n"
            + "; filament used [g] = 41.2\n"
            + f"; {slicing.CONFIG_BLOCK}\n"
            + "".join(f"; setting_{i} = value\n" for i in range(4000))
            + "; prusaslicer_config = end\n"
        )
        stats = slicing.read_stats(str(path))
        assert stats["estimated_time"] == "2h 30m 0s"
        assert stats["filament_grams"] == "41.2"

    def test_a_setting_inside_the_config_block_is_not_read_as_a_summary(self, tmp_path):
        """The dump contains lines shaped like the summary; they are not it."""
        path = tmp_path / "decoy.gcode"
        path.write_text(
            f"; {slicing.CONFIG_BLOCK}\n; filament used [g] = 999\n; prusaslicer_config = end\n"
        )
        assert "filament_grams" not in slicing.read_stats(str(path))


class TestNoServerPathInWhatTheReaderIsTold:
    """The slicer and the system name files by where they sit on the server, and
    what they say is rendered to the person printing: each path is cut to its
    last part, which still names the file and not where the server keeps it."""

    SAID = (
        "Exporting G-code to /data/projects/7/v3/print.gcode.part\n"
        "Loading of a model file failed: /data/projects/7/v3/model.stl"
    )

    @pytest.mark.parametrize(
        "returncode", [-11, 1, 0], ids=["a signal", "a refusal", "a zero exit with no file"]
    )
    def test_the_slicer_s_words_name_no_server_path(
        self, installed, monkeypatch, mesh, out, returncode
    ):
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **k: subprocess.CompletedProcess(argv, returncode, "", self.SAID),
        )
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert "/data" not in outcome.detail
        assert "failed: model.stl" in outcome.detail

    def test_the_slicer_s_advice_names_no_server_path(self, installed, monkeypatch, mesh, out):
        said = (
            "print warning: Detected print stability issues:\n\n"
            "/data/projects/7/v3/model.stl\nLow bed adhesion\n\nConsider enabling brim."
        )

        def run(argv, **_kwargs):
            with open(_output_path(argv), "w") as handle:
                handle.write("G28\n")
            return subprocess.CompletedProcess(argv, 0, said, "")

        monkeypatch.setattr(slicing, "_run_bounded", run)
        outcome = slicing.slice_mesh(mesh, out)
        assert outcome.ok is True
        assert "/data" not in outcome.warning
        assert "model.stl" in outcome.warning

    def test_a_file_that_could_not_be_put_in_place_names_no_server_path(
        self, installed, monkeypatch, mesh, out
    ):
        monkeypatch.setattr(slicing, "_run_bounded", _writes("G28\n"))

        def refuse(src, dst):
            raise PermissionError(13, "Permission denied", "/data/v/print.gcode.part", None, dst)

        monkeypatch.setattr(slicing.os, "replace", refuse)
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert "Permission denied" in outcome.detail
        assert "/data" not in outcome.detail and str(out) not in outcome.detail

    def test_a_data_directory_given_relative_reaches_no_reader(
        self, installed, monkeypatch, tmp_path
    ):
        monkeypatch.chdir(tmp_path)
        Path("runtime-db/7").mkdir(parents=True)
        Path("runtime-db/7/model.stl").write_text("solid m\nendsolid m\n")
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **k: subprocess.CompletedProcess(
                argv,
                -11,
                "",
                f"Loading of a model file failed: {argv[-1]}\n"
                f"Exporting G-code to {_output_path(argv)}",
            ),
        )
        outcome = slicing.slice_mesh("runtime-db/7/model.stl", "runtime-db/7/print.gcode")
        assert not outcome.ok
        assert "runtime-db" not in outcome.detail
        assert "failed: model.stl" in outcome.detail
        assert "print.gcode.part" in outcome.detail

    def test_a_refusal_of_any_length_is_told_bounded(self, installed, monkeypatch, mesh, out):
        # What the slicer writes is as long as it likes; what the reader is told is not.
        said = "Loading of a model file failed: /data/projects/7/v3/model.stl " + "x" * 100_000
        monkeypatch.setattr(
            slicing,
            "_run_bounded",
            lambda argv, **k: subprocess.CompletedProcess(argv, 1, "", said),
        )
        outcome = slicing.slice_mesh(mesh, out)
        assert outcome.detail.startswith("The slicer refused this model: Loading of a model")
        assert len(outcome.detail) <= len("The slicer refused this model: ") + TOLD_MOST
        assert "failed: model.stl" in outcome.detail

    def test_advice_of_any_length_is_told_bounded(self, installed, monkeypatch, mesh, out):
        said = "print warning: Detected print stability issues:\n\n" + "Low bed adhesion " * 10_000

        def run(argv, **_kwargs):
            with open(_output_path(argv), "w") as handle:
                handle.write("G28\n")
            return subprocess.CompletedProcess(argv, 0, said, "")

        monkeypatch.setattr(slicing, "_run_bounded", run)
        outcome = slicing.slice_mesh(mesh, out)
        assert outcome.ok is True
        assert outcome.warning.startswith("Detected print stability issues")
        assert len(outcome.warning) <= TOLD_MOST

    @pytest.mark.parametrize(
        ("raised", "missing", "said"),
        [
            (slicing._NotStarted, True, "could not be started"),
            (lambda text: OSError(5, text), False, "could not be run"),
        ],
        ids=["not-started", "not-run"],
    )
    def test_a_slicer_that_could_not_be_started_or_run_names_no_server_path(
        self, installed, monkeypatch, mesh, out, raised, missing, said
    ):
        gone = FileNotFoundError(2, "No such file or directory", "/opt/slicer/bin/prusa-slicer")

        def fails(argv, **_kwargs):
            raise raised(str(gone))

        monkeypatch.setattr(slicing, "_run_bounded", fails)
        outcome = slicing.slice_mesh(mesh, out)
        assert not outcome.ok
        assert (outcome.missing, said in outcome.detail) == (missing, True), outcome.detail
        assert "/opt" not in outcome.detail
        assert "prusa-slicer" in outcome.detail


def _xy_middle(path: str) -> tuple[float, float]:
    """The middle of a binary STL's footprint, as its file holds it."""
    import numpy as np

    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little")
    facet = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    facets = np.frombuffer(data, dtype=facet, count=count, offset=84)
    corners = facets["corners"].reshape(-1, 3)
    low, high = corners.min(axis=0), corners.max(axis=0)
    return float((low[0] + high[0]) / 2), float((low[1] + high[1]) / 2)


class TestATurnedModelIsCentredFirst:
    """Turned, the slicer turns a model about its file's origin, so one lying far
    from it prints away from where it was centred, or off the bed. Given a copy
    centred in its file, the turn leaves it in place."""

    @pytest.fixture
    def rail(self, tmp_path):
        from tests.stl_boxes import box_stl

        return box_stl(tmp_path / "rail.stl", (0, 0, 0), (1000, 100, 2))

    @staticmethod
    def _given(monkeypatch, answer=None) -> list[tuple[str, tuple[float, float] | None]]:
        """What the slicer is handed, and the middle of its footprint where it is a
        binary STL; the slicer then writes G-code, or does what ``answer`` does."""
        given: list[tuple[str, tuple[float, float] | None]] = []

        def run(argv, **kwargs):
            path = argv[-1]
            try:
                given.append((path, _xy_middle(path)))
            except ValueError:
                given.append((path, None))
            return (answer or _writes("G28\n"))(argv, **kwargs)

        monkeypatch.setattr(slicing, "_run_bounded", run)
        return given

    @staticmethod
    def _dirs(tmp_path) -> list[Path]:
        return [entry for entry in tmp_path.iterdir() if entry.is_dir()]

    def test_the_slicer_is_given_it_centred_in_its_file(self, installed, monkeypatch, rail, out):
        given = self._given(monkeypatch)

        assert slicing.slice_mesh(rail, out, rotate_degrees=90.0).ok

        ((path, middle),) = given
        assert path != rail and os.path.basename(path) == "rail.stl"
        assert middle == pytest.approx((0.0, 0.0))

    def test_the_copy_is_made_beside_the_g_code(self, installed, monkeypatch, rail, out):
        given = self._given(monkeypatch)

        slicing.slice_mesh(rail, out, rotate_degrees=90.0)

        ((path, _),) = given
        assert Path(path).parent.parent == Path(out).parent

    def test_the_model_s_own_file_is_left_as_it_was(self, installed, monkeypatch, rail, out):
        kept = Path(rail).read_bytes()
        self._given(monkeypatch)

        slicing.slice_mesh(rail, out, rotate_degrees=90.0)

        assert Path(rail).read_bytes() == kept

    def test_the_copy_is_removed_once_the_slicer_has_run(
        self, installed, monkeypatch, rail, out, tmp_path
    ):
        self._given(monkeypatch)

        slicing.slice_mesh(rail, out, rotate_degrees=90.0)

        assert self._dirs(tmp_path) == []

    @pytest.mark.parametrize("ending", ["refused", "timed out"])
    def test_the_copy_is_removed_however_the_slicer_ends(
        self, installed, monkeypatch, rail, out, tmp_path, ending
    ):
        def answer(argv, **_kwargs):
            if ending == "timed out":
                raise subprocess.TimeoutExpired(argv, 1)
            return subprocess.CompletedProcess(argv, 1, "", "no")

        self._given(monkeypatch, answer)

        assert not slicing.slice_mesh(rail, out, rotate_degrees=90.0).ok
        assert self._dirs(tmp_path) == []

    def test_a_copy_cut_short_by_a_fault_is_removed(
        self, installed, monkeypatch, rail, out, tmp_path
    ):
        passes: list[int] = []

        def failing(handle, count):
            """The footprint is read whole; the copy fails once it is begun."""
            passes.append(count)
            yield from binary_stl.facet_blocks(handle, count)
            if len(passes) == 2:
                raise RuntimeError("the disk went away")

        monkeypatch.setattr(slicing, "facet_blocks", failing)
        self._given(monkeypatch)

        with pytest.raises(RuntimeError):
            slicing.slice_mesh(rail, out, rotate_degrees=90.0)

        assert self._dirs(tmp_path) == []

    def test_a_mesh_that_ends_before_its_facets_is_given_as_it_is(
        self, installed, monkeypatch, rail, out, tmp_path
    ):
        """Its length is read before it is, so a file that shrank in between is
        found short while it is read."""
        monkeypatch.setattr(slicing, "facet_count", lambda opening, length: 13)
        given = self._given(monkeypatch)

        assert slicing.slice_mesh(rail, out, rotate_degrees=90.0).ok

        assert [path for path, _ in given] == [rail]
        assert self._dirs(tmp_path) == []

    def test_a_mesh_read_in_several_blocks_is_centred_as_a_whole(
        self, installed, monkeypatch, rail, out
    ):
        """Each block's own middle is not the model's."""
        monkeypatch.setattr(binary_stl, "BLOCK", 5)
        given = self._given(monkeypatch)

        slicing.slice_mesh(rail, out, rotate_degrees=90.0)

        ((_, middle),) = given
        assert middle == pytest.approx((0.0, 0.0))

    def test_a_model_not_turned_is_given_as_it_is(self, installed, monkeypatch, rail, out):
        given = self._given(monkeypatch)

        slicing.slice_mesh(rail, out)

        assert [path for path, _ in given] == [rail]

    def test_an_ascii_stl_is_given_as_it_is(self, installed, monkeypatch, tmp_path, out):
        """Long enough to hold a binary header, and read as one, it is not one."""
        ascii_stl = tmp_path / "model.stl"
        ascii_stl.write_text(
            "solid model\n facet normal 0 0 1\n  outer loop\n"
            + "   vertex 0 0 0\n   vertex 1 0 0\n   vertex 0 1 0\n"
            + "  endloop\n endfacet\nendsolid model\n"
        )
        given = self._given(monkeypatch)

        slicing.slice_mesh(str(ascii_stl), out, rotate_degrees=90.0)

        assert [path for path, _ in given] == [str(ascii_stl)]
        assert self._dirs(tmp_path) == []

    def test_a_mesh_holding_a_point_that_is_no_number_is_given_as_it_is(
        self, installed, monkeypatch, rail, out, tmp_path
    ):
        data = bytearray(Path(rail).read_bytes())
        data[84 + 12 : 84 + 16] = struct.pack("<f", float("nan"))
        Path(rail).write_bytes(bytes(data))
        given = self._given(monkeypatch)

        slicing.slice_mesh(rail, out, rotate_degrees=90.0)

        assert [path for path, _ in given] == [rail]
        assert self._dirs(tmp_path) == []


@pytest.mark.parametrize("make", ["pipe", "link"])
def test_a_mesh_that_is_not_a_plain_file_is_refused_before_the_slicer_runs(
    installed, monkeypatch, tmp_path, out, make, not_waited_on
):
    from tests.stl_boxes import box_stl

    mesh = tmp_path / "part.stl"
    if make == "pipe":
        os.mkfifo(mesh)
    else:
        mesh.symlink_to(box_stl(tmp_path / "real.stl", (0, 0, 0), (10, 10, 10)))
    monkeypatch.setattr(slicing, "_run_bounded", lambda *a, **k: pytest.fail("it was sliced"))

    with not_waited_on():
        outcome = slicing.slice_mesh(str(mesh), out)

    assert (outcome.ok, outcome.detail) == (False, "The model file to print is not a plain file.")


@pytest.mark.parametrize("make", ["pipe", "link"])
def test_a_mesh_that_is_not_a_plain_file_is_not_centred_or_waited_on(tmp_path, make, not_waited_on):
    from tests.stl_boxes import box_stl

    mesh = tmp_path / "part.stl"
    if make == "pipe":
        os.mkfifo(mesh)
    else:
        mesh.symlink_to(box_stl(tmp_path / "real.stl", (0, 0, 0), (10, 10, 10)))
    (tmp_path / "out").mkdir()

    with not_waited_on():
        centred = slicing._centred(str(mesh), str(tmp_path / "out"))

    assert centred is None


def test_a_link_where_the_centred_copy_goes_is_not_written_through(tmp_path):
    from tests.stl_boxes import box_stl

    mesh = box_stl(tmp_path / "part.stl", (0, 0, 0), (10, 10, 10))
    secret = tmp_path / "secret"
    secret.write_bytes(b"kept")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "part.stl").symlink_to(secret)

    assert slicing._centred(str(mesh), str(tmp_path / "out")) is None
    assert secret.read_bytes() == b"kept"


def test_a_link_in_place_of_the_centred_copy_s_directory_has_nothing_removed(tmp_path):
    from tests.stl_boxes import box_stl

    mesh = box_stl(tmp_path / "part.stl", (0, 0, 0), (10, 10, 10))
    (tmp_path / "elsewhere").mkdir()
    victim = tmp_path / "elsewhere" / "part.stl"
    victim.write_bytes(b"not the copy")
    (tmp_path / "out").symlink_to(tmp_path / "elsewhere")

    assert slicing._centred(str(mesh), str(tmp_path / "out")) is None
    assert victim.read_bytes() == b"not the copy"


def test_a_centred_copy_that_fails_while_written_is_not_left(tmp_path, monkeypatch):
    from tests.stl_boxes import box_stl

    mesh = box_stl(tmp_path / "part.stl", (0, 0, 0), (10, 10, 10))
    (tmp_path / "out").mkdir()
    read, reads = slicing.facet_blocks, []

    def ends_early_the_second_time(given, count):
        reads.append(count)
        if len(reads) == 2:
            raise ValueError("the mesh ended before its count")
        return read(given, count)

    monkeypatch.setattr(slicing, "facet_blocks", ends_early_the_second_time)

    assert slicing._centred(str(mesh), str(tmp_path / "out")) is None
    assert list((tmp_path / "out").iterdir()) == []


def test_a_centred_copy_that_fails_while_written_takes_nothing_back_through_a_link(
    tmp_path, monkeypatch
):
    from tests.stl_boxes import box_stl

    mesh = box_stl(tmp_path / "part.stl", (0, 0, 0), (10, 10, 10))
    out, moved, elsewhere = tmp_path / "out", tmp_path / "moved", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir()
    victim = elsewhere / "part.stl"
    victim.write_bytes(b"not the copy")
    read, reads = slicing.facet_blocks, []

    def swap_and_fail(given, count):
        reads.append(count)
        if len(reads) == 2:
            out.rename(moved)
            out.symlink_to(elsewhere)
            raise ValueError("the mesh ended before its count")
        return read(given, count)

    monkeypatch.setattr(slicing, "facet_blocks", swap_and_fail)

    assert slicing._centred(str(mesh), str(out)) is None
    assert victim.read_bytes() == b"not the copy"
    assert list(moved.iterdir()) == []


def test_a_link_in_place_of_the_centred_copy_s_empty_directory_is_not_written_into(tmp_path):
    from tests.stl_boxes import box_stl

    mesh = box_stl(tmp_path / "part.stl", (0, 0, 0), (10, 10, 10))
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "out").symlink_to(tmp_path / "elsewhere")

    assert slicing._centred(str(mesh), str(tmp_path / "out")) is None
    assert list((tmp_path / "elsewhere").iterdir()) == []
