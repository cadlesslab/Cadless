"""Tests for the repository leak guard (tools/leak_guard.py).

Violation samples are assembled from fragments so this file itself stays
clean under the guard's own scan.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_GUARD = _ROOT / "tools" / "leak_guard.py"


def _load():
    spec = importlib.util.spec_from_file_location("leak_guard", _GUARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


leak_guard = _load()

INTERNAL_SAMPLES = {
    "ticket": "VT3-" + "1234",
    "tracker key": "INNOL-" + "83",
    "tracker key lowercased": "innol-" + "9",
    "design-docs path": "see " + "plan" + "-docs" + "/500-public-release.md",
    "dev path": "/home/" + "ubuntu" + "/data/catalog",
    "infra host": "https://" + "fold" + "less" + ".ai/page",
    "internal domain": "https://" + "inno" + "lingua" + ".ai",
    "platform endpoint": "https://api." + "cad" + "less" + ".ai/v1/packages",
    "platform endpoint bare": "https://" + "cad" + "less" + ".ai/pricing",
    "platform endpoint with a port": "connect to " + "cad" + "less" + ".ai:443",
    "platform settings key": "CADLESS_" + "MARKET" + "_API_BASE",
    # The hosted half spells this one lowercased on the field it declares, so a
    # case-sensitive pattern would miss the form most likely to be copied back.
    "platform settings key lowercased": "    " + "market" + "_api_base" + ": str = ...",
    "platform namespace underscored": "from " + "cad" + "less" + "_market.client import X",
    "platform namespace hyphenated": "pip install " + "cad" + "less" + "-market",
    # The other repository's own name. A reader needs the shape, not the name.
    "platform repository name": "see the " + "cad" + "less" + "-platform repo",
    "platform repository underscored": "import " + "cad" + "less" + "_platform",
    "platform authoring directory": "run " + "catalog_" + "authoring" + "/bake.py",
    "platform plugin directory": "vendored from " + "engine_" + "plugin" + "/panel",
}

SECRET_SAMPLES = {
    "anthropic key": "sk-ant-" + "a" * 24,
    "aws key": "AKIA" + "A" * 16,
    "github token": "ghp_" + "a" * 36,
    "slack token": "xoxb-" + "123456789012",
    "private key block": "-----BEGIN " + "PRIVATE KEY-----",
}


def test_clean_tree_passes(tmp_path):
    (tmp_path / "main.py").write_text("print('a clean build123d file')\n")
    assert leak_guard.scan_tree(tmp_path) == []
    assert leak_guard.run(tmp_path) is True


@pytest.mark.parametrize("sample", list(INTERNAL_SAMPLES.values()), ids=list(INTERNAL_SAMPLES))
def test_detects_internal_references(tmp_path, sample):
    (tmp_path / "doc.md").write_text(f"prose\n{sample}\nmore prose\n")
    findings = leak_guard.scan_tree(tmp_path)
    assert findings and all("doc.md" in finding for finding in findings)
    assert leak_guard.run(tmp_path) is False


@pytest.mark.parametrize("sample", list(SECRET_SAMPLES.values()), ids=list(SECRET_SAMPLES))
def test_detects_credential_shapes(tmp_path, sample):
    (tmp_path / "config.py").write_text(f"TOKEN = '{sample}'\n")
    assert leak_guard.scan_tree(tmp_path)
    assert leak_guard.run(tmp_path) is False


def test_project_name_and_clone_url_are_not_platform_endpoints(tmp_path):
    # The platform patterns name a hosted service, not this project. The
    # repository's own name, its clone URL and the package name all share the
    # prefix — matching those would fire on CONTRIBUTING.md and the README
    # forever, and this guard has no allowlist to except them with.
    (tmp_path / "CONTRIBUTING.md").write_text(
        "git clone https://github.com/cadlesslab/Cadless.git\n"
        "The Python package is `cadless` and config uses the CADLESS_ prefix.\n"
        "Open http://localhost:8800 to browse the bundled catalog.\n"
        "The marketplace and the catalog are described in the extension guides.\n"
        "A hosted platform exists; this repository does not contain it.\n"
    )
    assert leak_guard.run(tmp_path) is True


def test_the_projects_own_dotted_namespace_is_not_a_hosted_endpoint(tmp_path):
    # The domain pattern ends on a word boundary. Without it, any module of this
    # project's own whose name merely starts with those two letters would read as
    # the hosted endpoint — and with no allowlist, the only remedy would be
    # editing the guard on the day such a module is legitimately added.
    # Assembled from fragments like every other sample here: spelled out, these
    # two would carry the hosted domain as a substring, and a coarse audit grep
    # over the published tree would flag this file forever.
    ns = "cad" + "less" + "."
    (tmp_path / "importer.py").write_text(
        f"from {ns}airflow_adapter import schedule\n# see also {ns}aiff for fixtures\n"
    )
    assert leak_guard.run(tmp_path) is True


def test_skips_git_internals_and_binaries(tmp_path):
    hidden = tmp_path / ".git"
    hidden.mkdir()
    (hidden / "config").write_text("VT3-" + "9999\n")
    (tmp_path / "mesh.glb").write_bytes(b"VT3-" + b"9999")
    (tmp_path / "ok.txt").write_text("hello\n")  # a tree with nothing to read fails
    assert leak_guard.run(tmp_path) is True


def test_skips_git_pointer_file_in_a_linked_worktree(tmp_path):
    # In a linked worktree .git is a file holding an absolute gitdir path, not
    # a directory, so pruning by directory name alone never reaches it.
    (tmp_path / ".git").write_text("gitdir: /home/" + "ubuntu" + "/repo/.git/worktrees/wt\n")
    (tmp_path / "ok.txt").write_text("hello\n")  # a tree with nothing to read fails
    assert leak_guard.run(tmp_path) is True


def test_scans_ascii_cad_exports(tmp_path):
    # STEP and OBJ are ASCII, not binary: a STEP FILE_NAME header carries an
    # author and organisation, and the OBJ header carries the exporter's own
    # banner. Skipping them by suffix would hand the guard a blind spot in the
    # part of the tree most likely to quote a machine or a person.
    (tmp_path / "model.obj").write_text("# exported by\nVT3-" + "1234\n")
    (tmp_path / "model.step").write_text("FILE_NAME('/home/" + "ubuntu" + "/a.step');\n")
    findings = leak_guard.scan_tree(tmp_path)
    assert {finding.split("] ", 1)[1].split(":")[0] for finding in findings} == {
        "model.obj",
        "model.step",
    }


def test_scans_a_file_named_like_a_skipped_directory(tmp_path):
    # Only .git is skipped by name. A file called build or dist is ordinary
    # content — skipping it would quietly shrink the guard's reach.
    (tmp_path / "build").write_text("VT3-" + "1234\n")
    assert leak_guard.run(tmp_path) is False


def test_fail_closed_on_unexpected_error(tmp_path, monkeypatch):
    def boom(_root):
        raise RuntimeError("disk fell off")

    monkeypatch.setattr(leak_guard, "scan_tree", boom)
    assert leak_guard.run(tmp_path) is False


def test_cli_exit_codes(tmp_path):
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "ok.txt").write_text("fine\n")
    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / "bad.txt").write_text("VT3-" + "1234\n")
    assert subprocess.run([sys.executable, str(_GUARD), str(clean)]).returncode == 0
    assert subprocess.run([sys.executable, str(_GUARD), str(dirty)]).returncode == 1


class TestTheTextACommitIsPublishedWith:
    """A commit message is not in the tree, so walking the tree cannot see it.

    Two commits reached this repository's `origin` carrying an internal tracker
    key in their messages while every check passed. The pattern was present and
    correct; what was missing was any path from it to the text being published.
    A pull request mints `refs/pull/N/head` the moment it opens and GitHub never
    deletes those, so catching it after the push does not help.
    """

    def test_a_tracker_key_in_a_commit_message_is_found(self, tmp_path):
        message = tmp_path / "messages.txt"
        message.write_text(
            "fix: keep a job with the printer it was cut for\n"
            "\n"
            "The staleness check added in " + "INNOL-" + "653 refuses it.\n"
        )
        assert leak_guard.run_text([message]) is False

    def test_a_tracker_key_in_a_pull_request_body_is_found(self, tmp_path):
        # Published the same way, and the guard beside this one already treats a
        # body as in scope. Measured on the stack this was found in: one body
        # carried the key, written while reporting the leak.
        body = tmp_path / "pr_body.txt"
        body.write_text("Recorded for a decision: " + "INNOL-" + "653 is in a commit message.\n")
        assert leak_guard.run_text([body]) is False

    @pytest.mark.parametrize("sample", INTERNAL_SAMPLES.values(), ids=INTERNAL_SAMPLES.keys())
    def test_every_internal_pattern_reaches_this_path_too(self, tmp_path, sample):
        # One pattern set, both ways in. A pattern that fails the tree and passes
        # a commit message would be the same hole one door along.
        text = tmp_path / "messages.txt"
        text.write_text(f"feat: something\n\n{sample}\n")
        assert leak_guard.run_text([text]) is False

    def test_ordinary_text_passes(self, tmp_path):
        text = tmp_path / "messages.txt"
        text.write_text(
            "feat: offer to scale a model down instead of stopping\n"
            "\n"
            "Measured on the shipped dining table, 1600 x 900 x 750 mm.\n"
            "\n"
            "Signed-off-by: A Developer <dev@example.com>\n"
        )
        assert leak_guard.run_text([text]) is True

    def test_a_branch_name_is_not_what_this_reads(self, tmp_path):
        # Deliberate: a tracker key in a branch name is allowed, because a branch
        # name is not published text. Only what is handed to this is scanned.
        text = tmp_path / "messages.txt"
        text.write_text("Merge pull request from a feature branch\n")
        assert leak_guard.run_text([text]) is True

    def test_the_sign_off_a_commit_is_required_to_carry_is_not_a_finding(self, tmp_path):
        # `git commit -s` writes the trailer from the author's own address, and
        # CONTRIBUTING.md requires it on every commit. Without this exemption the
        # guard would fail every conforming commit for conforming -- measured:
        # the first run of this over the real branch reported the trailer three
        # times and the actual leak once.
        text = tmp_path / "messages.txt"
        text.write_text(
            "feat: something\n\nA change.\n\n"
            "Signed-off-by: A Developer <dev@" + "inno" + "lingua" + ".ai>\n"
        )
        assert leak_guard.run_text([text]) is True

    def test_the_exemption_covers_the_address_and_not_the_line(self, tmp_path):
        # Only what the trailer is required to carry is exempt. A key written
        # into the name is not the address, so it is still found -- otherwise the
        # exemption would be a place to hide one.
        text = tmp_path / "messages.txt"
        text.write_text("feat: something\n\nSigned-off-by: " + "INNOL-" + "1 <dev@example.com>\n")
        assert leak_guard.run_text([text]) is False

    def test_a_signed_off_commit_still_has_its_message_read(self, tmp_path):
        # Where the two commits this was added for actually put theirs: in the
        # body, above a perfectly good sign-off.
        text = tmp_path / "messages.txt"
        text.write_text(
            "fix: keep a job with the printer it was cut for\n\n"
            "The staleness check added in " + "INNOL-" + "653 refuses it.\n\n"
            "Signed-off-by: A Developer <dev@" + "inno" + "lingua" + ".ai>\n"
        )
        assert leak_guard.run_text([text]) is False

    def test_a_file_that_cannot_be_read_is_a_failure(self, tmp_path):
        # Fail-closed, as the tree scan is: text that was not scanned is not
        # text that was found clean.
        assert leak_guard.run_text([tmp_path / "absent.txt"]) is False

    def test_no_input_is_a_failure(self):
        # Being asked to check nothing is a wiring mistake, and answering "clean"
        # to it would hide the wiring mistake behind a pass.
        assert leak_guard.run_text([]) is False

    def test_the_cli_scans_text_when_asked(self, tmp_path):
        text = tmp_path / "messages.txt"
        text.write_text("chore: tidy up\n\n" + "INNOL-" + "1 mentioned here.\n")
        done = subprocess.run(
            [sys.executable, str(_GUARD), "--text", str(text)], capture_output=True, text=True
        )
        assert done.returncode == 1
        assert "tracker key" in done.stderr

        text.write_text("chore: tidy up\n")
        done = subprocess.run(
            [sys.executable, str(_GUARD), "--text", str(text)], capture_output=True, text=True
        )
        assert done.returncode == 0

    def test_the_tree_scan_is_unchanged_by_this(self, tmp_path):
        # The default path takes no flag and still means "walk this tree".
        (tmp_path / "ok.py").write_text("print('hello')\n")
        assert leak_guard.run(tmp_path) is True
        (tmp_path / "bad.py").write_text("# " + "INNOL-" + "1\n")
        assert leak_guard.run(tmp_path) is False


def test_repository_tree_is_clean():
    assert leak_guard.run(_ROOT) is True


def test_a_root_that_does_not_exist_is_a_failure_not_a_clean_tree(tmp_path):
    assert leak_guard.run(tmp_path / "nowhere") is False


def test_a_directory_the_walk_cannot_read_is_a_failure_not_skipped(tmp_path, monkeypatch):
    # A readable file first, so the tree is not failed for holding nothing.
    (tmp_path / "ok.txt").write_text("hello\n")

    def unreadable(root, onerror=None, **_):
        yield str(root), [], ["ok.txt"]
        if onerror is not None:
            onerror(PermissionError(13, "Permission denied", str(root)))

    monkeypatch.setattr(leak_guard.os, "walk", unreadable)

    assert leak_guard.run(tmp_path) is False


_A_SECRET = "AKIA" + "A" * 16


def test_a_secret_in_a_file_that_is_not_utf8_is_found(tmp_path):
    (tmp_path / "ok.txt").write_text("hello\n")  # not failed for holding nothing
    (tmp_path / "notes.txt").write_bytes(b"\xff key " + _A_SECRET.encode() + b"\n")

    assert leak_guard.run(tmp_path) is False


def test_a_file_that_cannot_be_read_fails_the_scan(tmp_path, monkeypatch):
    (tmp_path / "ok.txt").write_text("hello\n")  # not failed for holding nothing
    (tmp_path / "locked.txt").write_text("hello\n")
    real = Path.read_text

    def unreadable(self, *args, **kwargs):
        if self.name == "locked.txt":
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(leak_guard.Path, "read_text", unreadable)

    assert leak_guard.run(tmp_path) is False


def test_a_link_to_a_file_is_read_through(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "held.txt").write_text(_A_SECRET + "\n")
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "ok.txt").write_text("hello\n")
    (tree / "notes.txt").symlink_to(outside / "held.txt")

    assert leak_guard.run(tree) is False


def test_a_dangling_link_is_passed_over(tmp_path):
    (tmp_path / "ok.txt").write_text("hello\n")
    (tmp_path / "gone").symlink_to(tmp_path / "nowhere")

    assert leak_guard.run(tmp_path) is True


def test_a_tracked_file_under_a_skipped_name_deeper_in_is_scanned(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "ok.txt").write_text("hello\n")  # not failed for holding nothing
    (tmp_path / "docs" / "build").mkdir(parents=True)
    (tmp_path / "docs" / "build" / "c.txt").write_text(_A_SECRET + "\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)

    assert leak_guard.run(tmp_path) is False


def test_an_untracked_build_output_is_still_passed_over(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "ok.txt").write_text("hello\n")
    (tmp_path / "web" / "node_modules").mkdir(parents=True)
    (tmp_path / "web" / "node_modules" / "x.js").write_text(_A_SECRET + "\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "ok.txt"], check=True)

    assert leak_guard.run(tmp_path) is True


def test_a_tree_with_nothing_to_scan_is_a_failure(tmp_path):
    assert leak_guard.run(tmp_path) is False


def test_the_repositorys_animations_are_read_as_binary():
    assert ".gif" in leak_guard.BINARY_SUFFIXES
