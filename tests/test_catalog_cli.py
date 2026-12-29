"""Catalog CLI tests (Phase 1)."""

import errno
import json
import os
from pathlib import Path

import pytest

from cadless.catalog import cli
from cadless.catalog.cli import main
from cadless.catalog.ledger import Ledger
from cadless.store import Store


def _store(tmp_path: Path) -> Store:
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")


def _write_house(catalog_dir: Path, house_id: str) -> None:
    house = catalog_dir / house_id
    (house / "steps").mkdir(parents=True, exist_ok=True)
    (house / "steps" / "01.py").write_text("result = 1\n")
    (house / "manifest.json").write_text(
        json.dumps(
            {
                "id": house_id,
                "name": f"Name {house_id}",
                "steps": [{"index": 1, "instruction": "s1", "code": "steps/01.py"}],
            }
        )
    )


def test_list_then_load_then_clear(tmp_path, capsys):
    cat = tmp_path / "cat"
    _write_house(cat, "h1")
    s = _store(tmp_path)
    led = Ledger(tmp_path / "ledger.json")

    assert main(["list", "--catalog-dir", str(cat)], store=s, ledger=led) == 0
    assert "not loaded" in capsys.readouterr().out

    assert main(["load", "--all", "--catalog-dir", str(cat)], store=s, ledger=led) == 0
    assert led.get("h1") is not None

    assert main(["list", "--catalog-dir", str(cat)], store=s, ledger=led) == 0
    assert "loaded pid=" in capsys.readouterr().out

    assert main(["clear", "--all"], store=s, ledger=led) == 0
    assert led.get("h1") is None


def test_load_requires_target(tmp_path, capsys):
    cat = tmp_path / "cat"
    _write_house(cat, "h1")
    s = _store(tmp_path)
    led = Ledger(tmp_path / "ledger.json")
    rc = main(["load", "--catalog-dir", str(cat)], store=s, ledger=led)
    assert rc == 2
    assert "specify --all or --house" in capsys.readouterr().out


def _write_refused_house(catalog_dir: Path, house_id: str) -> None:
    _write_house(catalog_dir, house_id)
    manifest = catalog_dir / house_id / "manifest.json"
    data = json.loads(manifest.read_text())
    data["steps"][0]["code"] = "steps/missing.py"
    manifest.write_text(json.dumps(data))


@pytest.mark.parametrize("verb", ["load", "reload"])
def test_a_refused_item_costs_only_itself(tmp_path, capsys, verb):
    """'a-bad' sorts first, so a load that stopped at it would load nothing."""
    cat = tmp_path / "cat"
    _write_refused_house(cat, "a-bad")
    _write_house(cat, "b-good")
    s = _store(tmp_path)
    led = Ledger(tmp_path / "ledger.json")

    rc = main([verb, "--all", "--catalog-dir", str(cat)], store=s, ledger=led)

    out = capsys.readouterr().out
    assert rc == 1
    assert led.get("b-good") is not None
    assert "a-bad: refused: step 1 code file missing" in out
    assert "total: 1/2 item(s) loaded" in out
    assert "1 refused" in out


def test_a_named_item_that_is_refused_says_so_and_fails(tmp_path, capsys):
    cat = tmp_path / "cat"
    _write_refused_house(cat, "h1")
    s = _store(tmp_path)
    led = Ledger(tmp_path / "ledger.json")

    rc = main(["load", "--house", "h1", "--catalog-dir", str(cat)], store=s, ledger=led)

    assert rc == 1
    assert "h1: refused: step 1 code file missing" in capsys.readouterr().out


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_a_manifest_that_cannot_be_read_is_refused_too(tmp_path, capsys):
    cat = tmp_path / "cat"
    _write_house(cat, "a-locked")
    _write_house(cat, "b-good")
    (cat / "a-locked" / "manifest.json").chmod(0)
    s = _store(tmp_path)
    led = Ledger(tmp_path / "ledger.json")

    rc = main(["load", "--all", "--catalog-dir", str(cat)], store=s, ledger=led)

    assert rc == 1
    assert led.get("b-good") is not None
    assert "a-locked: refused:" in capsys.readouterr().out


def test_a_manifest_nested_too_deep_to_parse_is_refused_too(tmp_path, capsys):
    cat = tmp_path / "cat"
    _write_house(cat, "a-deep")
    _write_house(cat, "b-good")
    (cat / "a-deep" / "manifest.json").write_text("[" * 200_000 + "]" * 200_000)
    s = _store(tmp_path)
    led = Ledger(tmp_path / "ledger.json")

    rc = main(["load", "--all", "--catalog-dir", str(cat)], store=s, ledger=led)

    assert rc == 1
    assert led.get("b-good") is not None
    assert "a-deep: refused:" in capsys.readouterr().out


def test_a_failure_past_the_manifest_stops_the_run(tmp_path, monkeypatch):
    """Under reload an item is cleared before it fails, so going on past a failure
    every item meets would clear the whole catalog."""
    cat = tmp_path / "cat"
    _write_house(cat, "a")
    _write_house(cat, "b")
    s = _store(tmp_path)
    led = Ledger(tmp_path / "ledger.json")
    tried = []

    async def fails(store, ledger, house_dir, *, reload=False):
        tried.append(Path(house_dir).name)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cli, "load_house", fails)

    with pytest.raises(OSError, match="No space left"):
        main(["reload", "--all", "--catalog-dir", str(cat)], store=s, ledger=led)
    assert tried == ["a"]


def test_a_schema_2_item_in_the_catalog_is_refused_and_the_rest_still_loads(tmp_path, capsys):
    from tests.item_fixtures import leaf

    cat = tmp_path / "cat"
    (cat / "a-tree").mkdir(parents=True)
    (cat / "a-tree" / "manifest.json").write_text(json.dumps(leaf("a-tree")))
    _write_house(cat, "b-good")
    s = _store(tmp_path)
    led = Ledger(tmp_path / "ledger.json")

    rc = main(["load", "--all", "--catalog-dir", str(cat)], store=s, ledger=led)

    assert rc == 1
    assert led.get("b-good") is not None
    assert "a-tree: refused: 'a-tree': a schema-2 item cannot be opened" in capsys.readouterr().out


# --- toolchain: what this installation keys a leaf by ------------------------------------


def _toolchain(capsys, *args: str) -> tuple[int, dict, str]:
    code = main(["toolchain", *args])
    said = capsys.readouterr()
    return code, json.loads(said.out), said.err


def test_toolchain_prints_the_version_the_three_digests_and_the_text_a_key_covers(capsys):
    from cadless import __version__, item_key

    code, printed, _err = _toolchain(capsys)

    assert code == 0
    assert sorted(printed) == ["digests", "engine", "run_and_bake_files", "toolchain"]
    assert printed["engine"] == __version__
    assert printed["toolchain"] == item_key.toolchain_identity()
    assert printed["digests"]["requirements"] == item_key.requirements_digest()
    assert printed["digests"]["fonts"] == item_key.fonts_digest()
    assert sorted(printed["run_and_bake_files"]) == sorted(item_key.RUN_AND_BAKE_FILES)
    # The files' digest and the requirements' are the two the key's runtime part holds.
    runtime = item_key.runtime_digest(
        {
            **printed["run_and_bake_files"],
            item_key.REQUIREMENTS_ENTRY: printed["digests"]["requirements"],
        }
    )
    assert f";runtime={runtime};" in printed["toolchain"]
    assert printed["digests"]["files"] == item_key.runtime_digest(printed["run_and_bake_files"])


def test_toolchain_makes_no_store_and_no_ledger(tmp_path, monkeypatch, capsys):
    """It is run on a host to see why its keys differ, and must leave it as it was."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "default_ledger", lambda: pytest.fail("made a ledger"))
    monkeypatch.setattr(cli, "Store", lambda *a, **k: pytest.fail("made a store"))

    assert _toolchain(capsys)[0] == 0
    assert list(tmp_path.iterdir()) == []


def test_toolchain_agrees_with_the_release_s_own_report(tmp_path, capsys):
    _code, printed, _err = _toolchain(capsys)
    release = tmp_path / "cadless-toolchain.json"
    release.write_text(json.dumps(printed))

    code, _printed, err = _toolchain(capsys, "--expect", str(release))

    assert code == 0
    assert "the toolchain is the release's" in err and "differs" not in err


@pytest.mark.parametrize(
    ("digest", "cause"),
    [
        ("requirements", "an install without the release's constraints file"),
        ("files", "the engine's own run-and-bake files are not the release's"),
        ("fonts", "the fonts shipped with the engine are not the release's"),
    ],
)
def test_toolchain_names_the_digest_that_differs_and_its_usual_cause(
    tmp_path, capsys, digest, cause
):
    _code, printed, _err = _toolchain(capsys)
    printed["digests"][digest] = "0" * 64
    release = tmp_path / "cadless-toolchain.json"
    release.write_text(json.dumps(printed))

    code, here, err = _toolchain(capsys, "--expect", str(release))

    assert code == 1
    differing = [line for line in err.splitlines() if line.startswith("differs: ")]
    assert len(differing) == 1 and differing[0].startswith(f"differs: {digest}: ")
    assert here["digests"][digest] in differing[0] and "0" * 64 in differing[0]
    assert cause in differing[0]
    assert "keys leaves apart from the release" in err


def test_toolchain_names_the_files_that_differ_and_another_engine_version(tmp_path, capsys):
    _code, printed, _err = _toolchain(capsys)
    printed["engine"] = "0.0.1"
    printed["digests"]["files"] = "0" * 64
    printed["run_and_bake_files"]["params.py"] = "0" * 64
    release = tmp_path / "cadless-toolchain.json"
    release.write_text(json.dumps(printed))

    code, _here, err = _toolchain(capsys, "--expect", str(release))

    assert code == 1
    assert "differs: engine: " in err and "the release's is 0.0.1" in err
    assert "(the files that differ: params.py)" in err


def test_toolchain_names_a_kernel_or_platform_the_release_was_not_built_on(tmp_path, capsys):
    _code, printed, _err = _toolchain(capsys)
    printed["toolchain"] = printed["toolchain"].replace("platform=", "platform=other-")
    release = tmp_path / "cadless-toolchain.json"
    release.write_text(json.dumps(printed))

    code, _here, err = _toolchain(capsys, "--expect", str(release))

    assert code == 1
    assert "differs: platform: " in err and "by design" in err


@pytest.mark.parametrize(
    ("written", "said"),
    [
        ("not json", "it is not JSON"),
        ('{"engine": "1.0.0"}', "it is not a toolchain report of a release"),
        ("x" * (64 * 1024 + 1), "it is past 65536 bytes"),
        (None, "it could not be read"),
    ],
    ids=["not JSON", "not a report", "too large", "no such file"],
)
def test_toolchain_says_so_where_the_release_s_report_cannot_be_read(
    tmp_path, capsys, written, said
):
    """Apart from a difference: an exit of 1 says the keys differ, which this does not know."""
    release = tmp_path / "cadless-toolchain.json"
    if written is not None:
        release.write_text(written)

    code, _here, err = _toolchain(capsys, "--expect", str(release))

    assert code == 2
    assert said in err and "differs" not in err


def test_toolchain_reads_a_release_s_report_from_https_and_no_other_address(monkeypatch, capsys):
    from cadless import toolchain_report

    _code, printed, _err = _toolchain(capsys)
    asked = []

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, most):
            return json.dumps(printed).encode()

    def fetched(address, timeout):
        asked.append(address)
        return Answer()

    monkeypatch.setattr(toolchain_report.urllib.request, "urlopen", fetched)

    assert _toolchain(capsys, "--expect", "https://example.com/t.json")[0] == 0
    for other in ("http://example.com/t.json", "file:///etc/hostname", "ftp://example.com/t"):
        code, _here, err = _toolchain(capsys, "--expect", other)
        assert code == 2 and "only a file or an https address is read" in err
    assert asked == ["https://example.com/t.json"]
