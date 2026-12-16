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
