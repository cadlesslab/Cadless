"""A package signed by a signer the deployment trusts is kept as signed, not rebuilt.

ADR-0011 rule 2, its "later" clause: the signature covers the package's digest
and each part file's digest, key and toolchain, the signers come from the
deployment's configuration only, and a signature from any other signer counts
for nothing. Anything else about a signature from a trusted signer refuses the
import.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
import zipfile

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.catalog import signing
from cadless.catalog.holders import SHARED
from cadless.catalog.importer import (
    CatalogImportError,
    import_package,
    imported_catalog_root,
    preview_items,
)
from cadless.catalog.manifest import load_manifest
from cadless.catalog.origins import origin_of
from cadless.catalog.pack import canonical_digest, read_cls
from cadless.config import settings
from cadless.store import Store
from tests.cls_fixtures import FakeRebuild
from tests.import_jobs import settled

KEYED = 'from build123d import Box\n\nparams = {"w": 10.0}\nresult = Box(params["w"], 1, 1)\n'
UNKEYED = "from build123d import Box\n\nresult = Box(10, 10, 10)\n"
STL_PATH = "artifacts/01/model.stl"
# A real binary STL, one triangle, so the import can draw a picture of it; its
# header tells it from what FakeRebuild writes.
SIGNED_STL = (
    b"the signed package's own stl".ljust(80, b" ")
    + struct.pack("<I", 1)
    + struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0)
)
SIGNER = "publisher"


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "bundled")
    (tmp_path / "data").mkdir()


@pytest.fixture
def private_key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.generate()


def trusting(private_key: Ed25519PrivateKey, name: str = SIGNER):
    raw = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return settings.model_copy(update={"trusted_signers": {name: base64.b64encode(raw).decode()}})


def entries(code: str = KEYED) -> dict[str, bytes]:
    """A one-step package's entries, its part file being ``SIGNED_STL``."""
    return {
        "steps/01.py": code.encode(),
        STL_PATH: SIGNED_STL,
        "cls.json": json.dumps(
            {
                "format_version": 1,
                "content_version": "1.0.0",
                "license": "MIT",
                "title": "Bar",
                "included_fields": ["artifacts", "steps"],
                "cadless_manifest": {
                    "id": "bar",
                    "name": "Bar",
                    "domain": "mechanical",
                    "steps": [
                        {
                            "index": 1,
                            "instruction": "A bar.",
                            "code": "steps/01.py",
                            "artifacts": {"stl": STL_PATH},
                            "geometry": {"volume": 10.0, "bbox": [10.0, 1.0, 1.0]},
                        }
                    ],
                },
            }
        ).encode(),
    }


def zipped(contents: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, blob in contents.items():
            out.writestr(name, blob)
    return buffer.getvalue()


def signed(contents: dict[str, bytes], private_key, *, signer: str = SIGNER, edit=None) -> bytes:
    """``contents`` packed with a signature by ``private_key``; ``edit`` may change
    what is signed before it is signed."""
    content = signing.signed_content(contents, signer=signer)
    if edit is not None:
        edit(content)
    entry = signing.signature_entry(content, private_key=private_key)
    return signing.with_signature(zipped(contents), entry)


def nothing_imported() -> bool:
    root = imported_catalog_root()
    return not root.exists() or not list(root.glob("*/*/manifest.json"))


def test_a_package_signed_by_a_trusted_signer_is_kept_as_signed_without_a_rebuild(
    private_key, monkeypatch
):
    rebuild = FakeRebuild()
    config = trusting(private_key)
    monkeypatch.setattr(settings, "trusted_signers", config.trusted_signers)

    result = import_package(
        read_cls(signed(entries(), private_key)),
        origin="a file",
        rebuild=rebuild,
        config=config,
    )

    assert rebuild.codes == []
    manifest = load_manifest(result.item_dir)
    assert (result.item_dir / manifest.steps[0].artifacts["stl"]).read_bytes() == SIGNED_STL
    source = json.loads((result.item_dir / "source.json").read_text())
    key = signing.signed_content(entries(), signer=SIGNER)["files"][STL_PATH]["key"]
    raw = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    assert source["signed"] == {
        "signer": SIGNER,
        "key_sha256": hashlib.sha256(raw).hexdigest(),
        "steps": [{"index": 1, "key": key}],
    }
    assert "rebuilt" not in source
    # `signed` is one of the engine's own keys, so the record still reads as a
    # file imported here rather than one some other arrival wrote.
    assert origin_of(source).kind == "file"
    # Accepted on the signature, the item is no preview.
    assert preview_items(["bar"], holder=SHARED) == frozenset()


def test_an_unsigned_package_is_rebuilt(private_key):
    rebuild = FakeRebuild()

    import_package(
        read_cls(zipped(entries())), origin="a file", rebuild=rebuild, config=trusting(private_key)
    )

    assert rebuild.codes == [KEYED]


def test_a_signature_from_a_signer_not_configured_counts_for_nothing(private_key):
    rebuild = FakeRebuild()
    stranger = Ed25519PrivateKey.generate()

    result = import_package(
        read_cls(signed(entries(), stranger, signer="stranger")),
        origin="a file",
        rebuild=rebuild,
        config=trusting(private_key),
    )

    assert rebuild.codes == [KEYED]
    assert "signed" not in json.loads((result.item_dir / "source.json").read_text())


def test_a_signature_under_a_trusted_name_but_another_key_is_refused(private_key):
    rebuild = FakeRebuild()
    impostor = Ed25519PrivateKey.generate()

    with pytest.raises(CatalogImportError, match="signature does not verify"):
        import_package(
            read_cls(signed(entries(), impostor)),
            origin="a file",
            rebuild=rebuild,
            config=trusting(private_key),
        )

    assert rebuild.codes == []
    assert nothing_imported()


def test_a_signature_value_that_is_not_a_signature_is_refused(private_key):
    package = signed(entries(), private_key)
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        document = json.loads(archive.read("signature"))
    document["value"] = base64.b64encode(b"\x00" * 64).decode()
    tampered = zipped({**entries(), "signature": json.dumps(document).encode()})

    with pytest.raises(CatalogImportError, match="signature does not verify"):
        import_package(
            read_cls(tampered),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_with_no_trusted_signers_a_signature_is_not_read(private_key):
    rebuild = FakeRebuild()
    package = zipped({**entries(), "signature": b"not json"})

    import_package(
        read_cls(package),
        origin="a file",
        rebuild=rebuild,
        config=settings.model_copy(update={"trusted_signers": {}}),
    )

    assert rebuild.codes == [KEYED]


def test_a_signature_over_another_package_s_digest_is_refused(private_key):
    def other_digest(content):
        content["digest"] = canonical_digest({"cls.json": b"another package"})

    with pytest.raises(CatalogImportError, match="another package"):
        import_package(
            read_cls(signed(entries(), private_key, edit=other_digest)),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_a_file_changed_after_signing_is_refused(private_key):
    package = signed(entries(), private_key)
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        contents = {info.filename: archive.read(info) for info in archive.infolist()}
    contents[STL_PATH] = SIGNED_STL.replace(b"signed", b"edited")

    with pytest.raises(CatalogImportError, match="another package"):
        import_package(
            read_cls(zipped(contents)),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_a_file_whose_bytes_differ_from_its_signed_digest_is_refused(private_key):
    def wrong_sha(content):
        content["files"][STL_PATH]["sha256"] = "0" * 64

    with pytest.raises(CatalogImportError, match="model.stl"):
        import_package(
            read_cls(signed(entries(), private_key, edit=wrong_sha)),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_a_signature_that_leaves_a_part_file_out_is_refused(private_key):
    def left_out(content):
        content["files"].clear()

    with pytest.raises(CatalogImportError, match="model.stl"):
        import_package(
            read_cls(signed(entries(), private_key, edit=left_out)),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_a_signed_key_other_than_the_one_this_engine_computes_is_refused(private_key):
    def other_key(content):
        content["files"][STL_PATH]["key"] = "0" * 64

    with pytest.raises(CatalogImportError, match="key"):
        import_package(
            read_cls(signed(entries(), private_key, edit=other_key)),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_a_package_signed_on_another_toolchain_is_rebuilt(private_key):
    rebuild = FakeRebuild()

    def other_toolchain(content):
        content["files"][STL_PATH]["toolchain"] = "build123d=another"

    result = import_package(
        read_cls(signed(entries(), private_key, edit=other_toolchain)),
        origin="a file",
        rebuild=rebuild,
        config=trusting(private_key),
    )

    assert rebuild.codes == [KEYED]
    assert "signed" not in json.loads((result.item_dir / "source.json").read_text())


def test_a_step_with_no_leaf_key_cannot_be_signed(private_key):
    with pytest.raises(ValueError, match="leaf key"):
        signing.signed_content(entries(UNKEYED), signer=SIGNER)


def test_a_signed_package_whose_step_has_no_leaf_key_is_rebuilt(private_key):
    keyed = signing.signed_content(entries(), signer=SIGNER)
    content = {**keyed, "digest": canonical_digest(entries(UNKEYED))}
    entry = signing.signature_entry(content, private_key=private_key)
    rebuild = FakeRebuild()

    import_package(
        read_cls(zipped({**entries(UNKEYED), "signature": entry})),
        origin="a file",
        rebuild=rebuild,
        config=trusting(private_key),
    )

    assert rebuild.codes == [UNKEYED]


def relabelled(package: bytes, **outer) -> bytes:
    """``package`` with its signature entry's outer fields changed, the signed part
    and its value left as they were."""
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        document = json.loads(archive.read("signature"))
    document.update(outer)
    return signing.with_signature(package, json.dumps(document).encode())


def test_what_is_signed_names_its_purpose_signer_and_algorithm(private_key):
    content = signing.signed_content(entries(), signer=SIGNER)

    assert (content["purpose"], content["signer"], content["algorithm"]) == (
        "cadless.package/1",
        SIGNER,
        "ed25519",
    )


def test_a_signature_relabelled_to_another_signer_with_the_same_key_is_refused(private_key):
    """Without the signer inside what is signed, a signature by ``a`` would pass
    as ``b``'s wherever one key is configured under both names."""
    config = trusting(private_key, "a")
    config.trusted_signers["b"] = config.trusted_signers["a"]
    package = relabelled(signed(entries(), private_key, signer="a"), signer="b")
    rebuild = FakeRebuild()

    with pytest.raises(CatalogImportError, match="signer"):
        import_package(read_cls(package), origin="a file", rebuild=rebuild, config=config)

    assert rebuild.codes == []
    assert nothing_imported()


def test_a_signature_made_for_another_purpose_is_refused(private_key):
    def other_purpose(content):
        content["purpose"] = "something else/1"

    with pytest.raises(CatalogImportError, match="purpose"):
        import_package(
            read_cls(signed(entries(), private_key, edit=other_purpose)),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_a_signature_whose_signed_algorithm_differs_from_its_label_is_refused(private_key):
    def other_algorithm(content):
        content["algorithm"] = "rsa"

    package = relabelled(signed(entries(), private_key, edit=other_algorithm), algorithm="ed25519")

    with pytest.raises(CatalogImportError, match="another algorithm"):
        import_package(
            read_cls(package),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_a_signed_part_too_deep_to_canonicalise_is_refused(private_key, monkeypatch):
    """No document ``json`` reads is too deep for it to write again today, so
    the depth is stood in for: the refusal must not rest on that staying so."""

    def too_deep(signed):
        raise RecursionError("maximum recursion depth exceeded")

    package = read_cls(signed(entries(), private_key))
    monkeypatch.setattr(signing, "canonical", too_deep)

    with pytest.raises(CatalogImportError, match="signature"):
        import_package(
            package, origin="a file", rebuild=FakeRebuild(), config=trusting(private_key)
        )

    assert nothing_imported()


def test_a_signer_withdrawn_from_the_configuration_leaves_its_items_previews(
    private_key, monkeypatch
):
    config = trusting(private_key)
    monkeypatch.setattr(settings, "trusted_signers", config.trusted_signers)
    import_package(
        read_cls(signed(entries(), private_key)),
        origin="a file",
        rebuild=FakeRebuild(),
        config=config,
    )
    assert preview_items(["bar"], holder=SHARED) == frozenset()

    monkeypatch.setattr(settings, "trusted_signers", {})

    assert preview_items(["bar"], holder=SHARED) == frozenset({"bar"})


def test_an_arrival_cannot_record_a_signature_it_did_not_witness(private_key):
    with pytest.raises(CatalogImportError):
        import_package(
            read_cls(zipped(entries())),
            origin="a file",
            recorded={"signed": {}},
            rebuild=FakeRebuild(),
        )

    assert nothing_imported()


def test_a_signature_of_another_format_from_a_signer_not_configured_counts_for_nothing(
    private_key,
):
    rebuild = FakeRebuild()
    document = {"format": 2, "signer": "stranger", "anything": ["else"]}
    package = zipped({**entries(), "signature": json.dumps(document).encode()})

    import_package(
        read_cls(package), origin="a file", rebuild=rebuild, config=trusting(private_key)
    )

    assert rebuild.codes == [KEYED]


def test_a_trusted_signer_s_signature_of_another_format_is_refused(private_key):
    package = relabelled(signed(entries(), private_key), format=2)

    with pytest.raises(CatalogImportError, match="not one this engine can read"):
        import_package(
            read_cls(package), origin="a file", rebuild=FakeRebuild(), config=trusting(private_key)
        )

    assert nothing_imported()


def test_a_trusted_signer_s_signature_of_another_algorithm_is_refused(private_key):
    def rsa(content):
        content["algorithm"] = "rsa"

    with pytest.raises(CatalogImportError, match="is not made as ed25519") as refused:
        import_package(
            read_cls(signed(entries(), private_key, edit=rsa)),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    # The label is the package's own text: a refusal does not repeat it back.
    assert "rsa" not in str(refused.value)
    assert nothing_imported()


@pytest.mark.parametrize("toolchain", [None, 7], ids=["missing", "not text"])
def test_a_signed_file_with_no_toolchain_it_can_read_is_refused(private_key, toolchain):
    def bad_toolchain(content):
        if toolchain is None:
            del content["files"][STL_PATH]["toolchain"]
        else:
            content["files"][STL_PATH]["toolchain"] = toolchain

    with pytest.raises(CatalogImportError, match="toolchain"):
        import_package(
            read_cls(signed(entries(), private_key, edit=bad_toolchain)),
            origin="a file",
            rebuild=FakeRebuild(),
            config=trusting(private_key),
        )

    assert nothing_imported()


def test_a_signed_package_with_a_step_naming_no_part_file_is_rebuilt(private_key):
    """The signature says nothing of such a step, so it cannot vouch for it."""
    contents = entries()
    meta = json.loads(contents["cls.json"])
    meta["cadless_manifest"]["steps"][0]["artifacts"] = {}
    contents = {"steps/01.py": contents["steps/01.py"], "cls.json": json.dumps(meta).encode()}
    rebuild = FakeRebuild()

    result = import_package(
        read_cls(signed(contents, private_key)),
        origin="a file",
        rebuild=rebuild,
        config=trusting(private_key),
    )

    assert rebuild.codes == [KEYED]
    assert "signed" not in json.loads((result.item_dir / "source.json").read_text())


def test_a_step_s_signed_key_is_the_key_its_rebuild_records(private_key):
    result = import_package(
        read_cls(zipped(entries())),
        origin="a file",
        rebuild=FakeRebuild(),
        config=trusting(private_key),
    )

    rebuilt = json.loads((result.item_dir / "source.json").read_text())["rebuilt"]
    signed_key = signing.signed_content(entries(), signer=SIGNER)["files"][STL_PATH]["key"]
    assert rebuilt["steps"] == [{"index": 1, "key": signed_key}]


def test_a_signer_s_key_rotated_under_the_same_name_leaves_the_old_key_s_items_previews(
    private_key, monkeypatch
):
    config = trusting(private_key)
    monkeypatch.setattr(settings, "trusted_signers", config.trusted_signers)
    import_package(
        read_cls(signed(entries(), private_key)),
        origin="a file",
        rebuild=FakeRebuild(),
        config=config,
    )
    assert preview_items(["bar"], holder=SHARED) == frozenset()

    rotated = trusting(Ed25519PrivateKey.generate())
    monkeypatch.setattr(settings, "trusted_signers", rotated.trusted_signers)

    assert preview_items(["bar"], holder=SHARED) == frozenset({"bar"})


@pytest.mark.parametrize(
    "entry",
    [
        b"not json",
        b"[]",
        b"[" * 100_000,  # nested past what json reads
        json.dumps({"format": 1}).encode(),
        json.dumps({"format": 1, "signer": ["publisher"]}).encode(),
    ],
    ids=["not json", "a list", "too deep", "no signer", "a signer that is not text"],
)
def test_a_signature_naming_no_signer_it_can_read_counts_for_nothing(private_key, entry):
    """Nothing in it names a signer this engine trusts, so the package is
    rebuilt, as one with no signature is."""
    rebuild = FakeRebuild()
    package = zipped({**entries(), "signature": entry})

    import_package(
        read_cls(package), origin="a file", rebuild=rebuild, config=trusting(private_key)
    )

    assert rebuild.codes == [KEYED]


def test_a_signed_record_whose_signer_is_not_text_vouches_for_nothing(private_key, monkeypatch):
    config = trusting(private_key)
    monkeypatch.setattr(settings, "trusted_signers", config.trusted_signers)
    result = import_package(
        read_cls(signed(entries(), private_key)),
        origin="a file",
        rebuild=FakeRebuild(),
        config=config,
    )
    source_path = result.item_dir / "source.json"
    source = json.loads(source_path.read_text())
    source["signed"]["signer"] = [SIGNER]
    source_path.write_text(json.dumps(source))

    assert preview_items(["bar"], holder=SHARED) == frozenset({"bar"})


def test_a_signed_package_is_imported_through_the_route_with_no_build_worker(
    private_key, monkeypatch, tmp_path
):
    # The route refuses an engine with no build worker before it starts a job,
    # and a package kept as signed needs none: that refusal must not reach it.
    monkeypatch.setattr(settings, "trusted_signers", trusting(private_key).trusted_signers)
    monkeypatch.setattr(settings, "worker_url", "")
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    with TestClient(create_app(store=store)) as client:
        started = client.post(
            "/packages/import",
            content=signed(entries(), private_key),
            headers={"Content-Type": "application/octet-stream"},
        )
        done = settled(client, started)

    assert started.status_code == 202, started.text
    assert done.status_code == 200, done.text
    assert done.json()["id"] == "bar"
