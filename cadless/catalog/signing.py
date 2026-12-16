"""A package's signature: what one says, how it is made, and when one is taken.

A signature stands in for an import's rebuild (ADR-0011 rule 2). It is the
package's top-level ``signature`` entry, which the package digest leaves out so
it can be added after the digest is taken::

    {"format": 1, "signer": "<name>", "algorithm": "ed25519",
     "signed": {"purpose": "cadless.package/1", "signer": "<name>",
                "algorithm": "ed25519", "digest": "<package digest>",
                "files": {"<path>": {"sha256": ..., "key": ..., "toolchain": ...}}},
     "value": "<base64 Ed25519 signature over canonical(signed)>"}

``files`` lists every part file a step of the manifest names, with the leaf key
and toolchain of the step that builds it. The purpose, the signer and the
algorithm are signed as well as labelled: the purpose so a signature made with
the same key for anything else is never one over a package, and the signer and
algorithm so a signature cannot be relabelled to another name the same key is
configured under. Which signers are trusted comes from
the deployment's configuration only, never from a package: a name from anywhere
else would let a package vouch for itself.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from cadless.catalog.manifest import CatalogStep
from cadless.catalog.pack import MANIFEST_KEY, META_NAME, ClsPackage, canonical_digest
from cadless.catalog.rebuild import step_key
from cadless.item_key import ItemKeyError, helpers_called, toolchain_identity
from cadless.signer_keys import fingerprint, public_key_bytes

SIGNATURE_NAME = "signature"
SIGNATURE_FORMAT = 1
ALGORITHM = "ed25519"
PURPOSE = "cadless.package/1"


class SignatureRefused(Exception):
    """A trusted signer's signature that does not hold: the package is not imported.

    Refused rather than rebuilt, because a signature that names a trusted signer
    and fails is either tampering or a signer's mistake, and rebuilding would
    hide both. The message names no server path.
    """


@dataclass(frozen=True)
class Accepted:
    """A signature that holds: who signed, the sha256 of the key it verified
    against, and each step's key, by step index."""

    signer: str
    key_sha256: str
    keys: dict[int, str]


def canonical(signed: Mapping[str, Any]) -> bytes:
    """The bytes a signature is made over: ``signed`` as sorted, compact UTF-8 JSON."""
    return json.dumps(signed, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def leaf_of(code: str) -> tuple[str, str] | None:
    """``code``'s leaf key and toolchain on this process's own toolchain for the
    helpers it calls, or ``None`` where it has none.

    Keyed by :func:`step_key`, the one function an import's rebuild keys a step
    with, so a signed key and a rebuilt one cannot come to differ.
    """
    try:
        toolchain = toolchain_identity(helpers_called(code))
    except ItemKeyError:
        return None
    key, _ = step_key(code, toolchain)
    return None if key is None else (key, toolchain)


def signed_content(entries: Mapping[str, bytes], *, signer: str) -> dict[str, Any]:
    """What ``signer``'s signature over a package of ``entries`` signs: the
    purpose, the signer and the algorithm, the package's digest, and each part
    file's sha256 with its step's key and toolchain.

    Raises ``ValueError`` for a step whose code has no leaf key: nothing could
    check the key a signature gave it.
    """
    meta = json.loads(entries[META_NAME])
    files: dict[str, dict[str, str]] = {}
    for step in meta[MANIFEST_KEY]["steps"]:
        leaf = leaf_of(entries[step["code"]].decode("utf-8"))
        if leaf is None:
            raise ValueError(f"step {step['index']} has no leaf key, so it cannot be signed")
        key, toolchain = leaf
        for path in step["artifacts"].values():
            sha256 = hashlib.sha256(entries[path]).hexdigest()
            files[path] = {"sha256": sha256, "key": key, "toolchain": toolchain}
    return {
        "purpose": PURPOSE,
        "signer": signer,
        "algorithm": ALGORITHM,
        "digest": canonical_digest(entries),
        "files": files,
    }


def signature_entry(signed: Mapping[str, Any], *, private_key: Ed25519PrivateKey) -> bytes:
    """The ``signature`` entry for ``signed``, signed by ``private_key`` and
    labelled with the signer and algorithm ``signed`` names."""
    value = private_key.sign(canonical(signed))
    document = {
        "format": SIGNATURE_FORMAT,
        "signer": signed["signer"],
        "algorithm": signed["algorithm"],
        "signed": signed,
        "value": base64.b64encode(value).decode(),
    }
    return json.dumps(document, ensure_ascii=False).encode()


def with_signature(payload: bytes, entry: bytes) -> bytes:
    """The packed `.cls` ``payload`` with ``entry`` as its signature, in place of any.

    The digest leaves the signature out, so the package's digest is unchanged.
    """
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(payload)) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for info in source.infolist():
            if info.filename != SIGNATURE_NAME:
                target.writestr(info, source.read(info))
        target.writestr(SIGNATURE_NAME, entry)
    return out.getvalue()


def accepted(
    package: ClsPackage, steps: Sequence[CatalogStep], trusted: Mapping[str, str]
) -> Accepted | None:
    """The package's signature where it stands in for a rebuild of ``steps``,
    ``None`` where the package is to be rebuilt.

    ``None`` with no ``trusted`` signers (the signature is not read), with no
    signature, for one naming no signer that can be read or a signer not in
    ``trusted``, whatever else it says,
    for a step whose code has no leaf key or that names no part file, and for
    files signed on another toolchain than this engine's: a signature from
    elsewhere counts for nothing, a step it says nothing of is not vouched for,
    and one made on another toolchain is no forgery, only a key this engine
    does not build to.

    Raises :class:`SignatureRefused` for a trusted signer's signature that is
    of another format or algorithm, does not verify against the trusted key, was signed for another
    purpose or under another signer or algorithm than it is labelled with, was
    made over another package's digest, or leaves out a part file, gives it
    other bytes, another key than this engine computes for the step's code, or
    a toolchain that is not text.
    """
    raw = package.entries.get(SIGNATURE_NAME)
    if not trusted or raw is None:
        return None
    signer = _signer(raw)
    if signer not in trusted:
        return None
    document = _read(raw)
    if document["algorithm"] != ALGORITHM:
        raise SignatureRefused(
            f"this package's signature is made with {document['algorithm']!r}, "
            f"and a signature is taken only as {ALGORITHM}"
        )
    signed = document["signed"]
    try:
        value = base64.b64decode(document["value"], validate=True)
        public_key = Ed25519PublicKey.from_public_bytes(public_key_bytes(trusted[signer]))
        public_key.verify(value, canonical(signed))
    except (ValueError, InvalidSignature) as exc:
        raise SignatureRefused(
            f"this package's signature does not verify against the key of {signer!r}"
        ) from exc
    except RecursionError as exc:
        # Too deep to write again is too deep to read, as `_read` refuses it.
        raise SignatureRefused(_UNREADABLE) from exc
    if signed.get("purpose") != PURPOSE:
        raise SignatureRefused(
            f"this package's signature was made for another purpose than {PURPOSE!r}"
        )
    for field in ("signer", "algorithm"):
        if signed.get(field) != document[field]:
            raise SignatureRefused(
                f"this package's signature is labelled with another {field} than it signed"
            )
    if signed.get("digest") != package.canonical_digest:
        raise SignatureRefused(
            f"this package's signature by {signer!r} was made over another package: "
            "its contents have changed since it was signed"
        )
    files = signed.get("files")
    if not isinstance(files, Mapping):
        raise SignatureRefused("this package's signature lists no files")
    keys: dict[int, str] = {}
    rebuild = False
    for step in steps:
        leaf = leaf_of(package.entries[step.code].decode("utf-8"))
        if leaf is None or not step.artifacts:
            rebuild = True
            continue
        key, toolchain = leaf
        for path in step.artifacts.values():
            listed = files.get(path)
            if not isinstance(listed, Mapping):
                raise SignatureRefused(f"this package's signature leaves out {path!r}")
            if listed.get("sha256") != hashlib.sha256(package.entries[path]).hexdigest():
                raise SignatureRefused(f"{path!r} is not the file this package's signature signed")
            if not isinstance(listed.get("toolchain"), str):
                raise SignatureRefused(f"this package's signature names no toolchain for {path!r}")
            if listed["toolchain"] != toolchain:
                rebuild = True
            elif listed.get("key") != key:
                raise SignatureRefused(
                    f"this package's signature gives {path!r} another key than this engine "
                    f"computes for step {step.index}'s code"
                )
        keys[step.index] = key
    # Only after every step is checked, so what is refused does not depend on
    # which step happened to come first.
    if rebuild:
        return None
    return Accepted(signer=signer, key_sha256=fingerprint(trusted[signer]), keys=keys)


_UNREADABLE = "this package's signature is not one this engine can read"


def _signer(raw: bytes) -> str | None:
    """The signer a signature entry names, read before anything else of it, or
    ``None`` where it names none that can be read.

    Read on its own so a signature that names no signer this engine trusts
    counts for nothing whatever else it holds: such a package is rebuilt, which
    is what every package without a trusted signature gets.
    """
    try:
        document = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        # ValueError covers malformed JSON and a decode that is not UTF-8;
        # deeply nested containers raise RecursionError instead.
        return None
    signer = document.get("signer") if isinstance(document, dict) else None
    return signer if isinstance(signer, str) else None


def _read(raw: bytes) -> dict[str, Any]:
    """The signature entry as a document of the shape this format gives it, or
    refuse. Called once :func:`_signer` has read it, so it parses."""
    document = json.loads(raw.decode("utf-8"))
    shape = {"signer": str, "algorithm": str, "signed": dict, "value": str}
    if (
        type(document.get("format")) is not int
        or document["format"] != SIGNATURE_FORMAT
        or any(not isinstance(document.get(name), kind) for name, kind in shape.items())
    ):
        raise SignatureRefused(_UNREADABLE)
    return document
