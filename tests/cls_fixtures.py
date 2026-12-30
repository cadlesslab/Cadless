"""A `.cls` assembled without a packer, for the tests that need one to read.

Reading a package and building one are separate concerns, and this build keeps
only the reader. The tests for that reader still need a package to open, and
taking one from a packer that ships elsewhere would tie this suite to a build
that is not here — which is what this file exists to avoid.

**This is not a packer.** What is here only assembles a container from an item
already on disk, so that something well-formed exists to be read. It validates
nothing, and it should not — a fixture that refused its input would be testing
the fixture. Which items may be handed on, and under what terms, is a writer's
question, and it is asked wherever that writer lives.

That split is also why the duplication is bounded. If the format changes, this
file changes with it; if a *rule* changes, this file has nothing to say about
it.

It is the honest shape for these tests besides. A package handed over on a
drive was not built by our packer either — that is the whole reason the receive
path checks it.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path

import cadless
from cadless.catalog.pack import META_NAME

# A fixture built twice should be the same bytes, so the times zip records
# cannot come from the filesystem. 1980 is the earliest one can express.
FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)

# Restated because it is the *writer's* declaration, and the writer is what this
# file stands in for. `META_NAME` is not: it is the layout both halves agree on,
# it lives in the half this fixture keeps depending on, and a second copy would
# leave the fixture quietly writing the old name if it were ever renamed.
CLS_FORMAT_VERSION = 1


def archive(members: Iterable[tuple[str, bytes]], *, compress: int = zipfile.ZIP_DEFLATED) -> bytes:
    """Pack exactly these entries, in this order — malformed cases included.

    Takes pairs rather than a mapping so a test can write one name twice, which
    is a package the reader has to refuse and a mapping cannot express.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, blob in members:
            info = zipfile.ZipInfo(name, FIXED_DATE_TIME)
            info.compress_type = compress
            out.writestr(info, blob)
    return buffer.getvalue()


def packed(
    item_dir: Path | str,
    *,
    content_version: str = "1.0.0",
    author: str | None = None,
    author_handle: str | None = None,
    extra: Mapping[str, bytes] | None = None,
) -> bytes:
    """The container an item on disk would travel in.

    ``author`` and ``author_handle`` are left out entirely when they are absent
    rather than written as null, because that is what the reader is told apart:
    absent says nobody claimed this, and a null would read as a claim that
    failed.
    """
    item_dir = Path(item_dir)
    manifest = json.loads((item_dir / "manifest.json").read_text())
    source_path = item_dir / "source.json"
    source = json.loads(source_path.read_text()) if source_path.exists() else {}

    entries: dict[str, bytes] = {}
    for step in manifest.get("steps", []):
        name = Path(step["code"]).as_posix()
        entries[name] = (item_dir / name).read_bytes()
    artifacts = item_dir / "artifacts"
    if artifacts.is_dir():
        for path in sorted(artifacts.rglob("*")):
            if path.is_file():
                entries[path.relative_to(item_dir).as_posix()] = path.read_bytes()

    # The manifest rides whole so the item can be rebuilt, with the transcript
    # dropped — it is what the author typed, and it is not shared by default.
    carried = json.loads(json.dumps(manifest))
    carried["content_version"] = content_version
    for step in carried.get("steps", []):
        step["transcript"] = None

    meta: dict[str, object] = {
        "format_version": CLS_FORMAT_VERSION,
        "content_version": content_version,
        "license": source.get("license", "MIT"),
        "title": manifest.get("name") or manifest["id"],
        "min_tool_version": cadless.__version__,
        "domain": manifest["domain"],
        "tags": list(manifest.get("tags", [])),
        "included_fields": ["artifacts", "steps"],
        "cadless_manifest": carried,
    }
    if manifest.get("category"):
        meta["category"] = manifest["category"]
    if author:
        meta["author"] = author
    if author_handle:
        meta["author_handle"] = author_handle
    if source.get("derived_from"):
        meta["derived_from"] = source["derived_from"]
    entries[META_NAME] = json.dumps(meta, sort_keys=True, ensure_ascii=False).encode("utf-8")
    entries.update(extra or {})

    return archive(sorted(entries.items(), key=lambda pair: pair[0].encode("utf-8")))


class FakeRebuild:
    """Stands in for the build worker an import rebuilds each step on.

    Writes one file of each part kind, as a one-solid build names them, holding
    a digest of the code it was handed, so a test can tell the rebuild's files
    from the package's, or, given ``files``, exactly those. ``parts`` are the
    names the build gives its parts, and ``placed``, given, where each places
    which solid, one ``{solid, location}`` a part. ``codes`` records every step
    it was asked to build.
    """

    def __init__(
        self,
        *,
        volume: float = 1000.0,
        bbox=(10.0, 10.0, 10.0),
        files: Mapping[str, bytes] | None = None,
        parts: list[str] | None = None,
        placed: list[dict] | None = None,
    ) -> None:
        self.codes: list[str] = []
        self.placed = placed
        self.volume = volume
        self.bbox = bbox
        self.files = files
        self.parts = parts

    def __call__(self, code, *, export_dir, describe, config, export_scale):
        from cadless.pipeline import Rebuild  # noqa: PLC0415 - heavy, and only some tests build
        from cadless.worker import ExecResult  # noqa: PLC0415

        self.codes.append(code)
        files = self.files or {
            f"model.{kind}": self.bytes_for(code, kind) for kind in ("step", "glb", "stl", "obj")
        }
        for name, blob in files.items():
            (Path(export_dir) / name).write_bytes(blob)
        parts = [{"index": i, "name": name} for i, name in enumerate(self.parts or ())]
        for part, placing in zip(parts, self.placed or (), strict=False):
            part.update(placing)
        res = ExecResult(
            ok=True,
            volume=self.volume,
            bbox=self.bbox,
            parts=parts or None,
            toolchain=self.toolchain_for(code),
        )
        return Rebuild(res, True, None, None, None)

    @staticmethod
    def toolchain_for(code: str) -> str | None:
        """The toolchain this stand-in names for ``code``: as the worker names it."""
        from cadless.worker import built_on  # noqa: PLC0415 - as above

        return built_on(code)

    @staticmethod
    def bytes_for(code: str, kind: str) -> bytes:
        """What this stand-in writes for ``code``'s file of ``kind``.

        The STL is a real binary one, a single triangle under a header naming the
        code, so an import can draw its picture from it.
        """

        digest = hashlib.sha256(code.encode()).hexdigest()
        if kind != "stl":
            return f"rebuilt {kind} of {digest}\n".encode()
        header = f"rebuilt stl of {digest}".encode().ljust(80, b" ")
        triangle = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0)
        return header + struct.pack("<I", 1) + triangle


STEP_SOURCE = "from build123d import Box\n\nresult = Box(10, 10, 10)\n"


def write_item(root: Path, name: str = "l-bracket", *, step_source: str = STEP_SOURCE) -> Path:
    """One mechanical catalog item, wherever it is asked for."""
    item = root / name
    (item / "steps").mkdir(parents=True)
    (item / "artifacts" / "01").mkdir(parents=True)
    (item / "steps" / "01.py").write_text(step_source)
    (item / "artifacts" / "01" / "model.stl").write_bytes(b"solid\n")
    (item / "manifest.json").write_text(
        json.dumps(
            {
                "id": name,
                "name": name.replace("-", " ").title(),
                "domain": "mechanical",
                "tags": ["bracket"],
                "steps": [{"index": 1, "instruction": "A bracket.", "code": "steps/01.py"}],
            },
            indent=2,
        )
    )
    (item / "source.json").write_text(json.dumps({"license": "MIT"}, indent=2))
    return item


def builder_stood_in(monkeypatch) -> None:
    """Have the check for a configured build worker pass, for a test whose
    imports are rebuilt by a stand-in of its own rather than by a worker."""
    from cadless.catalog import importer  # noqa: PLC0415

    monkeypatch.setattr(importer, "require_builder", lambda settings: None)


def rebuild_without_a_worker(monkeypatch) -> FakeRebuild:
    """Have every import in the test that passes no ``rebuild`` of its own
    rebuild through a :class:`FakeRebuild`."""
    from cadless.catalog import importer  # noqa: PLC0415

    fake = FakeRebuild()
    real = importer.rebuild_steps
    builder_stood_in(monkeypatch)
    # No worker builds a kit's leaves here either: its script goes to the
    # stand-in, as a root of one solid's does.
    monkeypatch.setattr(importer, "kit_plan", lambda package, root: None)
    monkeypatch.setattr(
        importer,
        "rebuild_steps",
        lambda codes, out_dir, **kwargs: real(
            codes, out_dir, **{**kwargs, "rebuild": kwargs.get("rebuild") or fake}
        ),
    )
    return fake
