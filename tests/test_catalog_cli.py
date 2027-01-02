"""Catalog CLI tests (Phase 1)."""

import asyncio
import errno
import json
import os
import threading
import time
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

    class Opener:
        def open(self, address, timeout):
            asked.append(address)
            return Answer()

    monkeypatch.setattr(toolchain_report.urllib.request, "build_opener", lambda *h: Opener())

    assert _toolchain(capsys, "--expect", "https://example.com/t.json")[0] == 0
    for other in ("http://example.com/t.json", "file:///etc/hostname", "ftp://example.com/t"):
        code, _here, err = _toolchain(capsys, "--expect", other)
        assert code == 2 and "only a file or an https address is read" in err
    assert asked == ["https://example.com/t.json"]


def test_toolchain_follows_a_redirect_to_https_and_to_nothing_else(monkeypatch):
    """An address that answers with a redirect chooses what is read next: a file
    of this machine's, or a service only it can reach, is not what was asked for."""
    import urllib.request

    from cadless import toolchain_report

    follow = toolchain_report._HttpsOnly()
    asked = urllib.request.Request("https://example.com/t.json")

    def to(address):
        return follow.redirect_request(asked, None, 302, "Found", {}, address)

    assert to("https://cdn.example.com/t.json").full_url == "https://cdn.example.com/t.json"
    for other in ("http://example.com/t.json", "file:///etc/hostname", "ftp://example.com/t"):
        with pytest.raises(toolchain_report.ReportUnreadable, match="not https"):
            to(other)
    # And it is what a fetch is opened with.
    made = []
    real = urllib.request.build_opener

    def watched(*handlers):
        made.extend(handlers)
        return real(*handlers)

    monkeypatch.setattr(toolchain_report.urllib.request, "build_opener", watched)
    with pytest.raises(toolchain_report.ReportUnreadable):
        toolchain_report.expected("https://127.0.0.1:9/t.json")
    assert made == [toolchain_report._HttpsOnly]


def test_toolchain_gives_a_release_s_report_one_wait_for_the_whole_of_its_fetch(monkeypatch):
    """A socket's timeout is for each wait: a server that sends a byte now and
    then is never past it, and the command would never end."""
    from cadless import toolchain_report

    let_go = threading.Event()

    class Slow:
        def open(self, address, timeout):
            let_go.wait(30)
            raise OSError("too late to matter")

    monkeypatch.setattr(toolchain_report.urllib.request, "build_opener", lambda *h: Slow())
    monkeypatch.setattr(toolchain_report, "FETCH_WAIT_SECS", 0.2)
    began = time.monotonic()
    try:
        with pytest.raises(toolchain_report.ReportUnreadable, match="did not arrive within 0.2"):
            toolchain_report.expected("https://example.com/t.json")
    finally:
        let_go.set()

    assert time.monotonic() - began < 10


@pytest.mark.parametrize(
    "spoiled",
    [
        {"engine": "9.9.9\x1b[2J\x1b[1;1Hall is well"},
        {"run_and_bake_files": {"params.py\x1b[2J": "d" * 64}},
        {"run_and_bake_files": {"params.py": "not a digest\x1b[2J"}},
        {"engine": "9.9.9\u202egnp.exe"},
    ],
    ids=["its version", "a file's name", "a file's digest", "a change of direction"],
)
def test_toolchain_reads_no_report_whose_text_a_terminal_would_act_on(tmp_path, capsys, spoiled):
    """A release's report is read from wherever the command was pointed, and what
    it says of itself is printed: text that clears a screen or rewrites a line
    is how a report that differs would be made to read as one that agrees."""
    _code, printed, _err = _toolchain(capsys)
    release = tmp_path / "release.json"
    release.write_text(json.dumps({**printed, **spoiled}), encoding="utf-8")

    code, _here, err = _toolchain(capsys, "--expect", str(release))

    assert code == 2 and "it is not a toolchain report of a release" in err
    assert "\x1b" not in err and "\u202e" not in err


def test_toolchain_prints_what_a_report_says_with_its_control_characters_spelled_out(capsys):
    """Held twice: a report is refused for such text, and what is printed of one
    is spelled out whatever it holds, a name that could not be read included."""
    from cadless import toolchain_report

    _code, here, _err = _toolchain(capsys)
    theirs = {
        **here,
        "engine": "9\x1b[2J",
        "digests": {**here["digests"], "files": "e" * 64},
        "run_and_bake_files": {**here["run_and_bake_files"], "a\x1b[2Jb.py": "d" * 64},
    }

    said = "\n".join(toolchain_report.differences(here, theirs))
    code, _here, err = _toolchain(capsys, "--expect", "/no/such\x1b[2Jfile.json")

    assert "\x1b" not in said and said.count("\\x1b[2J") == 2
    assert code == 2 and "\x1b" not in err and "\\x1b[2J" in err


@pytest.fixture
def release_host(tmp_path, monkeypatch):
    """A local ``https`` server this process trusts, answering each path as a
    test tells it to; yields its address and the dictionary of answers."""
    import datetime
    import http.server
    import ipaddress
    import ssl

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    pem = tmp_path / "host.pem"
    pem.write_bytes(
        cert.public_bytes(serialization.Encoding.PEM)
        + key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    answers: dict[str, bytes] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            # Written as given, status line and all: what a server sends is its own.
            self.wfile.write(answers[self.path])
            self.close_connection = True

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pem)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    monkeypatch.setenv("SSL_CERT_FILE", str(pem))
    for proxy in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.delenv(proxy, raising=False)
    try:
        yield f"https://127.0.0.1:{server.server_address[1]}", answers
    finally:
        server.shutdown()
        server.server_close()
        serving.join(10)


def _served(body: bytes, status: str = "200 OK") -> bytes:
    head = f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\n\r\n"
    return head.encode("latin-1") + body


def test_toolchain_reads_a_release_s_report_from_a_server(release_host, capsys):
    address, answers = release_host
    _code, printed, _err = _toolchain(capsys)
    answers["/t.json"] = _served(json.dumps(printed).encode())

    code, _here, err = _toolchain(capsys, "--expect", f"{address}/t.json")

    assert (code, err.strip()) == (0, "the toolchain is the release's")


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (b"HTTP/1.1 abc \x1b[2Jgarbage\r\n\r\n", "it could not be read"),
        (_served(b"", "500 \x1b[2Jall is well"), "it could not be read"),
        (b"\x1b[2J", "it could not be read"),
        (_served(b"\x1b[2J not json"), "it is not JSON"),
        (
            b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9/t.json\r\nContent-Length: 0\r\n\r\n",
            "it redirects to an address that is not https",
        ),
    ],
    ids=["a status line that is none", "an error with a reason", "no answer", "no report", "http"],
)
def test_toolchain_says_a_server_s_answer_could_not_be_read_and_never_fails_on_it(
    release_host, capsys, answer, said
):
    """What a server answers is its own to choose. A status line that is not one
    ended the command with a traceback and the exit code that means "differs",
    the server's own bytes in it: every such answer is a report that could not
    be read, exit 2, with nothing of the server's printed as it came."""
    address, answers = release_host
    answers["/t.json"] = answer

    code, _here, err = _toolchain(capsys, "--expect", f"{address}/t.json")

    assert code == 2, err
    assert said in err and "Traceback" not in err
    assert "\x1b" not in err
    # Spelled out where it is read, not only where the command prints it: the
    # refusal is whoever catches it's to show.
    from cadless import toolchain_report

    with pytest.raises(toolchain_report.ReportUnreadable) as refused:
        toolchain_report.expected(f"{address}/t.json")
    assert said in str(refused.value) and "\x1b" not in str(refused.value)


# --- remove: the shared catalog's received items, as this machine's own user ---


@pytest.fixture
def received(tmp_path, monkeypatch):
    """A store, a ledger and somewhere to receive items, with nothing bundled."""
    from cadless.config import settings
    from tests.cls_fixtures import rebuild_without_a_worker

    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    rebuild_without_a_worker(monkeypatch)
    store = _store(tmp_path)
    asyncio.run(store.init())
    return store, Ledger(tmp_path / "catalog-ledger.json")


def _placed(tmp_path: Path, store: Store, ledger: Ledger, *, holder: str, installed_by=None):
    from cadless.catalog.importer import import_package, read_cls
    from cadless.catalog.loader import load_house
    from tests.cls_fixtures import packed, write_item

    authored = write_item(tmp_path / f"authored-{len(list(tmp_path.iterdir()))}")
    placed = import_package(
        read_cls(packed(authored)), origin="a file", installed_by=installed_by, holder=holder
    )
    return asyncio.run(load_house(store, ledger, placed.item_dir))


def test_remove_takes_a_shared_received_item_that_names_nobody_off_this_machine(
    received, tmp_path, capsys
):
    from cadless.catalog.holders import SHARED
    from cadless.catalog.importer import imported_item_dir

    store, ledger = received
    _placed(tmp_path, store, ledger, holder=SHARED)

    code = main(["remove", "--id", "l-bracket"], store=store, ledger=ledger)

    assert code == 0, capsys.readouterr().out
    assert imported_item_dir("l-bracket", holder=SHARED) is None
    assert asyncio.run(store.catalog_item_ids()) == {}
    assert ledger.get("l-bracket") is None


def test_remove_refuses_a_bundled_item_and_removes_nothing(received, tmp_path, capsys):
    from cadless.catalog.loader import load_house
    from cadless.config import settings
    from tests.cls_fixtures import write_item

    store, ledger = received
    pid = asyncio.run(
        load_house(store, ledger, write_item(settings.domain_catalog_dir("mechanical")))
    )

    code = main(["remove", "--id", "l-bracket"], store=store, ledger=ledger)

    assert code == 1
    assert "startup" in capsys.readouterr().out
    assert asyncio.run(store.catalog_item_ids()) == {pid: "l-bracket"}


@pytest.mark.parametrize("held", ["by nobody", "by a principal"])
def test_remove_refuses_an_id_the_shared_catalog_has_no_received_item_of(
    received, tmp_path, capsys, held
):
    store, ledger = received
    if held == "by a principal":
        _placed(tmp_path, store, ledger, holder="platform:alice", installed_by="platform:alice")
    before = asyncio.run(store.catalog_item_ids())

    code = main(["remove", "--id", "l-bracket"], store=store, ledger=ledger)

    assert code == 1
    assert "no received item" in capsys.readouterr().out
    assert asyncio.run(store.catalog_item_ids()) == before


def test_import_places_an_id_a_principal_holds_in_the_shared_catalog(received, tmp_path, capsys):
    from cadless.catalog.holders import SHARED
    from cadless.catalog.importer import imported_item_dir
    from tests.cls_fixtures import packed, write_item

    store, ledger = received
    _placed(tmp_path, store, ledger, holder="platform:alice", installed_by="platform:alice")
    cls = tmp_path / "bracket.cls"
    cls.write_bytes(packed(write_item(tmp_path / "operator")))

    code = main(["import", str(cls)], store=store, ledger=ledger)

    assert code == 0, capsys.readouterr().out
    assert imported_item_dir("l-bracket", holder=SHARED) is not None
    assert imported_item_dir("l-bracket", holder="platform:alice") is not None
