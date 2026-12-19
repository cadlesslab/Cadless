import pytest

from cadless.config import Settings


def test_a_data_directory_given_relative_is_read_from_where_the_server_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CADLESS_WORKER_STAGING_DIR", raising=False)

    settings = Settings(data_dir="runtime-db")

    assert settings.data_dir == tmp_path / "runtime-db"
    assert settings.worker_staging_root == tmp_path / "runtime-db" / "worker-staging"


def test_a_staging_directory_given_relative_is_read_from_where_the_server_runs(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    assert Settings(worker_staging_dir="stage").worker_staging_root == tmp_path / "stage"


def test_the_default_data_directory_is_named_by_where_it_is(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CADLESS_DATA_DIR", raising=False)

    assert Settings(_env_file=None).data_dir == tmp_path / "runtime-db"


def _raw_public_key() -> str:
    import base64

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    raw = Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return base64.b64encode(raw).decode()


def test_trusted_signers_are_read_from_the_environment_as_a_json_object(monkeypatch):
    import json

    key = _raw_public_key()
    monkeypatch.setenv("CADLESS_TRUSTED_SIGNERS", json.dumps({"publisher": key}))

    assert Settings(_env_file=None).trusted_signers == {"publisher": key}


@pytest.mark.parametrize(
    "key",
    [
        "AAAA",  # base64, but 3 bytes
        "not base64 at all!",
    ],
)
def test_a_trusted_signer_whose_key_is_not_32_bytes_of_base64_is_refused_at_startup(
    monkeypatch, key
):
    import json

    monkeypatch.setenv("CADLESS_TRUSTED_SIGNERS", json.dumps({"publisher": key}))

    with pytest.raises(ValueError, match="'publisher'.*32 bytes"):
        Settings(_env_file=None)


def test_no_trusted_signers_by_default(monkeypatch):
    monkeypatch.delenv("CADLESS_TRUSTED_SIGNERS", raising=False)

    assert Settings(_env_file=None).trusted_signers == {}


def _b64(hex_point: str) -> str:
    import base64

    return base64.b64encode(bytes.fromhex(hex_point)).decode()


@pytest.mark.parametrize(
    "point",
    [
        "01" + "00" * 31,  # the identity, under which one forged signature verifies anything
        "00" * 32,  # all zero: a point of order 4
        "ec" + "ff" * 30 + "7f",  # the point of order 2
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",  # order 8
        "ee" + "ff" * 30 + "7f",  # the identity again, its y written past the field prime
    ],
)
def test_a_trusted_signer_whose_key_is_a_point_of_small_order_is_refused(monkeypatch, point):
    import json

    monkeypatch.setenv("CADLESS_TRUSTED_SIGNERS", json.dumps({"publisher": _b64(point)}))

    with pytest.raises(ValueError, match="'publisher'"):
        Settings(_env_file=None)


def test_one_key_under_two_signer_names_is_refused(monkeypatch):
    import json

    key = _raw_public_key()
    monkeypatch.setenv("CADLESS_TRUSTED_SIGNERS", json.dumps({"a": key, "b": key}))

    with pytest.raises(ValueError, match="'a'.*'b'|'b'.*'a'"):
        Settings(_env_file=None)


def test_a_refused_signer_key_is_not_repeated_in_the_error(monkeypatch):
    """A private key pasted where the public one goes must not reach the log
    that a refused start writes."""
    import base64
    import json

    from pydantic import ValidationError

    pasted = base64.b64encode(bytes(range(64))).decode()  # a seed and its public half
    monkeypatch.setenv("CADLESS_TRUSTED_SIGNERS", json.dumps({"publisher": pasted}))

    with pytest.raises(ValidationError) as refused:
        Settings(_env_file=None)

    assert "'publisher'" in str(refused.value)
    # pydantic shortens what it repeats to its head and its tail.
    assert pasted[:8] not in str(refused.value)
    assert pasted[-8:] not in str(refused.value)


def test_every_setting_read_from_the_environment_is_listed_in_the_env_example():
    # The README sends operators to .env.example for "the full list"; a setting
    # added to Settings without a line there is one they cannot find.
    import re
    from pathlib import Path

    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    listed = set(re.findall(r"\bCADLESS_[A-Z0-9_]+\b", example))
    prefix = Settings.model_config["env_prefix"]
    read = {(field.alias or prefix + name).upper() for name, field in Settings.model_fields.items()}

    assert sorted(read - listed) == []


@pytest.mark.parametrize("name", ["slicer_max_bytes", "worker_file_max_bytes"])
def test_a_file_cap_past_the_hard_file_size_limit_is_refused(monkeypatch, name):
    # The cap is applied one byte past itself as a child's hard limit, which no
    # process can raise past its own: set past it, every slice or build failed.
    import resource

    from cadless.config import refuse_file_caps_past_the_limit

    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1000, 1000))

    with pytest.raises(ValueError, match=f"CADLESS_{name.upper()}=1000 .* 1000 bytes"):
        refuse_file_caps_past_the_limit(Settings(_env_file=None, **{name: 1000}), name)
    refuse_file_caps_past_the_limit(Settings(_env_file=None, **{name: 999}), name)


def test_a_file_cap_is_not_held_to_a_file_size_limit_there_is_none_of(monkeypatch):
    import resource

    from cadless.config import refuse_file_caps_past_the_limit

    # A small stand-in for the platform's value, which is -1 on Linux and
    # 2**63 - 1 on macOS, so the default cap is past it wherever this runs.
    monkeypatch.setattr(resource, "RLIM_INFINITY", 1000)
    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1000, 1000))

    refuse_file_caps_past_the_limit(Settings(_env_file=None), "slicer_max_bytes")


def test_settings_are_built_under_a_file_size_limit_below_their_caps(monkeypatch):
    """Policy lock, not a regression guard: it passed before the start-up check
    existed. It holds the decision that the check runs at server start rather
    than as a :class:`Settings` validator. A build's child is held to the cap
    and builds the settings too, so a validator would fail every build its
    parent was right to start."""
    import resource

    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1000, 1000))

    assert Settings(_env_file=None, slicer_max_bytes=5000).slicer_max_bytes == 5000


def _api_started(tmp_path, monkeypatch, **caps) -> None:
    """Start and stop the API under a hard file-size limit of 1000 bytes."""
    import resource

    from fastapi.testclient import TestClient

    import backend.app as backend_app
    from cadless.store import Store

    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1000, 1000))
    for name, value in {"slicer_max_bytes": 1, "worker_file_max_bytes": 1, **caps}.items():
        monkeypatch.setattr(backend_app.settings, name, value)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(backend_app.create_app(store=store)):
        pass


def test_the_api_does_not_start_with_a_slicer_cap_it_cannot_hold(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="CADLESS_SLICER_MAX_BYTES"):
        _api_started(tmp_path, monkeypatch, slicer_max_bytes=1000)


def test_the_api_that_runs_builds_does_not_start_with_a_build_cap_it_cannot_hold(
    tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="CADLESS_WORKER_FILE_MAX_BYTES"):
        _api_started(tmp_path, monkeypatch, worker_url="", worker_file_max_bytes=1000)


def test_the_api_that_hands_builds_to_a_worker_is_not_held_to_their_cap(tmp_path, monkeypatch):
    # The worker holds its builds to it, and refuses to start on it, itself.
    _api_started(tmp_path, monkeypatch, worker_url="http://worker:9000", worker_file_max_bytes=1000)


def test_every_cap_that_cannot_be_held_is_named_at_once(monkeypatch):
    import resource

    from cadless.config import refuse_file_caps_past_the_limit

    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1000, 1000))
    cfg = Settings(_env_file=None, slicer_max_bytes=1000, worker_file_max_bytes=2000)

    with pytest.raises(
        ValueError, match="SLICER_MAX_BYTES=1000, CADLESS_WORKER_FILE_MAX_BYTES=2000"
    ):
        refuse_file_caps_past_the_limit(cfg, "slicer_max_bytes", "worker_file_max_bytes")


def test_the_worker_does_not_start_with_a_file_cap_it_cannot_hold(monkeypatch):
    import resource

    from fastapi.testclient import TestClient

    import worker.service as service

    monkeypatch.setattr(resource, "getrlimit", lambda _which: (1000, 1000))
    monkeypatch.setenv("CADLESS_WORKER_FILE_MAX_BYTES", "1000")

    with pytest.raises(ValueError, match="CADLESS_WORKER_FILE_MAX_BYTES"):
        with TestClient(service.app):
            pass
