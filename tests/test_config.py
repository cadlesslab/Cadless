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
