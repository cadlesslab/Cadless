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
