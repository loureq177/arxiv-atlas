from contextlib import contextmanager
from datetime import date
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from arxiv_atlas.api.app import create_app
from arxiv_atlas.api.jobs import BuildJob
from arxiv_atlas.cli import app


@pytest.mark.parametrize("command", ["run", "refresh", "build"])
def test_commands_parse_options(command):
    result = CliRunner().invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output


def test_run_disables_auto_refresh_by_default():
    with (
        patch("arxiv_atlas.cli._ensure_postgres") as ensure_db,
        patch("arxiv_atlas.cli._refresh_loop") as loop_mock,
        patch("uvicorn.run") as uvicorn_mock,
    ):
        result = CliRunner().invoke(app, ["run"])
        assert result.exit_code == 0, result.output
        ensure_db.assert_called_once()
        uvicorn_mock.assert_called_once()
        loop_mock.assert_not_called()


def test_run_starts_auto_refresh_only_when_opted_in():
    with (
        patch("arxiv_atlas.cli._ensure_postgres") as ensure_db,
        patch("arxiv_atlas.cli.threading.Thread") as thread_cls,
        patch("uvicorn.run") as uvicorn_mock,
    ):
        result = CliRunner().invoke(app, ["run", "--auto-refresh"])
        assert result.exit_code == 0, result.output
        ensure_db.assert_called_once()
        uvicorn_mock.assert_called_once()
        thread_cls.assert_called_once()
        thread_cls.return_value.start.assert_called_once()


def test_ensure_postgres_starts_compose_when_local_db_down(tmp_path):
    from arxiv_atlas.cli import DEFAULT_DSN, _ensure_postgres

    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services:\n  db: {}\n")
    with (
        patch("arxiv_atlas.cli._db_reachable", side_effect=[False, True]),
        patch("arxiv_atlas.cli._find_compose_file", return_value=compose_file),
        patch("arxiv_atlas.cli.shutil.which", return_value="/usr/bin/podman"),
        patch("arxiv_atlas.cli.subprocess.run") as run_mock,
    ):
        _ensure_postgres(DEFAULT_DSN)
    run_mock.assert_called_once_with(
        ["/usr/bin/podman", "compose", "-f", str(compose_file), "up", "-d", "db"],
        check=True,
    )


def test_ensure_postgres_does_not_start_compose_for_remote_host():
    import typer

    from arxiv_atlas.cli import _ensure_postgres

    with (
        patch("arxiv_atlas.cli._db_reachable", return_value=False),
        patch("arxiv_atlas.cli.subprocess.run") as run_mock,
        pytest.raises(typer.Exit),
    ):
        _ensure_postgres("postgresql://atlas:atlas@db.example.com:5432/atlas")
    run_mock.assert_not_called()


def test_manual_refresh_endpoints():
    started: list[tuple[list[str], date]] = []

    class FakeManager:
        def __init__(self, busy: bool = False) -> None:
            self.busy = busy

        def list_jobs(self):
            return []

        def start(self, domain_keys, since):
            if self.busy:
                raise RuntimeError("a build is already in progress")
            started.append((list(domain_keys), since))
            return BuildJob(
                id="job1",
                name="Machine Learning",
                domain_keys=list(domain_keys),
                since=since.isoformat(),
            )

    conn = MagicMock()
    conn.execute.return_value.fetchone.return_value = (["q-bio"], date(2024, 1, 1))

    @contextmanager
    def connect():
        yield conn

    client = TestClient(create_app(connect=connect, build_manager=FakeManager()))  # type: ignore[arg-type]

    res = client.post("/api/runs/7/refresh")
    assert res.status_code == 202
    assert res.json()["id"] == "job1"
    assert started[-1] == (["q-bio"], date(2024, 1, 1))

    res_latest = client.post("/api/refresh")
    assert res_latest.status_code == 202
    assert started[-1] == (["q-bio"], date(2024, 1, 1))

    conn.execute.return_value.fetchone.return_value = None
    assert client.post("/api/runs/999/refresh").status_code == 404

    res_default = client.post("/api/refresh")
    assert res_default.status_code == 202
    assert started[-1] == (["ml"], date(2020, 1, 1))

    busy_client = TestClient(create_app(connect=connect, build_manager=FakeManager(busy=True)))  # type: ignore[arg-type]
    assert busy_client.post("/api/refresh").status_code == 409


def test_temporary_terminal_commands_are_removed():
    for removed in ("search", "topics", "trends"):
        result = CliRunner().invoke(app, [removed])
        assert result.exit_code != 0


def test_install_completion_zsh_respects_zdotdir(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    zdotdir = fake_home / ".config/zsh"
    zdotdir.mkdir(parents=True)
    (zdotdir / ".zshrc").write_text('source "$ZDOTDIR/shared.zsh"\n', encoding="utf-8")
    (zdotdir / "shared.zsh").write_text('fpath=("$HOME/.zfunc" $fpath)\n', encoding="utf-8")

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("ZDOTDIR", str(zdotdir))
    with patch("arxiv_atlas.cli._get_shell_name", return_value="zsh"):
        result = CliRunner().invoke(app, ["--install-completion"], prog_name="atlas")
    assert result.exit_code == 0, result.output
    assert (fake_home / ".zfunc/_atlas").is_file()
    assert not (fake_home / ".zshrc").exists()
    assert (zdotdir / ".zshrc").read_text(encoding="utf-8") == 'source "$ZDOTDIR/shared.zsh"\n'

    # Plain ZDOTDIR without .zfunc configured writes to $ZDOTDIR/.zshrc, never ~/.zshrc.
    plain_zdotdir = fake_home / ".config/zsh-plain"
    plain_zdotdir.mkdir()
    monkeypatch.setenv("ZDOTDIR", str(plain_zdotdir))
    with patch("arxiv_atlas.cli._get_shell_name", return_value="zsh"):
        result = CliRunner().invoke(app, ["--install-completion"], prog_name="atlas")
    assert result.exit_code == 0, result.output
    assert not (fake_home / ".zshrc").exists()
    assert "fpath+=~/.zfunc" in (plain_zdotdir / ".zshrc").read_text(encoding="utf-8")
