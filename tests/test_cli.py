import pytest
from typer.testing import CliRunner

from arxiv_atlas.cli import app


@pytest.mark.parametrize("command", ["run", "build"])
def test_commands_parse_options(command):
    result = CliRunner().invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output


def test_temporary_terminal_commands_are_removed():
    for removed in ("search", "topics", "trends"):
        result = CliRunner().invoke(app, [removed])
        assert result.exit_code != 0
