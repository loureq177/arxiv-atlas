import pytest
from typer.testing import CliRunner

from arxiv_atlas.cli import app


@pytest.mark.parametrize("command", ["run", "search", "topics", "trends"])
def test_every_command_parses_its_options(command):
    # Typer reads options from the function signatures; a bad annotation fails here.
    result = CliRunner().invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output
