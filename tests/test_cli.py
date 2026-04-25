"""CLI smoke tests. Avoids loading the model by exercising --help only.

A real CLI run is implicitly covered by test_align_e2e (slow tier).
"""

import subprocess
import sys


def test_cli_help_exits_zero():
    result = subprocess.run(
        [sys.executable, '-m', 'forcealign.cli', '--help'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert 'audio' in result.stdout
    assert 'words_file' in result.stdout


def test_cli_console_script_help_exits_zero():
    result = subprocess.run(
        ['forcealign', '--help'],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert 'audio' in result.stdout
