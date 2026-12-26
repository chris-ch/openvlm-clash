import os
import subprocess

import pytest

from chip import LOWER, ROOT

SCRIPT = ROOT / "board" / "setup.sh"
BEFORE = 'LINUX_KERNEL_CMDLINE="quiet splash"\n'


def run(tmp_path, *arguments):
    """The script on a copy of the settings; the stand-in for flash-kernel copies them into the boot script."""
    stand_in = tmp_path / "flash-kernel"
    stand_in.write_text(f'#!/bin/sh\ncp "{tmp_path / "settings"}" "{tmp_path / "boot"}"\n')
    stand_in.chmod(0o755)
    environment = dict(os.environ, SETTINGS=str(tmp_path / "settings"), BOOT_SCRIPT=str(tmp_path / "boot"), FLASH_KERNEL=str(stand_in))
    return subprocess.run([SCRIPT, *arguments], env=environment, capture_output=True, text=True)


def test_the_limit_is_where_the_chip_starts():
    assert LOWER == 1408 * 2**20 and "mem=1408M" in SCRIPT.read_text()


def test_setup_adds_the_option_once_and_undo_takes_it_away(tmp_path):
    (tmp_path / "settings").write_text(BEFORE)
    for _ in range(2):
        assert run(tmp_path).returncode == 0
        assert (tmp_path / "settings").read_text() == 'LINUX_KERNEL_CMDLINE="quiet splash mem=1408M"\n'
    assert "mem=1408M" in (tmp_path / "boot").read_text()
    assert run(tmp_path, "--undo").returncode == 0
    assert (tmp_path / "settings").read_text() == BEFORE and "mem=" not in (tmp_path / "boot").read_text()


@pytest.mark.parametrize("settings", ['LINUX_KERNEL_CMDLINE="quiet mem=2047M"\n', "nothing here\n"])
def test_setup_stops_without_changing_anything(tmp_path, settings):
    (tmp_path / "settings").write_text(settings)
    result = run(tmp_path)
    assert result.returncode != 0 and "error" in result.stderr
    assert (tmp_path / "settings").read_text() == settings
