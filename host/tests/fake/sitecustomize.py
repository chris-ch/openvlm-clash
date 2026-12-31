"""Puts the stand-in board of fake_board.py in place of the real one, before host/'s scripts import it: on the PATH of Python
only in the test of ./openvlm report (report.py), never on the board."""
import os
import sys

if os.environ.get("FAKE_PACKAGE"):
    sys.path.insert(1, os.path.join(os.environ["FAKE_PACKAGE"], "host"))
    import chip
    from fake_board import FakeBoard

    chip.Board = FakeBoard
