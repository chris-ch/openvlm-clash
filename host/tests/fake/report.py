"""The test of `./openvlm report` without a board (make board-report-test): the package's own script and software, with stand-ins
for sudo, xmutil and the board (fake_board.py), once with Python's results and once with each fault. The summary at the end of
report.txt must name the part that is wrong, and only that one.

    uv run --project host python host/tests/fake/report.py temp/kr260/openvlm

The package is copied first, with hard links, to temp/report-test, so that its folder stays as it was. This runs the software of
the package with this computer's Python and packages, not the arm64 ones of the package.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAME = "same as Python's"
# The fault, what the summary must say of each part, and the last line.
CASES = {
    "": dict(memory=SAME, encoder=SAME, language=SAME, words=SAME),
    "memory": dict(memory="differs", encoder="not run", language="not run", words="not run"),
    "vector": dict(memory=SAME, encoder="differs", language=SAME, words=SAME),
    "layer": dict(memory=SAME, encoder=SAME, language="differs", words=SAME),
    "word": dict(memory=SAME, encoder=SAME, language=SAME, words="differs"),
}
LABELS = dict(memory="memory:", encoder="encoder:", language="language layers:", words="words:")


def stand_ins(folder: Path) -> None:
    """sudo, which runs Python with the stand-in board on its path, and xmutil, which notes the chip it loads."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sudo").write_text(f"""#!/usr/bin/env bash
while [[ $1 == *=* ]]; do shift; done          # PYTHONPATH=packages: the package's packages are for arm64
if [[ $1 == python3 ]]; then shift; PYTHONPATH={HERE} exec {sys.executable} "$@"; fi
exec "$@"
""")
    (folder / "xmutil").write_text("""#!/usr/bin/env bash
case $1 in
  loadapp) echo "$2" >"$FAKE_LOADED"; echo "$2: loaded to slot 0"; echo "Loaded with slot_handle 0" ;;
  unloadapp) echo none >"$FAKE_LOADED" ;;
esac
""")
    for name in ("sudo", "xmutil"):
        (folder / name).chmod(0o755)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", type=Path)
    parser.add_argument("--copy", type=Path, default=Path("temp/report-test"))
    parser.add_argument("--show", action="store_true", help="print every report.txt")
    arguments = parser.parse_args()
    copy = arguments.copy.resolve() / "openvlm"
    shutil.rmtree(copy.parent, ignore_errors=True)
    copy.parent.mkdir(parents=True)
    subprocess.run(["cp", "-al", str(arguments.package.resolve()), str(copy)], check=True)
    bin_ = copy.parent / "bin"
    stand_ins(bin_)
    failed = 0
    for fault, wanted in CASES.items():
        for leftover in ("report.txt", "report-summary.txt"):
            (copy / leftover).unlink(missing_ok=True)
        env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FAKE_PACKAGE": str(copy), "FAKE_FAULT": fault,
               "FAKE_LOADED": str(copy.parent / "loaded")}
        env.pop("VIRTUAL_ENV", None)
        run = subprocess.run([str(copy / "openvlm"), "report"], cwd=copy, env=env, capture_output=True, text=True)
        report = (copy / "report.txt").read_text()
        summary = report[report.rindex("--- summary"):].splitlines()
        found = {part: next(line[len(label):].strip() for line in summary if line.startswith(label)) for part, label in LABELS.items()}
        good = found == wanted and (run.returncode == 0) == (fault == "") and summary[-1].startswith(
            "--- everything is the same" if fault == "" else "--- not everything")
        failed += not good
        print(f"{fault or 'no fault':9} {'right' if good else 'WRONG'}: " + "; ".join(f"{p} {v}" for p, v in found.items())
              + f"; exit {run.returncode}; {summary[-1]}", flush=True)
        if not good or arguments.show:
            print(report, run.stderr, sep="\n")
        for found_file in copy.glob("data/results/*/found-*.bin"):
            found_file.unlink()
    shutil.rmtree(copy.parent)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
