"""Runs joint_fit.py for one source after another, to save the start of Python and its imports (about half the time of a fit). Started by fit_jobs.Worker.

One JSON line per fit on stdin, {"argv": [...], "log": PATH}, and its exit status on stdout. joint_fit.py is compiled once and runs in a new namespace each time.
"""
import gc
import json
import os
import sys
import traceback
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPT = Path(__file__).with_name("joint_fit.py")


def main():
    sys.path.insert(0, str(SCRIPT.parent))
    code = compile(SCRIPT.read_text(), str(SCRIPT), "exec")
    # a print of some library must not end up between the answers
    answers = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    for line in sys.stdin:
        job, status, space = json.loads(line), 0, {"__name__": "__main__", "__file__": str(SCRIPT)}
        sys.argv = [str(SCRIPT), *job["argv"]]
        with open(job["log"], "w") as log, redirect_stdout(log), redirect_stderr(log), warnings.catch_warnings():
            try:
                exec(code, space)
            except SystemExit as e:
                if e.code is not None and not isinstance(e.code, int):
                    print(e.code, file=sys.stderr)
                status = e.code if isinstance(e.code, int) else int(e.code is not None)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                status = 1
        answers.write(f"{status}\n")
        space.clear()  # its functions refer back to it, so the window arrays would stay
        gc.collect()


if __name__ == "__main__":
    main()
