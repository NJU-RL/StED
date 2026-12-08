#!/usr/bin/env python3
from __future__ import annotations

import faulthandler
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main() -> None:
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    interval = int(os.environ.get("STED_EVAL_STACK_INTERVAL", "120"))
    if interval > 0:
        faulthandler.dump_traceback_later(interval, repeat=True)
    try:
        from sted_robotwin.act.evaluate_policy import main as evaluate

        evaluate()
    finally:
        faulthandler.cancel_dump_traceback_later()

if __name__ == "__main__":
    main()
