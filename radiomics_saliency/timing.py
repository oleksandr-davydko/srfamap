"""Wall-clock timing lines for the run logs.

Every timed block prints one ``[timing] <label> <seconds>s`` line to stdout. The grid
scripts (scripts/grid_unit.sh, scripts/metrics_unit.sh) collect these lines from each run
and report them next to the run's result, so the log shows where a condition's time went.
"""
import time
from contextlib import contextmanager


def report(label: str, seconds: float, detail: str = '') -> None:
    print(f'[timing] {label} {seconds:.1f}s' + (f' ({detail})' if detail else ''), flush=True)


@contextmanager
def timed(label: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        report(label, time.perf_counter() - started)
