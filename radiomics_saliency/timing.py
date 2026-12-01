"""Wall-clock timing lines for the run logs.

Every timed block prints one ``[timing] <label> <seconds>s`` line to stdout. The job
scheduler (experiments/common/pipeline.py) keeps each job's log, so these lines sit next to
the run's result and the log shows where a condition's time went.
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
