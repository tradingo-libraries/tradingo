"""Helper functions for DAG parallel execution tests."""

from __future__ import annotations

import threading
import time
from typing import Any

import pandas as pd

# Shared state for test assertions
call_log: list[str] = []
call_log_lock = threading.Lock()

# Dated call log: records (task_label, start_date, end_date) tuples
call_log_dated: list[tuple[str, Any, Any]] = []

# Events for controlling execution order in tests
gate_a = threading.Event()
gate_b = threading.Event()
gate_c = threading.Event()


def reset() -> None:
    """Reset shared state between tests."""
    call_log.clear()
    call_log_dated.clear()
    gate_a.clear()
    gate_b.clear()
    gate_c.clear()


def noop(**kwargs: object) -> None:
    """No-op task function."""


def record_a(**kwargs: object) -> None:
    """Record that task A ran."""
    with call_log_lock:
        call_log.append("a")


def record_b(**kwargs: object) -> None:
    """Record that task B ran."""
    with call_log_lock:
        call_log.append("b")


def record_c(**kwargs: object) -> None:
    """Record that task C ran."""
    with call_log_lock:
        call_log.append("c")


def slow_a(**kwargs: object) -> None:
    """Task A that signals and waits."""
    gate_a.set()
    time.sleep(0.05)
    with call_log_lock:
        call_log.append("a")


def slow_b(**kwargs: object) -> None:
    """Task B that signals and waits."""
    gate_b.set()
    time.sleep(0.05)
    with call_log_lock:
        call_log.append("b")


def gated_a(**kwargs: object) -> None:
    """Task A gated by event."""
    with call_log_lock:
        call_log.append("a")
    gate_a.set()


def gated_b(**kwargs: object) -> None:
    """Task B waits for A to finish first."""
    gate_a.wait(timeout=5)
    with call_log_lock:
        call_log.append("b")
    gate_b.set()


def gated_c(**kwargs: object) -> None:
    """Task C waits for B to finish first."""
    gate_b.wait(timeout=5)
    with call_log_lock:
        call_log.append("c")


def fail_a(**kwargs: object) -> None:
    """Task that always fails."""
    raise ValueError("task_a failed")


def fail_b(**kwargs: object) -> None:
    """Task that always fails."""
    raise RuntimeError("task_b failed")


def record_a_dated(
    start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any
) -> None:
    """Record task A with date range."""
    with call_log_lock:
        call_log_dated.append(("a", start_date, end_date))


def record_b_dated(
    start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any
) -> None:
    """Record task B with date range."""
    with call_log_lock:
        call_log_dated.append(("b", start_date, end_date))


def record_c_dated(
    start_date: pd.Timestamp, end_date: pd.Timestamp, **kwargs: Any
) -> None:
    """Record task C with date range."""
    with call_log_lock:
        call_log_dated.append(("c", start_date, end_date))


# Thread-aware recording: captures (task_label, start_date, end_date, thread_name)
call_log_threaded: list[tuple[str, Any, Any, str]] = []


def reset_threaded() -> None:
    """Reset threaded call log."""
    call_log_threaded.clear()


def record_a_threaded(
    start_date: Any = None, end_date: Any = None, **kwargs: Any
) -> None:
    """Record task A with thread info."""
    with call_log_lock:
        call_log_threaded.append(
            ("a", start_date, end_date, threading.current_thread().name)
        )


def record_b_threaded(
    start_date: Any = None, end_date: Any = None, **kwargs: Any
) -> None:
    """Record task B with thread info."""
    with call_log_lock:
        call_log_threaded.append(
            ("b", start_date, end_date, threading.current_thread().name)
        )


def record_c_threaded(
    start_date: Any = None, end_date: Any = None, **kwargs: Any
) -> None:
    """Record task C with thread info."""
    with call_log_lock:
        call_log_threaded.append(
            ("c", start_date, end_date, threading.current_thread().name)
        )


# Fail on specific step for recovery testing
fail_step_counter: dict[str, int] = {}
fail_step_counter_lock = threading.Lock()


def reset_fail_counter() -> None:
    """Reset the fail step counter."""
    fail_step_counter.clear()


def record_a_fail_second(
    start_date: Any = None, end_date: Any = None, **kwargs: Any
) -> None:
    """Record task A; fail on the 2nd call."""
    with fail_step_counter_lock:
        fail_step_counter.setdefault("a", 0)
        fail_step_counter["a"] += 1
        count = fail_step_counter["a"]
    if count == 2:
        raise RuntimeError("task_a failed on call 2")
    with call_log_lock:
        call_log_dated.append(("a", start_date, end_date))


# ---------------------------------------------------------------------------
# Celery-batched test helpers
# ---------------------------------------------------------------------------

# Records (task_label, start_date, end_date, clean_flag) for each dispatched step
celery_batch_log: list[tuple[str, Any, Any, Any]] = []
celery_batch_log_lock = threading.Lock()


def reset_celery_batch_log() -> None:
    celery_batch_log.clear()


def record_a_celery(
    start_date: Any = None,
    end_date: Any = None,
    clean: bool | None = None,
    **kwargs: Any,
) -> None:
    with celery_batch_log_lock:
        celery_batch_log.append(("a", start_date, end_date, clean))


def record_b_celery(
    start_date: Any = None,
    end_date: Any = None,
    clean: bool | None = None,
    **kwargs: Any,
) -> None:
    with celery_batch_log_lock:
        celery_batch_log.append(("b", start_date, end_date, clean))


def record_c_celery(
    start_date: Any = None,
    end_date: Any = None,
    clean: bool | None = None,
    **kwargs: Any,
) -> None:
    with celery_batch_log_lock:
        celery_batch_log.append(("c", start_date, end_date, clean))


def fail_a_celery(**kwargs: Any) -> None:
    raise RuntimeError("celery task_a failed")


# ---------------------------------------------------------------------------
# Background execution helpers — gate pattern for deterministic timing tests
# ---------------------------------------------------------------------------


def blocking_a(**kwargs: object) -> None:
    """Signal that A has started (gate_a), then block until gate_c is set."""
    gate_a.set()
    gate_c.wait(timeout=5)
    with call_log_lock:
        call_log.append("a")


def one_row_frame(**kwargs: object) -> pd.DataFrame:
    return pd.DataFrame(
        {"a": [1.0]},
        index=pd.DatetimeIndex(["2026-01-01"], tz="UTC", name="DateTime"),
    )


def make_frame() -> Any:
    import pandas as pd

    return pd.DataFrame(
        {"x": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2, tz="UTC")
    )


def passthrough(frame: Any) -> Any:
    return frame
