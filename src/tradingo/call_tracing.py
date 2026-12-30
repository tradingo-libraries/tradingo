"""Spans for a task's function call, its parameters, and the calls it makes directly.

:func:`traced_call` wraps a task function so that, inside a recorded trace, each call opens a
span named after the function with one ``param.<name>`` attribute per argument. On Python 3.12+
the functions it calls *directly* get a child span each, provided they live in a ``tradingo*``
package or in the task function's own top-level package. Nothing deeper is traced, and neither
are library (pandas, numpy, ...) or compiled functions.

Outside a recorded trace the wrapper only calls the function.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import enum
import functools
import inspect
import logging
import pathlib
import re
import sys
import threading
from collections.abc import Callable, Generator, Iterator, Mapping
from types import CodeType, FrameType
from typing import Any

from tradingo import telemetry

try:
    from opentelemetry import context as _context
    from opentelemetry import trace as _trace
    from opentelemetry.trace import Status, StatusCode
except ImportError:  # pragma: no cover - telemetry._tracer is None then
    pass

logger = logging.getLogger(__name__)

#: direct calls given their own span, per call of the task function; the rest are counted
MAX_CHILD_SPANS = 100
_MAX_VALUE = 1000
_MAX_ITEMS = 20
_MAX_DEPTH = 3

_SECRET_NAME = re.compile(
    r"passw|secret|token|credential|api_?key|access_?key|private_?key|(^|_)(pwd|auth|dsn)($|_)",
    re.IGNORECASE,
)
_SECRET_IN_TEXT = re.compile(
    r"((?:passw\w*|secret\w*|token|access\w*|api_?key)=)[^&;,\s'\"]+"
    r"|(://)[^/\s:@'\"]+:[^/\s@'\"]+(@)",
    re.IGNORECASE,
)
_REDACTED = "***"
# returned by a sys.monitoring callback to stop events from that code location
_DISABLE: Any = None
if sys.version_info >= (3, 12):
    _DISABLE = sys.monitoring.DISABLE
_GENERATOR_FLAGS = (
    inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
)


def _redact(text: str) -> str:
    return _SECRET_IN_TEXT.sub(
        lambda m: f"{m[1]}{_REDACTED}" if m[1] else f"{m[2]}{_REDACTED}{m[3]}", text
    )


def _truncate(text: str) -> str:
    return text if len(text) <= _MAX_VALUE else f"{text[:_MAX_VALUE]}..."


def _describe(value: Any, depth: int = 0) -> str:
    """A short, secret-free description of an argument.

    Data is summarised by its shape. Unknown objects are named by type only: their ``repr``
    may hold credentials (clients, settings).
    """
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, str):
        text = _redact(value)
        return _truncate(repr(text) if depth else text)
    if isinstance(
        value, (dt.date, dt.timedelta, pathlib.PurePath, enum.Enum, re.Pattern)
    ):
        return str(value)
    kind = type(value).__name__
    shape = getattr(value, "shape", None)
    if isinstance(shape, tuple):
        text = f"{kind} shape={shape}"
        index = getattr(value, "index", None)
        if index is not None and shape and shape[0]:
            text += f" index={index[0]}..{index[-1]}"
        return _truncate(text)
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        if depth >= _MAX_DEPTH:
            return f"{kind}[{len(value)}]"
        if isinstance(value, Mapping):
            items = [
                f"{k!r}: "
                + (
                    _REDACTED
                    if _SECRET_NAME.search(str(k))
                    else _describe(v, depth + 1)
                )
                for k, v in list(value.items())[:_MAX_ITEMS]
            ]
            left, right = "{", "}"
        else:
            items = [_describe(v, depth + 1) for v in list(value)[:_MAX_ITEMS]]
            left, right = "[", "]"
        if len(value) > _MAX_ITEMS:
            items.append(f"... {len(value)} in total")
        return _truncate(left + ", ".join(items) + right)
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


def _parameter_attributes(arguments: Mapping[str, Any]) -> dict[str, Any]:
    attributes: dict[str, Any] = {}
    for name, value in arguments.items():
        try:
            if _SECRET_NAME.search(name):
                described: Any = _REDACTED
            elif isinstance(value, (bool, int, float)):
                described = value
            else:
                described = _describe(value)
        except Exception:  # describing an argument must never fail the task
            described = f"<{type(value).__name__}>"
        attributes[f"param.{name}"] = described
    return attributes


def _bound_arguments(
    func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    try:
        signature = inspect.signature(func)
        bound = signature.bind_partial(*args, **kwargs).arguments
    except (TypeError, ValueError):
        return {**{str(i): a for i, a in enumerate(args)}, **kwargs}
    arguments: dict[str, Any] = {}
    for name, value in bound.items():
        # a **kwargs parameter's entries are parameters in their own right
        if signature.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
            arguments.update(value)
        else:
            arguments[name] = value
    return arguments


def _frame_arguments(frame: FrameType) -> dict[str, Any]:
    info = inspect.getargvalues(frame)
    arguments = {name: info.locals[name] for name in info.args if name != "self"}
    if info.varargs and info.locals[info.varargs]:
        arguments[info.varargs] = info.locals[info.varargs]
    if info.keywords:
        arguments.update(info.locals[info.keywords])
    return arguments


class _DirectCalls:
    """``sys.monitoring`` callbacks opening a span per direct call made by ``root``."""

    def __init__(self, root: CodeType, package: str):
        self.root = root
        self.package = package
        self.thread = threading.get_ident()
        self.open: dict[int, tuple[Any, Any]] = {}
        self.count = 0
        self.dropped = 0

    def _wanted(self, frame: FrameType) -> bool:
        module = str(frame.f_globals.get("__name__", ""))
        top = module.partition(".")[0]
        if module in (__name__, telemetry.__name__):
            return False
        return top == self.package or top.startswith("tradingo")

    # Callbacks run inside the traced code, so they must not raise.

    def start(self, code: CodeType, offset: int) -> Any:
        try:
            frame = sys._getframe(1)
            if not self._wanted(frame):
                # never ours: stop being told about this code, so libraries run untraced
                return _DISABLE
            parent = frame.f_back
            if (
                parent is None
                or parent.f_code is not self.root
                or threading.get_ident() != self.thread
                or code.co_name.startswith("<")
                or code.co_flags & _GENERATOR_FLAGS
            ):
                return None
            if self.count >= MAX_CHILD_SPANS:
                self.dropped += 1
                return None
            self.count += 1
            name = f"{frame.f_globals.get('__name__')}.{code.co_qualname}"
            span = telemetry._tracer.start_span(
                name,
                attributes={
                    "code.function": name,
                    **_parameter_attributes(_frame_arguments(frame)),
                },
            )
            token = _context.attach(_trace.set_span_in_context(span))
            self.open[id(frame)] = (span, token)
        except Exception:
            logger.debug("could not open a call span", exc_info=True)
        return None

    def _end(self, frame: FrameType, error: BaseException | None) -> None:
        entry = self.open.pop(id(frame), None)
        if entry is None:
            return
        span, token = entry
        _context.detach(token)
        if error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
        span.end()

    def returned(self, code: CodeType, offset: int, value: object) -> Any:
        try:
            frame = sys._getframe(1)
            if not self._wanted(frame):
                return _DISABLE
            self._end(frame, None)
        except Exception:
            logger.debug("could not close a call span", exc_info=True)
        return None

    def unwound(self, code: CodeType, offset: int, error: BaseException) -> None:
        try:
            if self.open:
                self._end(sys._getframe(1), error)
        except Exception:
            logger.debug("could not close a call span", exc_info=True)


# ids 3 and 4 are the ones sys.monitoring leaves unassigned (debugger, coverage, ...)
_TOOL_IDS = (4, 3)


@contextlib.contextmanager
def _child_spans(func: Callable[..., Any], span: Any) -> Iterator[None]:
    """Trace the direct calls of ``func`` while the block runs (Python 3.12+)."""
    target = inspect.unwrap(func)
    root = getattr(target, "__code__", None)
    # two checks: mypy only narrows on a lone version test
    if sys.version_info < (3, 12):
        yield
        return
    if root is None:
        yield
        return
    monitoring = sys.monitoring
    for tool in _TOOL_IDS:
        try:
            monitoring.use_tool_id(tool, "tradingo.call_tracing")
            break
        except ValueError:  # in use, e.g. by an enclosing traced call
            continue
    else:
        yield
        return
    calls = _DirectCalls(root, str(target.__module__).partition(".")[0])
    events = monitoring.events
    callbacks: dict[int, Callable[..., Any]] = {
        events.PY_START: calls.start,
        events.PY_RETURN: calls.returned,
        events.PY_UNWIND: calls.unwound,
    }
    try:
        for event, callback in callbacks.items():
            monitoring.register_callback(tool, event, callback)
        monitoring.restart_events()  # forget what an earlier call disabled
        monitoring.set_events(
            tool, events.PY_START | events.PY_RETURN | events.PY_UNWIND
        )
        yield
    finally:
        monitoring.set_events(tool, events.NO_EVENTS)
        for event in callbacks:
            monitoring.register_callback(tool, event, None)
        monitoring.free_tool_id(tool)
        if calls.dropped:
            span.set_attribute("tradingo.dropped_call_spans", calls.dropped)


def _traced_generator(
    func: Callable[..., Any], generator: Generator[Any, Any, Any], span: Any
) -> Generator[Any, Any, Any]:
    """Keep ``span`` current while the generator body runs, but not between its items."""
    try:
        while True:
            with _trace.use_span(span, end_on_exit=False):
                with _child_spans(func, span):
                    try:
                        item = next(generator)
                    except StopIteration as stop:
                        return stop.value
            yield item
    finally:
        generator.close()
        span.end()


def traced_call(func: Callable[..., Any], name: str) -> Callable[..., Any]:
    """Wrap ``func`` so that calls to it are traced as ``name``. See the module docstring."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tracer = telemetry._tracer
        if tracer is None or not _trace.get_current_span().is_recording():
            return func(*args, **kwargs)
        span = tracer.start_span(
            name,
            attributes={
                "code.function": name,
                **_parameter_attributes(_bound_arguments(func, args, kwargs)),
            },
        )
        if inspect.isgeneratorfunction(inspect.unwrap(func)):
            return _traced_generator(func, func(*args, **kwargs), span)
        with _trace.use_span(span, end_on_exit=True):
            with _child_spans(func, span):
                return func(*args, **kwargs)

    setattr(wrapper, telemetry.WRAPPED, func)
    return wrapper
