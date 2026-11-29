from __future__ import annotations

import copy
import functools
import inspect
import logging
import re
from collections import defaultdict
from collections.abc import Callable
from typing import (
    Any,
    Concatenate,
    DefaultDict,
    Literal,
    NamedTuple,
    ParamSpec,
    Protocol,
    TypeVar,
    overload,
)
from urllib.parse import parse_qsl, urlparse

import arcticdb as adb
import numpy as np
import pandas as pd
from arcticdb.exceptions import (
    MismatchingLibraryOptions,
    NoSuchVersionException,
    StreamDescriptorMismatch,
)
from arcticdb_ext.exceptions import InternalException

from tradingo import telemetry
from tradingo.resample import Resample, pop_resample

logger = logging.getLogger(__name__)


P = ParamSpec("P")
Q = ParamSpec("Q")
R = TypeVar("R", pd.DataFrame, tuple[pd.DataFrame, ...], None)

ROpt = TypeVar(
    "ROpt",
    pd.DataFrame,
    tuple[pd.DataFrame, ...],
    None,
)
ROptCov = TypeVar(
    "ROptCov",
    pd.DataFrame,
    tuple[pd.DataFrame, ...],
    None,
    covariant=True,
)
Ret = TypeVar(
    "Ret",
    pd.DataFrame,
    tuple[pd.DataFrame, ...],
    None,
    covariant=True,
)


def _add_params(function: Callable[P, ROpt], *args: str) -> None:
    origsig = inspect.signature(function)
    orig_params = list(origsig.parameters.values())
    for arg in args:
        if arg in origsig.parameters:
            continue
        else:
            orig_params.insert(
                0,
                inspect.Parameter(
                    arg,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ),
            )

    function.__signature__ = origsig.replace(parameters=orig_params)  # type: ignore


def _coerce_columns(
    data: pd.DataFrame,
    expected: list[str],
    symbol: str,
) -> pd.DataFrame:
    """Add missing / drop unexpected columns and reorder to match ``expected``."""
    present = set(data.columns)
    missing = [c for c in expected if c not in present]
    extra = [c for c in data.columns if c not in set(expected)]
    if missing:
        logger.warning("%s: adding missing columns %s (filled NaN)", symbol, missing)
    if extra:
        logger.warning("%s: dropping columns not in stored schema %s", symbol, extra)
    if list(data.columns) != expected and not (missing or extra):
        logger.warning("%s: reordering columns to match stored schema", symbol)
    return data.reindex(columns=expected)


_ARCTIC_TO_NUMPY = {
    "FLOAT64": "float64",
    "FLOAT32": "float32",
    "INT64": "int64",
    "INT32": "int32",
    "INT16": "int16",
    "INT8": "int8",
    "UINT64": "uint64",
    "UINT32": "uint32",
    "UINT16": "uint16",
    "UINT8": "uint8",
    "BOOL8": "bool",
    "NANOSECONDS_UTC64": "datetime64[ns]",
}


def _coerce_types(
    data: pd.DataFrame,
    expected: dict[str, str],
    symbol: str,
) -> pd.DataFrame:
    """Cast columns to the dtypes of the stored symbol.

    ``expected`` maps column name to the ArcticDB type name (e.g. ``FLOAT64``).
    Columns not in ``expected`` are left alone; string types are cast to ``str``.
    """
    data = data.copy(deep=False)
    for column, type_name in expected.items():
        if column not in data.columns:
            continue
        series = data[column]
        if type_name.startswith(("UTF", "ASCII")):
            if (
                series.dtype == object
                and series.map(lambda v: pd.isna(v) or isinstance(v, str)).all()
            ):
                continue
            logger.warning("%s: casting column %r to str", symbol, column)
            data[column] = series.map(lambda v: v if pd.isna(v) else str(v)).astype(
                object
            )
            continue
        target = _ARCTIC_TO_NUMPY.get(type_name)
        if target is None:
            continue
        if target == "datetime64[ns]" and isinstance(series.dtype, pd.DatetimeTZDtype):
            continue
        if series.dtype != np.dtype(target):
            logger.warning(
                "%s: casting column %r from %s to %s",
                symbol,
                column,
                series.dtype,
                target,
            )
            data[column] = series.astype(np.dtype(target), errors="ignore")
    return data


def _coerce_index(
    data: pd.DataFrame,
    expected_name: str | None,
    expect_datetime: bool,
    symbol: str,
) -> pd.DataFrame:
    """Coerce the index to a UTC DatetimeIndex with the expected name."""
    index = data.index
    if expect_datetime and not isinstance(index, pd.DatetimeIndex):
        logger.warning("%s: index is %s, casting to DatetimeIndex", symbol, type(index))
        index = pd.DatetimeIndex(index)
    if isinstance(index, pd.DatetimeIndex):
        if index.tz is None:
            logger.warning("%s: index is tz-naive, localizing to UTC", symbol)
            index = index.tz_localize("UTC")
        elif str(index.tz) != "UTC":
            logger.warning("%s: index tz is %s, converting to UTC", symbol, index.tz)
            index = index.tz_convert("UTC")
    if expected_name is not None and index.name != expected_name:
        logger.warning(
            "%s: index name %r != stored %r, renaming",
            symbol,
            index.name,
            expected_name,
        )
        index = index.rename(expected_name)
    if index is data.index:
        return data
    data = data.copy(deep=False)
    data.index = index
    return data


def _coerce_to_schema(
    lib: adb.library.Library,
    sym: str,
    data: pd.DataFrame,
    coerce_columns: bool,
    coerce_index: bool,
    coerce_types: bool = False,
) -> pd.DataFrame:
    """Coerce ``data`` to the schema of the existing symbol, where one exists."""
    description = None
    try:
        description = lib.get_description(sym)
    except NoSuchVersionException:
        pass

    if coerce_index:
        stored_index = (
            description.index[0] if description and description.index else None
        )
        data = _coerce_index(
            data,
            expected_name=stored_index.name if stored_index else None,
            expect_datetime=(
                stored_index is not None and "UTC64" in str(stored_index.dtype)
            )
            or isinstance(data.index, pd.DatetimeIndex),
            symbol=sym,
        )
    if coerce_columns and description is not None:
        data = _coerce_columns(data, [c.name for c in description.columns], sym)
    if coerce_types and description is not None:
        data = _coerce_types(
            data,
            {
                c.name: re.search(r"type=(\w+)", str(c.dtype)).group(1)  # type: ignore[union-attr]
                for c in description.columns
            },
            sym,
        )
    return data


_NULL_STRINGS = frozenset({"nan", "None"})


def _union_with_stored(
    lib: adb.library.Library, sym: str, data: pd.DataFrame
) -> pd.DataFrame:
    """Reindex ``data`` to the stored columns followed by its own new ones.

    Stored columns ``data`` doesn't have are null: ``None`` for string columns,
    NaN otherwise. A frame with new columns then mismatches the stored schema,
    and the migration keeps every column (see ``_conform_to``).
    """
    try:
        description = lib.get_description(sym)
    except NoSuchVersionException:
        return data
    stored = {c.name: str(c.dtype) for c in description.columns}
    missing = [c for c in stored if c not in data.columns]
    if not missing:
        return data
    logger.info("%s: filling stored columns absent from this write %s", sym, missing)
    data = data.reindex(
        columns=list(stored) + [c for c in data.columns if c not in stored]
    )
    for column in missing:
        if re.search(r"type=(UTF|ASCII)", stored[column]):
            data[column] = pd.Series(
                [None] * len(data.index), index=data.index, dtype=object
            )
    return data


def _conform_to(stored: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Reshape ``stored`` to the index name, columns and dtypes of ``data``.

    Missing columns are null, columns ``data`` doesn't have are dropped. Object
    columns hold ``str`` or ``None``; the strings ``"nan"`` / ``"None"`` (what
    ``astype(str)`` makes of a missing value) become ``None``. Other columns are
    cast numerically with unparseable values as NaN.
    """
    conformed = stored.reindex(columns=data.columns)
    if conformed.index.nlevels == 1 and data.index.nlevels == 1:
        # The index name is part of the schema: keep the published one, or an
        # update after the migration is rejected again.
        conformed.index = conformed.index.rename(data.index.name)
    for column in data.columns:
        dtype = data[column].dtype
        values = conformed[column]
        if pd.api.types.is_object_dtype(dtype):
            conformed[column] = pd.Series(
                [
                    None if v is None or pd.isna(v) or v in _NULL_STRINGS else str(v)
                    for v in values
                ],
                index=conformed.index,
                dtype=object,
            )
        else:
            conformed[column] = pd.to_numeric(values, errors="coerce").astype(dtype)
    return conformed


def _migrate_symbol(lib: adb.library.Library, sym: str, data: pd.DataFrame) -> None:
    """Rewrite the stored ``sym`` in the schema of ``data``.

    The previous version stays in the version history.
    """
    stored = lib.read(sym)
    dropped = [c for c in stored.data.columns if c not in data.columns]
    logger.warning(
        "%s: stored schema differs from the published frame, migrating %s rows"
        " (dropping columns %s). Mismatch: %s",
        sym,
        len(stored.data.index),
        dropped,
        getattr(lib._nvs, "last_mismatch_msg", None),
    )
    lib.write(
        sym,
        _conform_to(stored.data, data),
        metadata=stored.metadata,
        prune_previous_versions=False,
    )


class SymbolParseError(Exception):
    """raised when cant parse symbol"""


class Symbol(NamedTuple):
    library: str
    symbol: str
    kwargs: dict[str, Any]

    @classmethod
    def parse(
        cls,
        base: str,
        kwargs: dict[str, Any],
        symbol_prefix: str = "",
        symbol_postfix: str = "",
    ) -> Symbol:
        """
        Parse a symbol string and return a Symbol object.
        """

        string_kwargs = {k: str(v) for k, v in kwargs.items()}

        try:
            symbol = base.format(**string_kwargs)
            parsed_symbol = urlparse(symbol)
            try:
                lib, sym = parsed_symbol.path.split("/", maxsplit=1)
            except ValueError as ex:
                raise SymbolParseError(f"symbol {symbol} is invalid.") from ex
            kwargs = dict(parse_qsl(parsed_symbol.query))
            symbol_prefix = symbol_prefix.format(**string_kwargs)
            symbol_postfix = symbol_postfix.format(**string_kwargs)
        except KeyError as ex:
            raise SymbolParseError(
                f"Missing parameter: {ex.args[0]},"
                f" {symbol_prefix=}, {symbol_postfix=}, {base=}, {string_kwargs=}"
            )

        for key, value in kwargs.items():
            if key == "as_of":
                try:
                    kwargs[key] = int(value)
                except TypeError:
                    continue
            if key == "columns":
                kwargs[key] = list(kwargs[key].split(","))
            if key in ("metadata", "optional"):
                kwargs[key] = str(value).lower() in ("true", "1")

        return cls(lib, symbol_prefix + sym + symbol_postfix, kwargs)


class LibProvided(Protocol[P, Ret]):
    def __call__(
        self,
        arctic: adb.Arctic,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> Ret: ...


def lib_provider(
    **libs: str,
) -> Callable[
    [Callable[Concatenate[adb.Arctic, P], ROpt]],
    LibProvided[P, ROpt],
]:
    def decorator(
        func: Callable[Concatenate[adb.Arctic, P], ROpt],
    ) -> LibProvided[P, ROpt]:
        def wrapper(
            arctic: adb.Arctic,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> ROpt:
            libs_ = {
                k: arctic.get_library(
                    str(kwargs.get(k, v)),
                    create_if_missing=True,
                )
                for k, v in libs.items()
            }
            kwargs.update(libs_)
            return _envoke_symbology_function(
                func,
                arctic,
                *args,
                **kwargs,
            )

        functools.update_wrapper(
            wrapper,
            func,
            assigned=("__name__", "__qualname__", "__doc__", "__module__"),
            updated=(),
        )
        _add_params(wrapper, "arctic")
        return wrapper

    return decorator


class SymbolProvided(Protocol[P, ROptCov]):
    def __call__(
        self,
        arctic: adb.Arctic,
        raise_if_missing: bool = True,
        start_date: pd.Timestamp | None = None,
        end_date: pd.Timestamp | None = None,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> ROptCov: ...


def symbol_provider(
    symbol_prefix: str = "",
    symbol_postfix: str = "",
    no_date: bool = False,
    **symbols: str | list[str],
) -> Callable[[Callable[P, ROpt]], SymbolProvided[P, ROpt]]:
    def decorator(
        func: Callable[P, ROpt],
    ) -> SymbolProvided[P, ROpt]:
        def wrapper(
            arctic: adb.Arctic,
            raise_if_missing: bool = True,
            start_date: pd.Timestamp | None = None,
            end_date: pd.Timestamp | None = None,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> ROpt:
            orig_symbol_data: dict[str, Any] = {}
            requested_symbols = symbols.copy()

            for symbol in symbols:
                if symbol in kwargs and isinstance(
                    kwargs[symbol], (pd.DataFrame, pd.Series)
                ):
                    orig_symbol_data[symbol] = kwargs.pop(symbol)
                if symbol in kwargs and isinstance(kwargs[symbol], str):
                    assert isinstance(kwargs[symbol], str)
                    requested_symbols[symbol] = str(kwargs[symbol])
                if symbol in kwargs and kwargs[symbol] is None:
                    requested_symbols.pop(symbol)

            @overload
            def get_symbol_data(
                v: dict[str, str],
                with_no_date: bool = False,
            ) -> dict[str, pd.DataFrame]: ...

            @overload
            def get_symbol_data(
                v: str | list[str],
                with_no_date: bool = False,
            ) -> pd.DataFrame: ...

            def get_symbol_data(
                v: str | list[str] | dict[str, str],
                with_no_date: bool = False,
            ) -> pd.DataFrame | dict[str, Any] | None:
                if isinstance(v, dict):
                    return {
                        key: get_symbol_data(item, with_no_date=with_no_date)
                        for key, item in v.items()
                    }
                if isinstance(v, list):
                    multidata = pd.concat(
                        (
                            get_symbol_data(item, with_no_date=with_no_date)
                            for item in v
                        ),
                        axis=1,
                        keys=v,
                    )
                    columns = multidata.columns.get_level_values(1).drop_duplicates(
                        keep="first"
                    )
                    multidata = (
                        multidata.transpose().groupby(level=1).last().transpose()
                    )
                    return pd.DataFrame(multidata[columns])
                symbol = Symbol.parse(
                    v,
                    kwargs,
                    symbol_prefix=symbol_prefix,
                    symbol_postfix=symbol_postfix,
                )
                read_kwargs = dict(symbol.kwargs)
                return_metadata = bool(read_kwargs.pop("metadata", False))
                is_optional = bool(read_kwargs.pop("optional", False))
                resample = pop_resample(read_kwargs)
                date_range = (
                    None
                    if (with_no_date or return_metadata)
                    else (
                        pd.Timestamp(start_date) if start_date else None,
                        pd.Timestamp(end_date) if end_date else None,
                    )
                )
                try:
                    with telemetry.span(
                        "arcticdb.read",
                        **{
                            "db.system": "arcticdb",
                            "db.operation": "read",
                            "arcticdb.library": symbol.library,
                            "arcticdb.symbol": symbol.symbol,
                        },
                    ) as read_span:
                        lib = arctic.get_library(
                            symbol.library,
                            create_if_missing=True,
                        )
                        resampled_columns: list[str] | None = None
                        if resample is not None and not return_metadata:
                            read_kwargs, date_range, resampled_columns = (
                                _resample_read_args(
                                    lib,
                                    symbol.symbol,
                                    resample,
                                    read_kwargs,
                                    date_range,
                                )
                            )
                            telemetry.annotate(
                                read_span, **{"arcticdb.resample": resample.rule}
                            )
                        item = lib.read(
                            symbol.symbol,
                            date_range=date_range,
                            **read_kwargs,
                        )
                        telemetry.annotate(
                            read_span, **{"arcticdb.version": item.version}
                        )
                    if return_metadata:
                        return item.metadata  # type: ignore[no-any-return]
                    data = item.data
                    assert isinstance(data, pd.DataFrame)
                    if resampled_columns is not None:
                        # ArcticDB doesn't keep the aggregation's column order
                        data = data[resampled_columns]
                    if (
                        not with_no_date
                        and isinstance(data.index, pd.DatetimeIndex)
                        and not data.index.tz
                    ):
                        data.index = data.index.tz_localize("UTC")
                    return data
                except InternalException as ex:
                    if resample is not None and "pickled" in ex.args[0]:
                        raise ValueError(
                            f"{symbol.library}/{symbol.symbol} is pickled:"
                            f" resample={resample.rule} needs a dataframe symbol"
                        ) from ex
                    if (
                        "The data for this symbol is pickled" in ex.args[0]
                        or "Cannot apply date range filter to symbol" in ex.args[0]
                        or "on pickled data" in ex.args[0]
                    ):
                        return get_symbol_data(v, with_no_date=True)
                    raise ex
                except NoSuchVersionException as ex:
                    if not raise_if_missing or is_optional:
                        return None
                    raise ex

            symbols_data = {
                k: get_symbol_data(v, with_no_date=no_date) if v is not None else v
                for k, v in requested_symbols.items()
                if k not in orig_symbol_data
            }
            kwargs.update(symbols_data)
            kwargs.update(orig_symbol_data)

            logger.info("Providing %s symbols from %s", symbols_data.keys(), arctic)

            return _envoke_symbology_function(
                func,
                arctic,
                *args,
                start_date=start_date,
                end_date=end_date,
                **kwargs,
            )

        functools.update_wrapper(
            wrapper,
            func,
            assigned=("__name__", "__doc__", "__module__"),
            updated=(),
        )
        _add_params(wrapper, "arctic", "start_date", "end_date")

        return wrapper

    return decorator


def _resample_read_args(
    lib: adb.library.Library,
    symbol: str,
    resample: Resample,
    read_kwargs: dict[str, Any],
    date_range: tuple[pd.Timestamp | None, pd.Timestamp | None] | None,
) -> tuple[
    dict[str, Any],
    tuple[pd.Timestamp | None, pd.Timestamp | None] | None,
    list[str],
]:
    """Read kwargs, date range and output columns for an ArcticDB resample.

    ``columns`` can't be combined with a query builder, so it narrows the
    aggregation instead; without it the columns come from the description.
    """
    read_kwargs = dict(read_kwargs)
    columns = read_kwargs.pop("columns", None)
    if columns is None:
        description = lib.get_description(symbol, as_of=read_kwargs.get("as_of"))
        columns = [c.name for c in description.columns]
    if read_kwargs.get("query_builder") is not None:
        raise ValueError(f"{symbol}: resample can't be combined with query_builder")
    aggregations = resample.aggregations(list(columns), symbol)
    read_kwargs["query_builder"] = resample.query_builder(aggregations)
    if date_range is not None:
        date_range = resample.date_range(*date_range)
    return read_kwargs, date_range, list(aggregations)


def _envoke_symbology_function(
    function: Callable[..., ROpt],
    arctic: adb.Arctic | None,
    *args: object,
    **kwargs: object,
) -> ROpt:
    sig = inspect.signature(function)

    if "start_date" in sig.parameters:
        kwargs.setdefault("start_date", kwargs.get("start_date", None))
    else:
        kwargs.pop("start_date", None)
    if "end_date" in sig.parameters:
        kwargs.setdefault("end_date", kwargs.get("end_date", None))
    else:
        kwargs.pop("end_date", None)

    # Envelope behaviour params: only forward if explicitly declared
    for param in ("clean", "dry_run", "snapshot"):
        if param not in sig.parameters:
            kwargs.pop(param, None)

    if "arctic" in sig.parameters:
        kwargs.setdefault("arctic", arctic)
    else:
        kwargs.pop("arctic", None)

    return function(*args, **kwargs)


class PublishedFunction(Protocol[P, Ret]):
    def __call__(
        self,
        arctic: adb.Arctic | None = None,
        dry_run: bool = True,
        snapshot: str | None = None,
        clean: bool | None = None,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> pd.DataFrame | None: ...


def symbol_publisher(
    *symbols: str,
    symbol_prefix: str = "",
    symbol_postfix: str = "",
    astype: np.dtype[Any] | None | dict[str, np.dtype[Any]] = None,
    template: str | None = None,
    library_options: adb.LibraryOptions | None = None,
    write_pickle: bool = False,
    metadata: dict[str, Any] | None = None,
    coerce_columns: bool = False,
    coerce_index: bool = False,
    coerce_types: bool = False,
    migrate_schema: bool | Literal["union"] = False,
    dynamic_schema: bool | None = None,
) -> Callable[[Callable[P, R]], PublishedFunction[P, R]]:
    """Publish the frames ``func`` returns to ``symbols``.

    ``coerce_*`` bend the published frame to the stored schema. ``migrate_schema``
    goes the other way for functions with a fixed output schema: when an update
    is rejected because the stored schema differs, the stored history is
    rewritten in the published frame's schema (with a warning) and the update
    retried. ``migrate_schema="union"`` is for frames whose columns vary between
    writes (e.g. one per epic of a universe that changes): each write is widened
    to the stored columns, and new columns are added to the stored history, so
    no column is ever dropped and a read returns every column ever written.

    ``dynamic_schema`` creates missing libraries with ArcticDB dynamic schema
    (it overrides ``library_options.dynamic_schema``). ArcticDB fixes the option
    when a library is created, so an existing static library is left as it is
    (with a warning): migrate it to dynamic schema first.
    """

    if dynamic_schema is not None:
        library_options = copy.copy(library_options or adb.LibraryOptions())
        library_options.dynamic_schema = dynamic_schema
    warned_libraries: set[str] = set()

    def decorator(
        func: Callable[P, R],
    ) -> PublishedFunction[P, R]:
        def wrapper(
            arctic: adb.Arctic | None = None,
            dry_run: bool = True,
            snapshot: str | None = None,
            clean: bool | None = None,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> pd.DataFrame | None:
            if args:
                raise ValueError("Keyword only arguments.")
            out: tuple[pd.DataFrame, ...] | pd.DataFrame | None = (
                _envoke_symbology_function(
                    func,
                    arctic,
                    start_date=kwargs.pop("start_date", None),
                    end_date=kwargs.pop("end_date", None),
                    clean=clean,
                    dry_run=dry_run,
                    snapshot=snapshot,
                    **kwargs,
                )
            )

            # No-publish task (sentinel/check). The publisher is the task
            # envelope: it has consumed dry_run/snapshot/clean above so they
            # don't leak into the inner function. With nothing to write,
            # forward whatever the function returned (typically None).
            if not symbols and not template:
                return out  # type: ignore[return-value]

            assert arctic is not None, "arctic must be provided when publishing symbols"
            # Publishing implies the function produced data.
            assert out is not None

            logger.info("Publishing %s to %s", symbols or template, arctic)

            # A generator is published batch by batch: each item is what the
            # function would otherwise return, and is written before the next is
            # produced, so the whole output never has to be held in memory.
            batches = out if inspect.isgenerator(out) else (out,)

            libraries: DefaultDict[str, dict[str, int]] = defaultdict(dict)
            cleaned: set[tuple[str, str]] = set()
            dry_run_frames: dict[str, list[pd.DataFrame]] = defaultdict(list)

            for batch in batches:
                # Extract dynamic metadata from trailing dict in return tuple.
                dynamic_metadata: dict[str, Any] = {}
                if (
                    isinstance(batch, (tuple, list))
                    and batch
                    and isinstance(batch[-1], dict)
                ):
                    *_frames, dynamic_metadata = batch
                    batch = tuple(_frames)

                if not isinstance(batch, (tuple, list)):
                    batch = (batch,)

                write_metadata: dict[str, Any] | None = {
                    **(metadata or {}),
                    **dynamic_metadata,
                } or None

                if template:
                    if not batch:
                        continue
                    batch, symbols_ = tuple(zip(*batch))
                    formatted_symbols = tuple(template.format(*s) for s in symbols_)
                else:
                    formatted_symbols = symbols

                if dry_run:
                    for data, symbol in zip(batch, formatted_symbols, strict=True):
                        dry_run_frames[symbol].append(data)
                    continue

                for data, symbol in zip(batch, formatted_symbols, strict=True):
                    assert isinstance(data, pd.DataFrame), type(data)
                    if data.empty:
                        continue

                    if astype:
                        data = data.astype(
                            astype
                            if not isinstance(astype, dict)
                            else {k: v for k, v in astype.items() if k in data.columns}
                        )

                    parsed_symbol = Symbol.parse(
                        symbol,
                        kwargs,
                        symbol_prefix=symbol_prefix,
                        symbol_postfix=symbol_postfix,
                    )
                    logger.info(
                        "writing symbol=%s rows=%s",
                        parsed_symbol,
                        len(data.index),
                    )
                    lib_name, sym, params = parsed_symbol
                    try:
                        lib = arctic.get_library(
                            lib_name,
                            create_if_missing=True,
                            library_options=library_options,
                        )
                    except MismatchingLibraryOptions:
                        if dynamic_schema is None:
                            raise
                        # The option only applies when a library is created.
                        lib = arctic.get_library(lib_name)
                        if lib_name not in warned_libraries:
                            warned_libraries.add(lib_name)
                            logger.warning(
                                "dynamic_schema=%s requested for %s/%s but library"
                                " %s was created with %s; writing with the"
                                " library's options. Migrate the library first.",
                                dynamic_schema,
                                lib_name,
                                sym,
                                lib_name,
                                lib.options(),
                            )
                    if coerce_columns or coerce_index or coerce_types:
                        data = _coerce_to_schema(
                            lib, sym, data, coerce_columns, coerce_index, coerce_types
                        )
                    with telemetry.span(
                        "arcticdb.write",
                        **{
                            "db.system": "arcticdb",
                            "db.operation": "write",
                            "arcticdb.library": lib_name,
                            "arcticdb.symbol": sym,
                            "arcticdb.rows": len(data.index),
                        },
                    ):
                        if isinstance(data.index, pd.DatetimeIndex):
                            # Only before a symbol's first batch, so a later
                            # batch doesn't wipe the earlier ones.
                            if clean and (lib_name, sym) not in cleaned:
                                lib.delete(sym)
                                cleaned.add((lib_name, sym))
                            if migrate_schema == "union":
                                data = _union_with_stored(lib, sym, data)
                            update = functools.partial(
                                lib.update,
                                sym,
                                data,
                                upsert=True,
                                date_range=(data.index[0], data.index[-1]),
                                metadata=write_metadata,
                                **params,
                            )
                            try:
                                result = update()
                            except StreamDescriptorMismatch:
                                if not migrate_schema:
                                    raise
                                _migrate_symbol(lib, sym, data)
                                result = update()
                        elif write_pickle:
                            result = lib.write_pickle(
                                sym,
                                data,
                                metadata=write_metadata,
                                **params,
                            )

                        else:
                            result = lib.write(
                                sym,
                                data,
                                metadata=write_metadata,
                                **params,
                            )

                    libraries[lib.name][result.symbol] = result.version

            if not dry_run and snapshot:
                for lib_name, versions in libraries.items():
                    logging.info(
                        "Snapshotting %s for %s %s", lib_name, snapshot, versions
                    )
                    with telemetry.span(
                        "arcticdb.snapshot",
                        **{
                            "db.system": "arcticdb",
                            "db.operation": "snapshot",
                            "arcticdb.library": lib_name,
                            "arcticdb.snapshot": snapshot,
                        },
                    ):
                        lib = arctic.get_library(lib_name)
                        if snapshot in lib.list_snapshots():
                            lib.delete_snapshot(snapshot)
                        lib.snapshot(snapshot_name=snapshot, versions=versions)

            if dry_run:
                return pd.concat(
                    [
                        frames[0] if len(frames) == 1 else pd.concat(frames)
                        for frames in dry_run_frames.values()
                    ],
                    keys=list(dry_run_frames),
                    axis=1,
                )

            return None

        functools.update_wrapper(
            wrapper,
            func,
            assigned=("__name__", "__doc__", "__module__"),
            updated=(),
        )
        _add_params(wrapper, "arctic", "dry_run", "snapshot", "clean")  # type: ignore
        return wrapper

    return decorator
