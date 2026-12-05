from __future__ import annotations

import copy
import functools
import inspect
import logging
import re
import types
import typing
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
    cast,
    overload,
)
from urllib.parse import parse_qsl, urlparse

import arcticdb as adb
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
from arcticdb.exceptions import (
    MismatchingLibraryOptions,
    NoSuchVersionException,
    SchemaException,
    StreamDescriptorMismatch,
)

from tradingo import telemetry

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
            if isinstance(series.dtype, pd.StringDtype) or (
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

    Missing columns are null, columns ``data`` doesn't have are dropped. String
    columns (``object`` or pandas ``str``) hold ``str`` or a missing value; the
    strings ``"nan"`` / ``"None"`` (what ``astype(str)`` makes of a missing value)
    become missing. Other columns are cast numerically with unparseable values
    as NaN.
    """
    conformed = stored.reindex(columns=data.columns)
    if conformed.index.nlevels == 1 and data.index.nlevels == 1:
        # The index name is part of the schema: keep the published one, or an
        # update after the migration is rejected again.
        conformed.index = conformed.index.rename(data.index.name)
    for column in data.columns:
        dtype = data[column].dtype
        values = conformed[column]
        if pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.StringDtype):
            conformed[column] = pd.Series(
                [
                    None if v is None or pd.isna(v) or v in _NULL_STRINGS else str(v)
                    for v in values
                ],
                index=conformed.index,
                dtype=dtype,
            )
        else:
            conformed[column] = pd.to_numeric(values, errors="coerce").astype(dtype)
    return conformed


def _align_index_tz_to_stored(
    lib: adb.library.Library, sym: str, data: pd.DataFrame
) -> pd.DataFrame | None:
    """Give ``data`` the stored index's timezone.

    Under static schema ArcticDB 7 rejects an update whose index timezone
    differs from the stored one; 6.x accepted it and switched the whole stored
    index to the new timezone. The stored timezone wins here (a naive index is
    taken as UTC, as elsewhere in tradingo), so the values are the same and the
    stored schema doesn't change. Returns ``None`` when there is nothing to
    align.
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        return None
    try:
        stored = lib.read(sym, row_range=(0, 0), columns=[]).data.index
    except NoSuchVersionException:
        return None
    if not isinstance(stored, pd.DatetimeIndex) or str(stored.tz) == str(data.index.tz):
        return None
    logger.warning(
        "%s: index tz %s != stored %s, converting", sym, data.index.tz, stored.tz
    )
    index = data.index
    if index.tz is None:
        index = index.tz_localize("UTC")
    data = data.copy(deep=False)
    data.index = index.tz_convert(stored.tz)
    return data


def _migrate_symbol(
    lib: adb.library.Library,
    sym: str,
    data: pd.DataFrame,
    mismatch: str | None = None,
) -> None:
    """Rewrite the stored ``sym`` in the schema of ``data``.

    ``mismatch`` is ArcticDB's description of the difference (the rejected
    update's error message), for the log. It is optional because
    tradingo-sampler calls this without it. The previous version stays in the
    version history.
    """
    stored = lib.read(sym)
    dropped = [c for c in stored.data.columns if c not in data.columns]
    logger.warning(
        "%s: stored schema differs from the published frame, migrating %s rows"
        " (dropping columns %s). Mismatch: %s",
        sym,
        len(stored.data.index),
        dropped,
        mismatch,
    )
    lib.write(
        sym,
        _conform_to(stored.data, data),
        metadata=stored.metadata,
        prune_previous_versions=False,
    )


class SymbolParseError(Exception):
    """raised when cant parse symbol"""


def _parse_output_format(value: str) -> adb.OutputFormat:
    """``?output_format=POLARS`` (any case) -> ``arcticdb.OutputFormat.POLARS``."""
    try:
        return adb.OutputFormat[value.upper()]
    except KeyError:
        raise SymbolParseError(
            f"output_format={value!r} is invalid, expected one of"
            f" {[f.name for f in adb.OutputFormat]}"
        ) from None


_WRAPPED = telemetry.WRAPPED
"""Set on the decorators' wrappers to the function they wrap.

Not ``__wrapped__``: ``inspect.signature`` follows that, and the wrappers'
signatures (see ``_add_params``) must stay their own.
"""


def _innermost(func: Callable[..., Any]) -> Callable[..., Any]:
    """The task function under any symbol_publisher / provider wrappers."""
    while (inner := getattr(func, _WRAPPED, None)) is not None:
        func = inner
    return func


_FORMAT_BY_TYPE = {
    ("pandas", "DataFrame"): adb.OutputFormat.PANDAS,
    ("polars", "DataFrame"): adb.OutputFormat.POLARS,
    ("pyarrow", "Table"): adb.OutputFormat.PYARROW,
}
_FORMAT_BY_NAME = {
    f"{alias}.{name}": fmt
    for (module, name), fmt in _FORMAT_BY_TYPE.items()
    for alias in (module, {"pandas": "pd", "polars": "pl", "pyarrow": "pa"}[module])
}


def _annotation_format(annotation: object) -> adb.OutputFormat | None:
    """The output format a parameter's annotation asks for, if any.

    ``pl.DataFrame`` -> POLARS, ``pa.Table`` -> PYARROW, ``pd.DataFrame`` ->
    PANDAS, also inside ``X | None`` and ``dict[str, X]`` (dict inputs). A union
    of different frame types, or anything else, asks for nothing.
    """
    if isinstance(annotation, str):
        return _annotation_string_format(annotation)
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        formats = {_annotation_format(a) for a in args if a is not type(None)} - {None}
        return formats.pop() if len(formats) == 1 else None
    if origin is dict and len(args) == 2:
        return _annotation_format(args[1])
    if isinstance(annotation, type):
        key = (annotation.__module__.partition(".")[0], annotation.__name__)
        return _FORMAT_BY_TYPE.get(key)
    return None


def _annotation_string_format(text: str) -> adb.OutputFormat | None:
    """``_annotation_format`` for an annotation that couldn't be evaluated.

    Recognises the spellings ``pl.DataFrame`` / ``polars.DataFrame`` (etc.),
    optionally ``| None``, ``Optional[...]`` or ``dict[str, ...]``.
    """
    text = text.replace(" ", "")
    if match := re.fullmatch(r"(?:dict|Dict)\[str,(.+)\]", text):
        text = match.group(1)
    if match := re.fullmatch(r"Optional\[(.+)\]", text):
        text = match.group(1)
    formats = {_FORMAT_BY_NAME.get(part) for part in text.split("|") if part != "None"}
    formats.discard(None)
    return formats.pop() if len(formats) == 1 else None


def _parameter_formats(
    func: Callable[..., Any], names: typing.Iterable[str]
) -> dict[str, adb.OutputFormat]:
    """Output formats the task function's annotations ask for, by parameter."""
    inner = _innermost(func)
    try:
        hints: dict[str, object] = typing.get_type_hints(inner)
    except Exception:  # unresolvable forward references: read them as text
        hints = dict(getattr(inner, "__annotations__", {}))
    formats = {}
    for name in names:
        if name in hints and (fmt := _annotation_format(hints[name])) is not None:
            formats[name] = fmt
    return formats


def _is_frame(value: object) -> bool:
    """Whether ``value`` is data handed in directly rather than a symbol to read."""
    return isinstance(
        value,
        (
            pd.DataFrame,
            pd.Series,
            pl.DataFrame,
            pl.Series,
            pl.LazyFrame,
            pa.Table,
            pa.ChunkedArray,
        ),
    )


PolarsToPandasMode = Literal["zero_copy", "numpy_zero_copy", "copy"]


def polars_to_pandas(
    df: pl.DataFrame, mode: PolarsToPandasMode = "copy"
) -> pd.DataFrame:
    """Convert ``df`` to pandas, sharing column buffers where ``mode`` allows.

    - ``"copy"``: ``df.to_pandas()``. Every column is copied (pyarrow
      consolidates same-dtype columns into 2-D blocks).
    - ``"numpy_zero_copy"``: ``to_pandas(split_blocks=True)``. NumPy dtypes;
      numeric and datetime columns without nulls share polars' buffers.
      Columns with nulls are copied (ints with nulls become ``float64``, as with
      ``"copy"``), so the result equals the ``"copy"`` one.
    - ``"zero_copy"``: ``to_pandas(use_pyarrow_extension_array=True)``. Numeric
      columns (with or without nulls) and tz-aware datetimes share buffers, but
      dtypes are pyarrow extension types (``double[pyarrow]``, ...), which
      ArcticDB 7 refuses to write: use ``"numpy_zero_copy"`` to publish.

    Strings are copied in every mode (polars ``Utf8View`` -> ``large_string``).
    Shared columns are read-only views of ``df``, which is never modified:
    replacing a whole column (``frame[col] = ...``) or any operation returning
    a new frame works, but element-wise in-place assignment (``.loc``/``.iloc``
    setitem) raises ``ValueError`` under pandas 3.1 -- ``.copy()`` first.
    """
    if mode == "copy":
        return df.to_pandas()
    if mode == "numpy_zero_copy":
        return df.to_pandas(split_blocks=True)
    if mode == "zero_copy":
        return df.to_pandas(use_pyarrow_extension_array=True)
    raise ValueError(f"unknown polars_to_pandas mode: {mode!r}")


def _published_frame(data: Any) -> Any:
    """A returned ``polars.DataFrame`` as the pandas frame to publish.

    The inverse of a polars read: a leading date or datetime column becomes the
    index (unnamed if it is ``__index__``), and nulls become missing values.
    Anything else is returned as it is.

    The conversion is ``polars_to_pandas(..., "numpy_zero_copy")``: null-free
    numeric and datetime columns are published straight from polars' buffers.
    ArcticDB can't take the polars frame itself here: ``Library.update`` (used
    for every DatetimeIndex frame) has no Arrow ``index_column``, Arrow writes
    store null ints as 0, reject microsecond timestamps (polars' default), and
    name the index ``__index__``, which later pandas updates refuse.
    """
    if not isinstance(data, pl.DataFrame):
        return data
    frame = polars_to_pandas(data, "numpy_zero_copy")
    if not data.width or data.dtypes[0] not in (pl.Datetime, pl.Date):
        return frame
    name = data.columns[0]
    frame = frame.set_index(name)
    frame.index = pd.DatetimeIndex(frame.index).rename(
        None if name == "__index__" else name
    )
    return frame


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

        Query parameters are read arguments: ``as_of`` (version), ``columns``
        (comma separated), ``metadata`` / ``optional`` (flags) and
        ``output_format`` (``PANDAS``, ``POLARS`` or ``PYARROW``, any case,
        mapped to ``arcticdb.OutputFormat``; without it ``symbol_provider``
        reads the type the parameter is annotated with). Others pass through as
        strings.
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
            if key == "output_format":
                kwargs[key] = _parse_output_format(value)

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
        setattr(wrapper, _WRAPPED, func)
        return wrapper

    return decorator


class SymbolProvided(Protocol[P, ROptCov]):
    def __call__(
        self,
        arctic: adb.Arctic,
        raise_if_missing: bool = True,
        start_date: pd.Timestamp | str | None = None,
        end_date: pd.Timestamp | str | None = None,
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
        # Reads default to the type each parameter is annotated with; a
        # symbol's own ``?output_format=`` wins.
        default_formats = _parameter_formats(func, symbols)

        def wrapper(
            arctic: adb.Arctic,
            raise_if_missing: bool = True,
            start_date: pd.Timestamp | str | None = None,
            end_date: pd.Timestamp | str | None = None,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> ROpt:
            start_date = resolve_date(start_date, end_date)
            # The publisher inside doesn't get end_date, so resolve its offset here.
            if "publish_start" in kwargs:
                kwargs["publish_start"] = resolve_date(
                    cast(pd.Timestamp | str | None, kwargs["publish_start"]), end_date
                )
            orig_symbol_data: dict[str, Any] = {}
            requested_symbols = symbols.copy()

            for symbol in symbols:
                if symbol in kwargs and _is_frame(kwargs[symbol]):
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
                default_format: adb.OutputFormat | None = None,
            ) -> dict[str, pd.DataFrame]: ...

            @overload
            def get_symbol_data(
                v: str | list[str],
                with_no_date: bool = False,
                default_format: adb.OutputFormat | None = None,
            ) -> pd.DataFrame: ...

            def get_symbol_data(
                v: str | list[str] | dict[str, str],
                with_no_date: bool = False,
                default_format: adb.OutputFormat | None = None,
            ) -> pd.DataFrame | dict[str, Any] | None:
                if isinstance(v, dict):
                    return {
                        key: get_symbol_data(
                            item,
                            with_no_date=with_no_date,
                            default_format=default_format,
                        )
                        for key, item in v.items()
                    }
                if isinstance(v, list):
                    if default_format not in (None, adb.OutputFormat.PANDAS):
                        raise SymbolParseError(
                            f"{v}: a list of symbols is combined with pandas, so"
                            f" its parameter can't be annotated as"
                            f" {default_format.name}"  # type: ignore[union-attr]
                        )
                    parts = [
                        get_symbol_data(item, with_no_date=with_no_date) for item in v
                    ]
                    for item, part in zip(v, parts, strict=True):
                        if part is not None and not isinstance(part, pd.DataFrame):
                            raise SymbolParseError(
                                f"{item}: a list of symbols is combined with pandas,"
                                f" so output_format must be PANDAS, not"
                                f" {type(part).__module__}.{type(part).__name__}"
                            )
                    multidata = pd.concat(parts, axis=1, keys=v)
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
                if default_format is not None:
                    read_kwargs.setdefault("output_format", default_format)
                return_metadata = bool(read_kwargs.pop("metadata", False))
                is_optional = bool(read_kwargs.pop("optional", False))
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
                        item = arctic.get_library(
                            symbol.library,
                            create_if_missing=True,
                        ).read(
                            symbol.symbol,
                            date_range=(
                                None
                                if (with_no_date or return_metadata)
                                else (
                                    pd.Timestamp(start_date) if start_date else None,
                                    pd.Timestamp(end_date) if end_date else None,
                                )
                            ),
                            **read_kwargs,
                        )
                        telemetry.annotate(
                            read_span, **{"arcticdb.version": item.version}
                        )
                    if return_metadata:
                        return item.metadata  # type: ignore[no-any-return]
                    data = item.data
                    if read_kwargs.get("output_format", adb.OutputFormat.PANDAS) != (
                        adb.OutputFormat.PANDAS
                    ):
                        # polars.DataFrame / pyarrow.Table, as ArcticDB returns
                        # it: the index is the first column (``__index__`` when
                        # unnamed), with the stored timezone.
                        return data  # type: ignore[no-any-return]
                    assert isinstance(data, pd.DataFrame)
                    if (
                        not with_no_date
                        and isinstance(data.index, pd.DatetimeIndex)
                        and not data.index.tz
                    ):
                        data.index = data.index.tz_localize("UTC")
                    return data
                except SchemaException as ex:
                    # ArcticDB 7 raises SchemaException (6.x: InternalException)
                    # for a date_range read of pickled or non-timestamp data.
                    message = str(ex)
                    if not with_no_date and (
                        "The data for this symbol is pickled" in message
                        or "Cannot apply date range filter to symbol" in message
                        or "on pickled data" in message
                    ):
                        return get_symbol_data(
                            v, with_no_date=True, default_format=default_format
                        )
                    raise
                except NoSuchVersionException as ex:
                    if not raise_if_missing or is_optional:
                        return None
                    raise ex

            symbols_data = {
                k: (
                    get_symbol_data(
                        v, with_no_date=no_date, default_format=default_formats.get(k)
                    )
                    if v is not None
                    else v
                )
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
        setattr(wrapper, _WRAPPED, func)

        return wrapper

    return decorator


def resolve_date(
    value: pd.Timestamp | str | None, end_date: pd.Timestamp | str | None
) -> pd.Timestamp | str | None:
    """``value``, or for an offset such as ``"-800D"``, ``end_date`` plus it.

    Lets a config give ``start_date`` or ``publish_start`` relative to the
    run's ``end_date`` without date arithmetic in the template.
    """
    if not (isinstance(value, str) and value.strip().startswith("-")):
        return value
    if end_date is None:
        raise ValueError(f"{value!r} is relative to end_date, which isn't given")
    return pd.Timestamp(end_date) + pd.Timedelta(value.strip())


def _rows_from(data: pd.DataFrame, start: pd.Timestamp | str | None) -> pd.DataFrame:
    """The rows of a datetime-indexed ``data`` at or after ``start`` (all rows if None)."""
    if start is None or not isinstance(data.index, pd.DatetimeIndex):
        return data
    cutoff = pd.Timestamp(start)
    if data.index.tz is None and cutoff.tz is not None:
        cutoff = cutoff.tz_convert("UTC").tz_localize(None)
    elif data.index.tz is not None and cutoff.tz is None:
        cutoff = cutoff.tz_localize("UTC")
    return data.loc[data.index >= cutoff]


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

    Frames are pandas or polars. A polars frame is converted before anything
    else (without copying null-free numeric/datetime columns, see
    ``polars_to_pandas``): its leading date or datetime column, if any, becomes
    the index.

    ``coerce_*`` bend the published frame to the stored schema. ``migrate_schema``
    goes the other way for functions with a fixed output schema: when an update
    is rejected because the stored schema differs, the stored history is
    rewritten in the published frame's schema (with a warning) and the update
    retried. ``migrate_schema="union"`` is for frames whose columns vary between
    writes (e.g. one per epic of a universe that changes): each write is widened
    to the stored columns, and new columns are added to the stored history, so
    no column is ever dropped and a read returns every column ever written.

    ``publish_start`` (a call argument, like ``start_date``) drops the rows of
    datetime-indexed frames before it, so only those rows are written. Both
    take an offset before ``end_date`` too, e.g. ``"-7D"`` (:func:`resolve_date`). With
    ``start_date`` earlier than it, the function can warm up on data it doesn't
    publish: the update range starts at the first kept row, so the stored rows
    before ``publish_start`` keep the values of the runs that published them.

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
            end_date = cast(pd.Timestamp | str | None, kwargs.pop("end_date", None))
            start_date = resolve_date(
                cast(pd.Timestamp | str | None, kwargs.pop("start_date", None)),
                end_date,
            )
            publish_start = resolve_date(
                cast(pd.Timestamp | str | None, kwargs.pop("publish_start", None)),
                end_date,
            )
            out: tuple[pd.DataFrame, ...] | pd.DataFrame | None = (
                _envoke_symbology_function(
                    func,
                    arctic,
                    start_date=start_date,
                    end_date=end_date,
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

                batch = tuple(
                    _rows_from(_published_frame(data), publish_start) for data in batch
                )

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

                            def update(frame: pd.DataFrame) -> adb.VersionedItem:
                                return lib.update(
                                    sym,
                                    frame,
                                    upsert=True,
                                    date_range=(frame.index[0], frame.index[-1]),
                                    metadata=write_metadata,
                                    **params,
                                )

                            try:
                                try:
                                    result = update(data)
                                except StreamDescriptorMismatch:
                                    aligned = _align_index_tz_to_stored(lib, sym, data)
                                    if aligned is None:
                                        raise
                                    data = aligned
                                    result = update(data)
                            except StreamDescriptorMismatch as ex:
                                if not migrate_schema:
                                    raise
                                _migrate_symbol(lib, sym, data, str(ex))
                                result = update(data)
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
        setattr(wrapper, _WRAPPED, func)
        return wrapper

    return decorator
