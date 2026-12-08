"""IG data accessors"""

import logging
from typing import Any, Generator, Hashable, TypeVar, cast

import arcticdb as adb
import dateutil.tz
import numpy as np
import pandas as pd
from arcticdb.version_store.library import Library
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    stop_before_delay,
    wait_exponential,
    wait_random_exponential,
)

from tradingo import symbols
from tradingo.ig_rest import ApiExceededException, IGService
from tradingo.settings import DEFAULT_IG_PROFILE, IGTradingConfig

logger = logging.getLogger(__name__)


COLUMNS = pd.MultiIndex.from_tuples(
    (
        ("bid", "Open"),
        ("bid", "High"),
        ("bid", "Low"),
        ("bid", "Close"),
        ("ask", "Open"),
        ("ask", "High"),
        ("ask", "Low"),
        ("ask", "Close"),
    ),
)


def get_ig_service(
    username: str | None = None,
    password: str | None = None,
    api_key: str | None = None,
    acc_type: str | None = None,
    acc_number: str | None = None,
    use_rate_limiter: bool = False,
    profile: str = DEFAULT_IG_PROFILE,
    max_retry_time: float = 90.0,
    max_wait: float = 20.0,
    max_attempts: int = 12,
) -> IGService:
    """Logged-in IG session.

    :param profile: credential set, see ``IGTradingConfig.for_profile``: ``demo``
        (``IG_SERVICE_*``, the default), ``prod`` (``IG_PROD_*``), or one account of
        either login, e.g. ``cfd_prod``. Explicit ``username`` etc. override the
        profile's values.
    :param acc_number: account to use, overriding the profile's. The session is
        then a v3 (OAuth) login, which sends the account with every request
        (``IG-ACCOUNT-ID``), and a login IG refuses raises. With neither set, it is
        a v2 login on the login's default account.

    Why not a v2 login and ``PUT /session``: IG keeps one active account per
    *login* for v2 sessions. Switching one session's account invalidates the
    account token of every other v2 session of the login on another account, so
    they fail with ``error.security.account-token-invalid`` (seen when the
    sampler ran cfd_prod and spreadbet_prod sessions side by side). v3 sessions
    each act on their own account and leave the login's account alone. trading_ig
    refreshes a v3 token before a request once it has expired.
    :param use_rate_limiter: trading_ig's in-process token bucket. Its setup sleeps
        60/allowance (~2.1s) on login, then a further ~2.1s before every request after
        the first. It is per process, so it never throttled parallel DAG tasks against
        each other. Off by default: DAG tasks make a handful of requests each and the
        retryer below backs off on ``ApiExceededException``. Turn it on for bulk loops
        that make many requests from one process.
    :param max_retry_time: seconds a request (login included) keeps retrying on
        ``ApiExceededException``; no retry is started that would end after it, and
        the ``ApiExceededException`` itself is then raised. IG's allowances are a
        rolling minute, so this must outlast 60s: a shorter budget gives up while
        the window is still full and turns a rate limit into a failed task.
    :param max_wait: cap in seconds on one backoff.
    :param max_attempts: hard bound on tries, a backstop to ``max_retry_time``.

    Backoff is exponential with "equal jitter": half of ``min(max_wait, 2**n)`` is
    fixed, the other half random. The fixed half keeps the retries from spending
    the allowance they are waiting for (a near-zero full-jitter wait is one more
    rejected request inside the same window), the random half stops parallel tasks
    that hit the allowance together from retrying in lockstep. With the defaults
    the waits are 1-2, 2-4, 4-8, 8-16, then 10-20s, so a request is tried 7-12
    times over at most 90s.
    """
    config = IGTradingConfig.for_profile(profile)
    acc_number = acc_number or config.acc_number

    retryer = Retrying(
        wait=wait_exponential(multiplier=1, max=max_wait / 2)
        + wait_random_exponential(multiplier=1, max=max_wait / 2),
        stop=stop_before_delay(max_retry_time) | stop_after_attempt(max_attempts),
        retry=retry_if_exception_type(ApiExceededException),
        before_sleep=lambda state: logger.warning(
            "IG API allowance exceeded (profile=%s, attempt %s, %.0fs/%.0fs),"
            " retrying in %.1fs",
            profile,
            state.attempt_number,
            state.seconds_since_start or 0.0,
            max_retry_time,
            state.next_action.sleep if state.next_action else 0.0,
        ),
        reraise=True,
    )

    service = IGService(
        username=username or config.username,
        password=password or config.password,
        api_key=api_key or config.api_key,
        acc_type=acc_type or config.acc_type,
        acc_number=acc_number,
        use_rate_limiter=use_rate_limiter,
        retryer=retryer,
    )

    try:
        service.create_session(version="3" if acc_number else "2")
    except Exception:
        service.session.close()
        raise
    return service


def sample_instrument(
    epic: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    interval: str,
    wait: int = 0,
    service: IGService | None = None,
    ig_profile: str = DEFAULT_IG_PROFILE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    service = service or get_ig_service(profile=ig_profile)
    try:
        result = (
            service.fetch_historical_prices_by_epic(
                epic,
                end_date=pd.Timestamp(end_date)
                .tz_convert(dateutil.tz.tzlocal())
                .tz_localize(None)
                .isoformat(),
                start_date=(pd.Timestamp(start_date) + pd.Timedelta(seconds=1))
                .tz_convert(dateutil.tz.tzlocal())
                .tz_localize(None)
                .isoformat(),
                resolution=interval,
                wait=wait,
            )["prices"]
            .tz_localize(dateutil.tz.tzlocal())
            .tz_convert("utc")
        )
    except Exception as ex:
        if ex.args and (
            ex.args[0] == "Historical price data not found"
            or ex.args[0] == "error.price-history.io-error"
        ):
            logger.warning("Historical price data not found %s", epic)
            result = pd.DataFrame(
                np.nan,
                columns=COLUMNS,
                index=pd.DatetimeIndex([], name="DateTime", tz="utc"),
            )
            # raise SkipException after return
        else:
            raise ex
    finally:
        # TODO: need to make this session management RAII
        service.session.close()

    return (
        pd.DataFrame(result["bid"]),
        pd.DataFrame(result["ask"]),
    )


T = TypeVar("T")


def batch(iterable: list[T], n: int = 1) -> Generator[list[T], None, None]:
    length = len(iterable)
    for ndx in range(0, length, n):
        yield iterable[ndx : min(ndx + n, length)]


UniversePanels = tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]
"""bid, ask and mid panels, each open, high, low, close."""


@symbols.lib_provider(pricelib="{raw_price_lib}")  # pyright: ignore
def create_universe(
    pricelib: Library,
    instruments: pd.DataFrame,
    end_date: pd.Timestamp,
    start_date: pd.Timestamp,
    permit_missing: bool = False,
) -> UniversePanels:
    """Create wide format price data tables for instruments.

    Params:
        pricelib: the library.
        instruments: the dataframe of instruments.
        end_date: the end date.
        start_date: the start date.
    """
    return build_universe(
        pricelib, instruments, start_date, end_date, permit_missing=permit_missing
    )


def build_universe(
    pricelib: Library,
    instruments: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    permit_missing: bool = False,
) -> UniversePanels:
    """``create_universe`` without the library provider: reads ``[start_date, end_date]``."""
    start_date = pd.Timestamp(start_date)
    end_date = pd.Timestamp(end_date)

    symbols_to_read = [(f"{s}.ask", f"{s}.bid") for s in instruments.index.to_list()]

    data = pricelib.read_batch(
        [
            adb.ReadRequest(s, date_range=(start_date, end_date))
            for li in symbols_to_read
            for s in li
        ]
    )
    assert isinstance(data, list)

    data_ = batch(data, n=2)

    def get_data(
        data_pair: list[adb.VersionedItem | adb.DataError],
    ) -> pd.DataFrame:
        bid, ask = data_pair
        if isinstance(bid, adb.DataError) or isinstance(ask, adb.DataError):
            if not permit_missing:
                raise ValueError(f"Missing data {bid=}, {ask=}")
            return pd.DataFrame(
                data=[],
                index=pd.DatetimeIndex([], name="timestamp", tz="utc"),
                columns=COLUMNS,
            )
        return pd.concat(
            (
                cast(pd.DataFrame, bid.data),
                cast(pd.DataFrame, ask.data),
            ),
            axis=1,
            keys=(
                bid.symbol.rsplit(".", maxsplit=1)[-1],
                ask.symbol.rsplit(".", maxsplit=1)[-1],
            ),
        )

    result = pd.concat(
        ((get_data(symbol) for symbol in data_)),
        axis=1,
        keys=instruments.index.to_list(),
    ).reorder_levels([1, 2, 0], axis=1)
    # pd.concat keeps an index name only if every frame shares it, so a missing
    # member's placeholder would leave the panel unnamed and its stored schema
    # would depend on which members were present. Use the members' own name.
    names = {
        item.data.index.name for item in data if not isinstance(item, adb.DataError)
    }
    if len(names) == 1:
        result.index.name = names.pop()
    return (
        pd.DataFrame(result["bid"]["Open"]),
        pd.DataFrame(result["bid"]["High"]),
        pd.DataFrame(result["bid"]["Low"]),
        pd.DataFrame(result["bid"]["Close"]),
        pd.DataFrame(result["ask"]["Open"]),
        pd.DataFrame(result["ask"]["High"]),
        pd.DataFrame(result["ask"]["Low"]),
        pd.DataFrame(result["ask"]["Close"]),
        pd.DataFrame((result["ask"]["Open"] + result["bid"]["Open"]) / 2),
        pd.DataFrame((result["ask"]["High"] + result["bid"]["High"]) / 2),
        pd.DataFrame((result["ask"]["Low"] + result["bid"]["Low"]) / 2),
        pd.DataFrame((result["ask"]["Close"] + result["bid"]["Close"]) / 2),
    )


def get_activity_history(
    from_date: pd.Timestamp,
    to_date: pd.Timestamp,
    svc: IGService | None = None,
    ig_profile: str = DEFAULT_IG_PROFILE,
) -> tuple[tuple[pd.DataFrame, tuple[Hashable]], ...]:
    """
    get activtiy history and return dataframe per asset
    """

    svc = svc or get_ig_service(profile=ig_profile)

    act = svc.fetch_account_activity_by_date(
        from_date=pd.Timestamp(from_date),
        to_date=pd.Timestamp(to_date),
    )
    svc.session.close()
    act["DateTime"] = (
        pd.to_datetime(act["date"] + " " + act["time"])
        .dt.tz_localize(dateutil.tz.tzlocal())
        .dt.tz_convert("utc")
    )

    return tuple(
        (
            data.set_index("DateTime")
            .sort_index()
            .drop(["date", "time", "period", "epic", "marketName"], axis=1)
            .replace("-", np.nan)
            .astype(
                {
                    "size": float,
                    "stop": float,
                    "limit": float,
                },
                errors="ignore",
            ),
            (epic,),
        )
        for epic, data in iter(act.groupby("epic"))
    )


# ---------------------------------------------------------------------------
# Deal sampling -> live positions
# ---------------------------------------------------------------------------

# IG interprets activity query bounds in the account's local time, but returns
# activity ``date`` fields in UTC (verified against Airflow task timings in BST).
IG_QUERY_TIMEZONE = "Europe/London"
ACTIVITY_PAGE_SIZE = 500
POSITION_ACTIONS = frozenset(
    {"POSITION_OPENED", "POSITION_CLOSED", "POSITION_PARTIALLY_CLOSED"}
)

DEAL_STR_COLUMNS = (
    "epic",
    "dealId",
    "dealReference",
    "status",
    "type",
    "channel",
    "description",
    "direction",
    "actions",
    "affected_deals",
    "currency",
    "market_name",
)
DEAL_FLOAT_COLUMNS = (
    "size",
    "level",
    "stop_level",
    "limit_level",
    "position_change",
)


def _utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _ig_query_time(ts: pd.Timestamp) -> pd.Timestamp:
    return _utc(ts).tz_convert(IG_QUERY_TIMEZONE).tz_localize(None)


def _fetch_activities(
    svc: IGService,
    start: pd.Timestamp,
    end: pd.Timestamp,
    min_chunk: pd.Timedelta = pd.Timedelta("1min"),
) -> list[dict[str, Any]]:
    """Raw v3 activity records in ``[start, end]``.

    ``IGService.fetch_account_activity`` mis-parses IG's ``next`` page link
    (``+01:00`` decodes to a space -> HTTP 400), so a window that needs more
    than one page is bisected until each half fits in a single page.
    """
    previous = svc.return_dataframe
    svc.return_dataframe = False
    try:
        data = svc.fetch_account_activity(
            from_date=_ig_query_time(start).to_pydatetime(),
            to_date=_ig_query_time(end).to_pydatetime(),
            detailed=True,
            page_size=ACTIVITY_PAGE_SIZE,
        )
        activities = list(data["activities"])
        if len(activities) >= ACTIVITY_PAGE_SIZE:
            raise OverflowError("activity page full")
        return activities
    except Exception:
        if end - start <= min_chunk:
            raise
        mid = start + (end - start) / 2
        logger.info("Bisecting activity window %s -> %s", start, end)
        return _fetch_activities(svc, start, mid, min_chunk) + _fetch_activities(
            svc, mid, end, min_chunk
        )
    finally:
        svc.return_dataframe = previous


def _empty_deals() -> pd.DataFrame:
    return pd.DataFrame(
        {
            **{c: pd.Series(dtype=str) for c in DEAL_STR_COLUMNS},
            **{c: pd.Series(dtype=float) for c in DEAL_FLOAT_COLUMNS},
        },
        index=pd.DatetimeIndex([], name="DateTime", tz="UTC"),
    )


def activities_to_deals(activities: list[dict[str, Any]]) -> pd.DataFrame:
    """Normalise IG v3 activity records into a fixed-schema deal log.

    ``position_change`` is the signed size for accepted deals that opened or
    closed position units, and 0 for rejections and stop/limit amendments.
    """
    if not activities:
        return _empty_deals()

    rows = []
    for act in activities:
        details = act.get("details") or {}
        actions = details.get("actions") or []
        action_types = [str(a.get("actionType", "")) for a in actions]
        affected = [str(a.get("affectedDealId", "")) for a in actions]
        size = details.get("size")
        direction = details.get("direction") or ""
        moves = (
            act.get("status") == "ACCEPTED"
            and act.get("type") == "POSITION"
            and bool(POSITION_ACTIONS.intersection(action_types))
        )
        sign = {"BUY": 1.0, "SELL": -1.0}.get(direction, 0.0)
        rows.append(
            {
                "DateTime": act.get("date"),
                "epic": act.get("epic") or "",
                "dealId": act.get("dealId") or "",
                "dealReference": details.get("dealReference") or "",
                "status": act.get("status") or "",
                "type": act.get("type") or "",
                "channel": act.get("channel") or "",
                "description": act.get("description") or "",
                "direction": direction,
                "actions": ",".join(action_types),
                "affected_deals": ",".join(affected),
                "currency": details.get("currency") or "",
                "market_name": details.get("marketName") or "",
                "size": size,
                "level": details.get("level"),
                "stop_level": details.get("stopLevel"),
                "limit_level": details.get("limitLevel"),
                "position_change": (
                    sign * float(size) if moves and size is not None else 0.0
                ),
            }
        )

    deals = pd.DataFrame(rows).drop_duplicates(subset="dealId", keep="first")
    deals.index = pd.DatetimeIndex(
        pd.to_datetime(deals.pop("DateTime"), utc=True), name="DateTime"
    )
    for col in DEAL_STR_COLUMNS:
        deals[col] = deals[col].astype(str)
    for col in DEAL_FLOAT_COLUMNS:
        deals[col] = pd.to_numeric(deals[col], errors="coerce").astype(float)
    columns = list(DEAL_STR_COLUMNS + DEAL_FLOAT_COLUMNS)
    return deals.sort_index(kind="stable")[columns]


def open_positions_snapshot(
    svc: IGService, epics: list[str]
) -> tuple[pd.Series, pd.Series]:
    """Net signed position and size-weighted average open level per epic."""
    raw = svc.fetch_open_positions()
    net = pd.Series(0.0, index=epics, dtype=float)
    avg = pd.Series(np.nan, index=epics, dtype=float)
    if raw is None or len(raw) == 0 or "epic" not in raw.columns:
        return net, avg

    raw = raw[raw["epic"].isin(epics)].copy()
    if raw.empty:
        # Open positions exist, but none in this universe.
        return net, avg
    raw["size"] = raw["size"].astype(float)
    raw["level"] = raw["level"].astype(float)
    # Cast: pandas 3 keeps ``str`` dtype when mapping an empty string column.
    sign = raw["direction"].map({"BUY": 1.0, "SELL": -1.0}).astype(float)
    raw["signed"] = sign * raw["size"]
    net = net.add(raw.groupby("epic")["signed"].sum(), fill_value=0.0)

    for epic, group in raw.groupby("epic"):
        side = np.sign(net.get(epic, 0.0))
        same_side = group[np.sign(group["signed"]) == side]
        if side and same_side["size"].sum():
            avg[epic] = float(
                (same_side["level"] * same_side["size"]).sum() / same_side["size"].sum()
            )
    return net.reindex(epics), avg.reindex(epics)


def deals_to_positions(
    deals: pd.DataFrame,
    final_position: pd.Series,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Rebuild a wide position history anchored to a known final position.

    ``position(t) = final_position - sum(position_change of deals after t)``,
    so only deals between ``start_date`` and the moment ``final_position`` was
    observed are needed. Rows are emitted at ``start_date``, at every deal in
    ``[start_date, end_date]`` and at ``end_date``.
    """
    epics = list(final_position.index)
    moves = deals.loc[deals["position_change"] != 0, ["epic", "position_change"]]
    moves = moves[moves["epic"].isin(epics)]
    if moves.empty:
        wide = pd.DataFrame(
            columns=epics, index=pd.DatetimeIndex([], tz="UTC"), dtype=float
        )
    else:
        wide = (
            moves.reset_index()
            .pivot_table(
                index="DateTime",
                columns="epic",
                values="position_change",
                aggfunc="sum",
            )
            .reindex(columns=epics)
            .fillna(0.0)
        )

    def position_at(ts: pd.Timestamp) -> pd.Series:
        return final_position - wide[wide.index > ts].sum()

    start = _utc(start_date)
    end = _utc(end_date)
    # Position just after each deal = final minus everything strictly later.
    after = wide.iloc[::-1].cumsum().iloc[::-1] - wide
    at_deals = (final_position - after)[(wide.index >= start) & (wide.index <= end)]

    out = pd.concat(
        [
            position_at(start).to_frame(start).T,
            at_deals,
            position_at(end).to_frame(end).T,
        ]
    )
    out.index = pd.DatetimeIndex(out.index, name="DateTime")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out[epics].astype(float).round(8)


def sample_ig_positions(
    instruments: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    service: IGService | None = None,
    live_extension: str = "1h",
    ig_profile: str = DEFAULT_IG_PROFILE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """DAG node: sample IG deals and aggregate them into live position symbols.

    Columns are fixed to ``instruments.index`` so the outputs line up with the
    backtest/portfolio symbols for the same universe. They change when the
    universe does: publish with ``migrate_schema: union`` to keep the history
    of epics that left it.
    Note the IG account is shared: an epic traded by two strategies shows the
    account-level net position in both universes.

    For live runs (``end_date`` within ``live_extension`` of now) the window is
    extended to now, so deals placed by this run's trade task show up
    immediately; the next run's window overwrites that tail. Backfills
    (older ``end_date``) are never extended, so they cannot clobber history
    written after them.

    :returns: ``(deals, position, avg_open_price)``

        * deals: long-format deal log (accepted and rejected) in the window.
        * position: wide signed net position per epic (step function).
        * avg_open_price: one-row wide frame at sample time.
    """
    own_service = service is None
    svc = service or get_ig_service(profile=ig_profile)
    epics = [str(e) for e in instruments.index]
    start = _utc(start_date)
    end = _utc(end_date)

    try:
        now = pd.Timestamp.now("UTC")
        final_position, avg_price = open_positions_snapshot(svc, epics)
        all_deals = activities_to_deals(_fetch_activities(svc, start, max(now, end)))
    finally:
        if own_service:
            svc.session.close()

    if live_extension and end < now <= end + pd.Timedelta(live_extension):
        end = now

    deals = all_deals[all_deals["epic"].isin(epics)]
    position = deals_to_positions(deals, final_position, start, end)
    window_deals = deals[(deals.index >= start) & (deals.index <= end)]

    avg_open_price = avg_price.to_frame(now).T.astype(float)
    avg_open_price.index = pd.DatetimeIndex(avg_open_price.index, name="DateTime")

    logger.info(
        "Sampled %s deals (%s position-changing) for %s epics; net=%s",
        len(window_deals),
        int((window_deals["position_change"] != 0).sum()),
        len(epics),
        final_position[final_position != 0].to_dict(),
    )
    return window_deals, position, avg_open_price


ACCOUNT_COLUMNS = ("balance", "available", "deposit", "profitLoss")


def sample_ig_account(
    service: IGService | None = None,
    ig_profile: str = DEFAULT_IG_PROFILE,
) -> pd.DataFrame:
    """DAG node: one-row snapshot of the IG account's funds at sample time.

    Columns are ``balance`` (cash), ``available`` (free to trade), ``deposit``
    (margin in use) and ``profitLoss`` (open-position P&L as reported by IG).
    The account is the one the session is logged in to, falling back to the
    preferred account.
    """
    own_service = service is None
    svc = service or get_ig_service(profile=ig_profile)
    try:
        now = pd.Timestamp.now("UTC")
        accounts = svc.fetch_accounts()
        acc_number = getattr(svc, "ACC_NUMBER", None)
    finally:
        if own_service:
            svc.session.close()

    row = pd.Series(np.nan, index=list(ACCOUNT_COLUMNS), dtype=float)
    if accounts is not None and len(accounts) and "balance" in accounts.columns:
        chosen = accounts[accounts["accountId"] == acc_number]
        if chosen.empty and "preferred" in accounts.columns:
            chosen = accounts[accounts["preferred"].astype(bool)]
        if chosen.empty:
            chosen = accounts
        first = chosen.iloc[0]
        for col in ACCOUNT_COLUMNS:
            row[col] = pd.to_numeric(first.get(col), errors="coerce")

    out = row.to_frame(now).T.astype(float)
    out.index = pd.DatetimeIndex(out.index, name="DateTime")
    logger.info("Sampled IG account funds: %s", row.to_dict())
    return out
