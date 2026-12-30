"""Smoke tests for config templates shipped with tradingo.

Verifies each template in tradingo/templates/ renders without error and
produces a valid task graph when the documented template variables are provided.
"""

import pathlib
from typing import Any

import pytest

import tradingo
from tradingo import config
from tradingo.dag import collect_task_configs

TEMPLATES_DIR = pathlib.Path(tradingo.__file__).parent / "templates"

_DATES = {
    "data_interval_start": "2025-01-01T00:00:00+00:00",
    "data_interval_end": "2025-01-02T00:00:00+00:00",
}

TEMPLATE_CASES = [
    pytest.param(
        "instruments/ig-trading.yaml",
        {
            **_DATES,
            "universe_name": "test-universe",
            "epics": ["EPIC1", "EPIC2"],
            "raw_prices_lib": "prices_test",
            "interval": "15min",
            "samplingFunction": "tradingo.sampling.ig.sample_instrument",
            "TP_INCLUDE_INSTRUMENTS": True,
        },
        id="ig-trading",
    ),
    pytest.param(
        "instruments/yfinance.yaml",
        {
            **_DATES,
            "universe_name": "test-universe",
            "tickers": ["AAPL", "MSFT"],
            "raw_prices_lib": "prices_yf",
            "interval": "1d",
            "index_col": "",
            "currency": None,
            "fx_universe_name": None,
            "TP_INCLUDE_INSTRUMENTS": True,
        },
        id="yfinance",
    ),
    pytest.param(
        "instruments/dukascopy.yaml",
        {
            **_DATES,
            "universe_name": "test-universe",
            "epics": ["EURUSD", "GBPUSD"],
            "raw_prices_lib": "prices_dukascopy",
            "interval": "15min",
            "samplingFunction": "tradingo.sampling.dukascopy.sample_instrument",
            "permit_missing": False,
            "TP_INCLUDE_INSTRUMENTS": True,
        },
        id="dukascopy",
    ),
    pytest.param(
        "instruments/dukascopy.yaml",
        {
            **_DATES,
            "universe_name": "test-universe",
            "epics": ["EUR/USD", "E_SandP-500"],
            "raw_prices_lib": "prices_dukascopy_1min",
            "interval": "1min",
            "samplingFunction": "tradingo.sampling.dukascopy_s3.sample_instrument",
            "universeFunction": "tradingo.sampling.dukascopy_s3.create_universe",
            "permit_missing": True,
            "TP_INCLUDE_INSTRUMENTS": True,
        },
        id="dukascopy-s3",
    ),
    pytest.param(
        "instruments/forexsb.yaml",
        {
            **_DATES,
            "universe_name": "test-universe",
            "epics": ["EURUSD", "GBPUSD"],
            "raw_prices_lib": "prices_forexsb",
            "interval": 15,
            "data_dir": "/tmp/forexsb-data",
            "TP_INCLUDE_INSTRUMENTS": True,
        },
        id="forexsb",
    ),
    pytest.param(
        "instruments/databento.yaml",
        {
            **_DATES,
            "universe_name": "test-universe",
            "symbols": ["AAPL", "MSFT"],
            "databento_path": "/tmp/databento-data",
            "raw_prices_lib": "prices_databento",
            "TP_INCLUDE_INSTRUMENTS": True,
        },
        id="databento",
    ),
    pytest.param(
        "portfolio_construction.yaml",
        {
            **_DATES,
            "name": "my-portfolio",
            "model_weights": {"my-signal.test-universe": 1.0},
            "portfolio": {"aum": 10000, "multiplier": 0.5},
            "position": "portfolio/my-portfolio.rounded.shares",
            "bid_close": "prices/test-universe.mid.close",
            "ask_close": "prices/test-universe.mid.close",
            "backtest": {"price_ffill_limit": 5},
        },
        id="portfolio-construction",
    ),
    pytest.param(
        "downstream_tasks.yaml",
        {
            "portfolio_name": "my-portfolio",
            "universe_name": "test-universe",
            "tradingEnabled": True,
        },
        id="downstream-tasks",
    ),
]


@pytest.mark.parametrize("template_name,variables", TEMPLATE_CASES)
def test_template_parses(template_name: str, variables: dict[str, Any]) -> None:
    """Each template renders and produces a valid task graph.

    Templates are fragment configs designed to be composed with other configs,
    so we validate rendering and task structure without resolving cross-template
    dependencies.
    """
    template_path = TEMPLATES_DIR / template_name
    result = config.read_config_template(template_path, variables)
    assert result, f"Template {template_name} rendered to an empty config"
    tasks = collect_task_configs(result)
    assert tasks, f"Template {template_name} produced no task configs"


def test_databento_path_readers_wait_for_writers() -> None:
    """Both tasks reading databento_path wait for the tasks that write it."""
    variables: dict[str, Any] = {
        **_DATES,
        "universe_name": "test-universe",
        "symbols": ["AAPL"],
        "databento_path": "/tmp/databento-data",
        "raw_prices_lib": "prices_databento",
        "TP_INCLUDE_INSTRUMENTS": True,
        "raw_depends_on": ["download.test-universe.bars"],
    }
    result = config.read_config_template(
        TEMPLATES_DIR / "instruments/databento.yaml", variables
    )
    tasks = collect_task_configs(result)
    assert tasks["download.test-universe"]["depends_on"] == [
        "download.test-universe.bars"
    ]
    assert tasks["sample.test-universe.raw"]["depends_on"] == [
        "download.test-universe.bars"
    ]


def test_databento_quote_schema_publishes_bid_ask() -> None:
    """A quote schema swaps the bar tasks for the bid/ask ones."""
    variables: dict[str, Any] = {
        **_DATES,
        "universe_name": "test-universe",
        "symbols": ["AAPL"],
        "databento_path": "/tmp/databento-data",
        "databento_schema": "bbo-1m",
        "raw_prices_lib": "prices_databento",
        "TP_INCLUDE_INSTRUMENTS": True,
    }
    result = config.read_config_template(
        TEMPLATES_DIR / "instruments/databento.yaml", variables
    )
    tasks = collect_task_configs(result)
    raw = tasks["sample.test-universe.raw"]
    assert raw["function"] == "tradingo.sampling.databento.ingest_quotes"
    assert raw["params"]["schema"] == "bbo-1m"
    assert raw["symbols_out"] == ["prices_databento_quotes/AAPL"]
    universe = tasks["sample.test-universe"]
    assert universe["function"] == "tradingo.sampling.databento.create_quote_universe"
    assert universe["params"]["pricelib"] == "prices_databento_quotes"
    assert universe["symbols_out"] == [
        "prices/test-universe.bid.close",
        "prices/test-universe.ask.close",
        "prices/test-universe.bid.size",
        "prices/test-universe.ask.size",
    ]


@pytest.mark.parametrize(
    "extra, function",
    [
        ({}, "tradingo.sampling.ig.create_universe"),
        (
            {"universeFunction": "tradingo.sampling.dukascopy_s3.create_universe"},
            "tradingo.sampling.dukascopy_s3.create_universe",
        ),
    ],
)
def test_dukascopy_universe_function(extra: dict[str, str], function: str) -> None:
    """``universeFunction`` picks the panel builder; IG's is the default."""
    case = next(c for c in TEMPLATE_CASES if c.id == "dukascopy")
    template_name, variables = case.values
    result = config.read_config_template(
        TEMPLATES_DIR / str(template_name), {**dict(variables), **extra}  # type: ignore[call-overload]
    )
    tasks = collect_task_configs(result)
    assert tasks["sample.test-universe"]["function"] == function
