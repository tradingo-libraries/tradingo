"""Tests for tradingo.engine module - position management."""

import json
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from tradingo.engine.ig import (
    EpicTradeError,
    adjust_position_sizes,
    close_all_open_position,
    close_position,
    get_currency,
    get_current_positions,
    reduce_open_positions,
)


def make_ig_response(
    epic: str = "IX.D.FTSE.DAILY.IP",
    deal_id: str = "DIAAAAWGDPHTYA3",
    direction: str = "BUY",
    deal_status: str = "ACCEPTED",
    reason: str = "SUCCESS",
) -> dict[str, Any]:
    """Create a mock IG API response dictionary."""
    return {
        "date": "2026-01-31T12:42:32.074",
        "status": None,
        "reason": reason,
        "dealStatus": deal_status,
        "epic": epic,
        "expiry": None,
        "dealReference": "6CPJ6GWZ6UGTYPT",
        "dealId": deal_id,
        "affectedDeals": [],
        "level": None,
        "size": None,
        "direction": direction,
        "stopLevel": None,
        "limitLevel": None,
        "stopDistance": None,
        "limitDistance": None,
        "guaranteedStop": False,
        "trailingStop": False,
        "profit": None,
        "profitCurrency": None,
    }


@pytest.fixture
def mock_ig_service() -> MagicMock:
    """Create a mock IGService."""
    service = MagicMock()
    service.session = MagicMock()
    service.close_open_position.return_value = make_ig_response()
    service.create_open_position.return_value = make_ig_response()
    service.update_open_position.return_value = make_ig_response()
    return service


@pytest.fixture
def instruments() -> pd.DataFrame:
    """Sample instruments dataframe."""
    return pd.DataFrame(
        {
            "instrument.expiry": ["DFB", "DFB"],
            "instrument.name": ["Test £ Asset", "Test $ Asset"],
        },
        index=pd.Index(["IX.D.FTSE.DAILY.IP", "IX.D.DOW.DAILY.IP"], name="epic"),
    )


class TestGetCurrentPositions:
    """Tests for get_current_positions function."""

    def test_returns_positions_with_signed_size(
        self, mock_ig_service: MagicMock
    ) -> None:
        """Test that positions are returned with correctly signed sizes."""
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP", "IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001", "DEAL002"],
                "direction": ["BUY", "SELL"],
                "size": [2.0, 1.0],
            }
        )

        result = get_current_positions(mock_ig_service)

        assert result.loc[("IX.D.FTSE.DAILY.IP", "DEAL001"), "size"] == 2.0
        assert result.loc[("IX.D.FTSE.DAILY.IP", "DEAL002"), "size"] == -1.0


class TestClosePosition:
    """Tests for close_position function."""

    def test_closes_buy_position_with_sell(self, mock_ig_service: MagicMock) -> None:
        """Test that a BUY position is closed with a SELL order."""
        position = pd.Series({"direction": "BUY", "size": 2.0})

        result = close_position(
            deal_id="DEAL001", position=position, svc=mock_ig_service
        )

        mock_ig_service.close_open_position.assert_called_once_with(
            deal_id="DEAL001",
            direction="SELL",
            epic=None,
            expiry=None,
            level=None,
            order_type="MARKET",
            size=2.0,
            quote_id=None,
        )
        assert isinstance(result, dict)
        assert "dealId" in result
        assert "dealStatus" in result

    def test_closes_sell_position_with_buy(self, mock_ig_service: MagicMock) -> None:
        """Test that a SELL position is closed with a BUY order."""
        position = pd.Series({"direction": "SELL", "size": -3.0})

        result = close_position(
            deal_id="DEAL002", position=position, svc=mock_ig_service
        )

        mock_ig_service.close_open_position.assert_called_once_with(
            deal_id="DEAL002",
            direction="BUY",
            epic=None,
            expiry=None,
            level=None,
            order_type="MARKET",
            size=3.0,
            quote_id=None,
        )
        assert isinstance(result, dict)

    def test_closes_partial_position(self, mock_ig_service: MagicMock) -> None:
        """Test partial position close with explicit size."""
        position = pd.Series({"direction": "BUY", "size": 5.0})

        result = close_position(
            deal_id="DEAL001", position=position, svc=mock_ig_service, size=2.0
        )

        mock_ig_service.close_open_position.assert_called_once()
        call_kwargs = mock_ig_service.close_open_position.call_args[1]
        assert call_kwargs["size"] == 2.0
        assert isinstance(result, dict)


class TestCloseAllOpenPosition:
    """Tests for close_all_open_position function."""

    def test_closes_all_positions_for_epic(self, mock_ig_service: MagicMock) -> None:
        """Test that all positions for an epic are closed."""
        positions = pd.DataFrame(
            {
                "direction": ["BUY", "BUY"],
                "size": [2.0, 3.0],
            },
            index=pd.Index(["DEAL001", "DEAL002"], name="dealId"),
        )

        result = close_all_open_position(positions, mock_ig_service)

        assert mock_ig_service.close_open_position.call_count == 2
        assert isinstance(result, list)
        assert len(result) == 2
        assert all(isinstance(action, dict) for action in result)


class TestReduceOpenPositions:
    """Tests for reduce_open_positions function."""

    def test_reduces_position_across_multiple_deals(
        self, mock_ig_service: MagicMock
    ) -> None:
        """Test reducing positions spread across multiple deals."""
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP", "IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001", "DEAL002"],
                "direction": ["BUY", "BUY"],
                "size": [2.0, 3.0],
            }
        )

        current_pos = get_current_positions(mock_ig_service)

        result = reduce_open_positions(
            mock_ig_service,
            epic="IX.D.FTSE.DAILY.IP",
            quantity=4,
            current_position=current_pos,
        )

        # Should close positions starting from smallest
        assert mock_ig_service.close_open_position.call_count >= 1
        assert isinstance(result, list)
        assert all(isinstance(action, dict) for action in result)


class TestGetCurrency:
    """Tests for get_currency function."""

    def test_currencies_field_default(self) -> None:
        """Test structured instrument.currencies field takes priority, using the isDefault entry."""
        instrument = pd.Series(
            {
                "instrument.currencies": [
                    {"code": "GBP", "isDefault": False},
                    {"code": "USD", "isDefault": True},
                ]
            }
        )
        assert get_currency(instrument) == "USD"

    def test_currencies_field_single(self) -> None:
        """Test structured instrument.currencies field with a single entry."""
        instrument = pd.Series(
            {"instrument.currencies": [{"code": "USD", "isDefault": False}]}
        )
        assert get_currency(instrument) == "USD"

    def test_usd_currency(self) -> None:
        """Test USD currency detection falls back to instrument.name symbol."""
        instrument = pd.Series({"instrument.name": "Test $ Asset"})
        assert get_currency(instrument) == "USD"

    def test_gbp_currency(self) -> None:
        """Test GBP currency detection falls back to instrument.name symbol."""
        instrument = pd.Series({"instrument.name": "Test £ Asset"})
        assert get_currency(instrument) == "GBP"

    def test_eur_currency(self) -> None:
        """Test EUR currency detection falls back to instrument.name symbol."""
        instrument = pd.Series({"instrument.name": "Test € Asset"})
        assert get_currency(instrument) == "EUR"

    def test_default_gbp(self) -> None:
        """Test default to GBP when no currency symbol or currencies field found."""
        instrument = pd.Series({"instrument.name": "Test Asset"})
        assert get_currency(instrument) == "GBP"


class TestAdjustPositionSizes:
    """Tests for adjust_position_sizes - the main position management function."""

    @pytest.fixture
    def target_positions(self) -> pd.DataFrame:
        """Sample target positions dataframe."""
        return pd.DataFrame(
            {
                "IX.D.FTSE.DAILY.IP": [0.0, 3.0],
                "IX.D.DOW.DAILY.IP": [0.0, 2.0],
            },
            index=pd.date_range("2024-01-01", periods=2),
        )

    def test_open_new_position(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test opening a new position when no current position exists."""
        # No existing positions - use proper dtypes for empty DataFrame
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": pd.Series([], dtype=str),
                "dealId": pd.Series([], dtype=str),
                "direction": pd.Series([], dtype=str),
                "size": pd.Series([], dtype=float),
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 3.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        # Should create a new position
        mock_ig_service.create_open_position.assert_called_once()
        call_kwargs = mock_ig_service.create_open_position.call_args[1]
        assert call_kwargs["direction"] == "BUY"
        assert call_kwargs["size"] == 3.0
        assert call_kwargs["epic"] == "IX.D.FTSE.DAILY.IP"

        # Verify returned DataFrame
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1
        assert "dealId" in result.columns
        assert "dealStatus" in result.columns
        assert result.index.name == "DateTime"

    def test_open_short_position(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test opening a new short position."""
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": pd.Series([], dtype=str),
                "dealId": pd.Series([], dtype=str),
                "direction": pd.Series([], dtype=str),
                "size": pd.Series([], dtype=float),
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, -2.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        call_kwargs = mock_ig_service.create_open_position.call_args[1]
        assert call_kwargs["direction"] == "SELL"
        assert call_kwargs["size"] == 2.0
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1

    def test_close_existing_position_when_changing_sides(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test that existing position is closed when changing from long to short."""
        # Existing long position
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001"],
                "direction": ["BUY"],
                "size": [2.0],
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        # Target is short
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, -3.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        # Should close existing position first
        mock_ig_service.close_open_position.assert_called()
        # Then open new short position
        mock_ig_service.create_open_position.assert_called()
        call_kwargs = mock_ig_service.create_open_position.call_args[1]
        assert call_kwargs["direction"] == "SELL"
        assert call_kwargs["size"] == 3.0

        # Should have at least 2 actions: close + create (may also have stop level update)
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 2

    def test_increase_existing_position(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test increasing an existing position - adds a new position order."""
        # Existing position of 2
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001"],
                "direction": ["BUY"],
                "size": [2.0],
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        # Target is 5 (increase by 3)
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 5.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        # Should not close any position
        mock_ig_service.close_open_position.assert_not_called()
        # Should create new position for the difference
        mock_ig_service.create_open_position.assert_called_once()
        call_kwargs = mock_ig_service.create_open_position.call_args[1]
        assert call_kwargs["direction"] == "BUY"
        assert call_kwargs["size"] == 3.0  # 5 - 2 = 3

        # May also include stop level update action
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 1

    def test_increase_rounds_float_noise_from_size(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Order size is rounded so IG does not reject it for too many decimals."""
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001"],
                "direction": ["BUY"],
                "size": [0.1],
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        # 0.3 - 0.1 == 0.19999999999999998 in float arithmetic
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 0.3]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        call_kwargs = mock_ig_service.create_open_position.call_args[1]
        assert repr(call_kwargs["size"]) == "0.2"

        # May also include stop level update action
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 1

    def test_increase_short_position(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test increasing a short position (more negative)."""
        # Existing short position of -2
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001"],
                "direction": ["SELL"],
                "size": [2.0],
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        # Target is -5 (increase short by 3)
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, -5.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        mock_ig_service.create_open_position.assert_called_once()
        call_kwargs = mock_ig_service.create_open_position.call_args[1]
        assert call_kwargs["direction"] == "SELL"
        assert call_kwargs["size"] == 3.0

        # May also include stop level update action
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 1

    def test_decrease_existing_position(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test decreasing an existing position - partially closes."""
        # Existing position of 5
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001"],
                "direction": ["BUY"],
                "size": [5.0],
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        # Target is 2 (decrease by 3)
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 2.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        # Should not create new position
        mock_ig_service.create_open_position.assert_not_called()
        # Should close part of existing position
        mock_ig_service.close_open_position.assert_called()

        # May also include stop level update action
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 1

    def test_decrease_position_across_multiple_deals(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test decreasing position when split across multiple deals."""
        # Two existing positions totaling 5
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP", "IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001", "DEAL002"],
                "direction": ["BUY", "BUY"],
                "size": [2.0, 3.0],
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        # Target is 1 (decrease by 4, closing multiple positions)
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 1.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        # Should close positions to reduce from 5 to 1
        assert mock_ig_service.close_open_position.call_count >= 1
        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 1

    def test_no_change_when_position_matches_target(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test that no action is taken when position matches target."""
        # Existing position of 3
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001"],
                "direction": ["BUY"],
                "size": [3.0],
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        # Target is also 3
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 3.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        mock_ig_service.create_open_position.assert_not_called()
        mock_ig_service.close_open_position.assert_not_called()

        # Position unchanged, but may include stop level update action
        assert isinstance(result, pd.DataFrame)

    def test_session_closed_after_adjustment(
        self,
        mock_ig_service: MagicMock,
        instruments: pd.DataFrame,
    ) -> None:
        """Test that the session is closed after adjustments."""
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": pd.Series([], dtype=str),
                "dealId": pd.Series([], dtype=str),
                "direction": pd.Series([], dtype=str),
                "size": pd.Series([], dtype=float),
            }
        )
        current_pos = get_current_positions(mock_ig_service)

        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 1.0]},
            index=pd.date_range("2024-01-01", periods=2),
        )

        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, current_positions=current_pos
        )

        mock_ig_service.session.close.assert_called_once()
        assert isinstance(result, pd.DataFrame)


def _no_positions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "epic": pd.Series([], dtype=str),
            "dealId": pd.Series([], dtype=str),
            "direction": pd.Series([], dtype=str),
            "size": pd.Series([], dtype=float),
        }
    )


def _market(epic: str, status: str) -> dict[str, Any]:
    return {"instrument": {"epic": epic}, "snapshot": {"marketStatus": status}}


class TestSafetyRails:
    """Behaviour added after live rejections (market closed, fractional shares)."""

    def test_empty_open_positions_frame(self, mock_ig_service: MagicMock) -> None:
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame()
        result = get_current_positions(mock_ig_service)
        assert result.empty
        assert list(result.index.names) == ["epic", "dealId"]

    def test_nan_target_leaves_position_alone(
        self, mock_ig_service: MagicMock, instruments: pd.DataFrame
    ) -> None:
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001"],
                "direction": ["BUY"],
                "size": [2.0],
            }
        )
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [1.0, float("nan")]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )
        result = adjust_position_sizes(instruments, target, None, mock_ig_service)
        mock_ig_service.close_open_position.assert_not_called()
        mock_ig_service.create_open_position.assert_not_called()
        assert result.empty

    def test_skips_closed_market(
        self, mock_ig_service: MagicMock, instruments: pd.DataFrame
    ) -> None:
        mock_ig_service.fetch_open_positions.return_value = _no_positions()
        mock_ig_service.fetch_markets_by_epics.return_value = [
            _market("IX.D.FTSE.DAILY.IP", "EDITS_ONLY"),
            _market("IX.D.DOW.DAILY.IP", "TRADEABLE"),
        ]
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 3.0], "IX.D.DOW.DAILY.IP": [0.0, 1.0]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )
        result = adjust_position_sizes(instruments, target, None, mock_ig_service)

        mock_ig_service.create_open_position.assert_called_once()
        assert (
            mock_ig_service.create_open_position.call_args[1]["epic"]
            == "IX.D.DOW.DAILY.IP"
        )
        skipped = result[result.dealStatus == "SKIPPED"]
        assert skipped.epic.tolist() == ["IX.D.FTSE.DAILY.IP"]
        assert skipped.reason.tolist() == ["MARKET_EDITS_ONLY"]

    def test_rejected_epic_does_not_stop_the_others(
        self, mock_ig_service: MagicMock, instruments: pd.DataFrame
    ) -> None:
        # 2026-12-03: IG 403'd every XLF order ("apiUser has no access to the relevant
        # exchange"), and the epics after it in the loop were never traded.
        mock_ig_service.fetch_open_positions.return_value = _no_positions()
        mock_ig_service.fetch_markets_by_epics.return_value = [
            _market("IX.D.FTSE.DAILY.IP", "TRADEABLE"),
            _market("IX.D.DOW.DAILY.IP", "TRADEABLE"),
        ]
        rejected = RuntimeError("HTTP error: 403 no access to the relevant exchange")
        mock_ig_service.create_open_position.side_effect = [
            rejected,
            make_ig_response(epic="IX.D.DOW.DAILY.IP"),
        ]
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 3.0], "IX.D.DOW.DAILY.IP": [0.0, 1.0]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )

        with pytest.raises(EpicTradeError) as raised:
            adjust_position_sizes(instruments, target, None, mock_ig_service)

        traded = [
            call[1]["epic"]
            for call in mock_ig_service.create_open_position.call_args_list
        ]
        assert traded == ["IX.D.FTSE.DAILY.IP", "IX.D.DOW.DAILY.IP"]
        assert raised.value.failures == {"IX.D.FTSE.DAILY.IP": rejected}
        assert "IX.D.FTSE.DAILY.IP" in str(raised.value)
        mock_ig_service.session.close.assert_called_once()

    def test_no_failures_returns_trade_log(
        self, mock_ig_service: MagicMock, instruments: pd.DataFrame
    ) -> None:
        mock_ig_service.fetch_open_positions.return_value = _no_positions()
        mock_ig_service.fetch_markets_by_epics.return_value = []
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 3.0], "IX.D.DOW.DAILY.IP": [0.0, 1.0]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )
        result = adjust_position_sizes(instruments, target, None, mock_ig_service)
        assert len(result) == 2
        assert "FAILED" not in result.dealStatus.tolist()

    def test_shares_are_dealt_in_whole_units(self, mock_ig_service: MagicMock) -> None:
        mock_ig_service.fetch_open_positions.return_value = _no_positions()
        instruments = pd.DataFrame(
            {
                "instrument.expiry": ["-"],
                "instrument.type": ["SHARES"],
                "instrument.currencies": [[{"code": "USD", "isDefault": False}]],
            },
            index=pd.Index(["UC.D.QQQ.CASH.IP"], name="Symbol"),
        )
        target = pd.DataFrame(
            {"UC.D.QQQ.CASH.IP": [0.0, 13.6]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )
        adjust_position_sizes(instruments, target, None, mock_ig_service)
        kwargs = mock_ig_service.create_open_position.call_args[1]
        assert kwargs["size"] == 14.0
        assert kwargs["currency_code"] == "USD"

    def test_stale_targets_do_not_trade(
        self, mock_ig_service: MagicMock, instruments: pd.DataFrame
    ) -> None:
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 3.0]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )
        result = adjust_position_sizes(
            instruments, target, None, mock_ig_service, max_target_age="30min"
        )
        mock_ig_service.fetch_open_positions.assert_not_called()
        mock_ig_service.create_open_position.assert_not_called()
        assert result.empty

    def test_reduce_short_uses_positive_close_size(
        self, mock_ig_service: MagicMock, instruments: pd.DataFrame
    ) -> None:
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP", "IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001", "DEAL002"],
                "direction": ["SELL", "SELL"],
                "size": [2.0, 3.0],
            }
        )
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, -1.0]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )
        adjust_position_sizes(instruments, target, None, mock_ig_service)
        sizes = [
            c[1]["size"] for c in mock_ig_service.close_open_position.call_args_list
        ]
        directions = [
            c[1]["direction"]
            for c in mock_ig_service.close_open_position.call_args_list
        ]
        assert sizes == [2.0, 2.0]
        assert directions == ["BUY", "BUY"]

    def test_stop_update_targets_existing_deals(
        self, mock_ig_service: MagicMock, instruments: pd.DataFrame
    ) -> None:
        mock_ig_service.fetch_open_positions.return_value = pd.DataFrame(
            {
                "epic": ["IX.D.FTSE.DAILY.IP"],
                "dealId": ["DEAL001"],
                "direction": ["BUY"],
                "size": [3.0],
                "stopLevel": [90.0],
            }
        )
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 3.0]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )
        stops = pd.DataFrame({"IX.D.FTSE.DAILY.IP": [0.0, 95.0]}, index=target.index)
        adjust_position_sizes(instruments, target, stops, mock_ig_service)
        mock_ig_service.update_open_position.assert_called_once_with(
            limit_level=None, stop_level=95.0, deal_id="DEAL001"
        )

    def test_trade_log_has_utc_datetime_index(
        self, mock_ig_service: MagicMock, instruments: pd.DataFrame
    ) -> None:
        mock_ig_service.fetch_open_positions.return_value = _no_positions()
        target = pd.DataFrame(
            {"IX.D.FTSE.DAILY.IP": [0.0, 3.0]},
            index=pd.date_range("2024-01-01", periods=2, tz="UTC"),
        )
        result = adjust_position_sizes(instruments, target, None, mock_ig_service)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert str(result.index.tz) == "UTC"
        assert "date" not in result.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestActionsFrameSchema:
    def test_empty_and_skipped_and_deal_frames_share_columns(self) -> None:
        from tradingo.engine.ig import ACTION_COLUMNS, _actions_frame, _skipped

        deal: dict[str, Any] = {
            "date": "2026-10-30T14:33:47.55",
            "dealStatus": "REJECTED",
            "epic": "X",
            "direction": "SELL",
            "size": None,
            "limitDistance": None,
            "affectedDeals": [],
            "unexpected": 1,
        }
        frames = [
            _actions_frame([]),
            _actions_frame([_skipped("X", "MARKET_CLOSED", 0.0, 1.0)]),
            _actions_frame([deal]),
        ]
        for frame in frames:
            assert list(frame.columns) == list(ACTION_COLUMNS)
            assert frame["limitDistance"].dtype == float
            assert frame["size"].dtype == float
            assert frame.index.name == "DateTime"
            assert frame.dtypes.equals(frames[0].dtypes)

    def test_missing_fields_are_null(self) -> None:
        from tradingo.engine.ig import _actions_frame, _skipped

        frame = _actions_frame([_skipped("X", "MARKET_CLOSED", 0.0, 1.0)])
        assert frame["dealId"].dtype == object
        assert frame["dealId"].tolist() == [None]
        assert frame["guaranteedStop"].isna().all()

    def test_deal_confirm_fields(self) -> None:
        from tradingo.engine.ig import _actions_frame

        frame = _actions_frame(
            [
                {
                    "date": "2026-11-17T20:15:40.9",
                    "dealStatus": "ACCEPTED",
                    "dealId": "DIAAAAYVGTWMEBW",
                    "affectedDeals": [
                        {"dealId": "DIAAAAYVGTWMEBW", "status": "AMENDED"}
                    ],
                    "guaranteedStop": False,
                    "trailingStop": True,
                    "expiry": "-",
                    "level": 6800.5,
                }
            ]
        )
        row = frame.iloc[0]
        assert row["dealId"] == "DIAAAAYVGTWMEBW"
        assert json.loads(row["affectedDeals"]) == [
            {"dealId": "DIAAAAYVGTWMEBW", "status": "AMENDED"}
        ]
        assert row["guaranteedStop"] == 0.0
        assert row["trailingStop"] == 1.0
        assert row["level"] == 6800.5

    def test_skipped_then_deal_appends_to_arctic(self) -> None:
        """A skipped-only first write must not fix string columns as float."""
        from arcticdb import Arctic

        from tradingo.engine.ig import _actions_frame, _skipped

        lib = Arctic("mem://trade-log").get_library("live", create_if_missing=True)
        skipped = _actions_frame([_skipped("X", "MARKET_EDITS_ONLY", 0.0, 1.0)])
        deal = _actions_frame(
            [
                {
                    "date": (skipped.index[0] + pd.Timedelta("1min")).isoformat(),
                    "dealStatus": "ACCEPTED",
                    "dealId": "D1",
                    "affectedDeals": [],
                }
            ]
        )
        for frame in (skipped, deal):
            lib.update(
                "trades",
                frame,
                upsert=True,
                date_range=(frame.index[0], frame.index[-1]),
            )
        stored = lib.read("trades").data
        assert stored["dealId"].astype(object).where(
            stored["dealId"].notna(), None
        ).tolist() == [None, "D1"]
        assert stored["dealStatus"].tolist() == ["SKIPPED", "ACCEPTED"]
