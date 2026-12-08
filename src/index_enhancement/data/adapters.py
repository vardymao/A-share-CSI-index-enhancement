"""Hooks for a real CSI panel. This repository ships no market data and no credentials."""

from __future__ import annotations

from typing import Protocol

from index_enhancement.data.panel import MarketPanel


class MarketDataAdapter(Protocol):
    """Anything that can materialize a :class:`MarketPanel`."""

    def load(self) -> MarketPanel:
        """Return a validated panel. Implementations must not hit the network unless the caller opts in."""


class LicensedDataAdapter:
    """Placeholder for a separately licensed A-share vendor feed.

    Map vendor tables onto :class:`MarketPanel` and keep tokens, terminal
    logins, and account ids outside this repository. Required columns:

    * simple returns, prices, market cap, book equity, trailing earnings
    * a single industry label per ticker
    * disjoint universes (for example CSI 300 and CSI 1000 membership)
    * benchmark weights, one row per date, summing to 1 inside each universe

    Point-in-time fundamentals matter. A decision at date ``t`` reads rows
    through ``t`` and is evaluated on the return at ``t + 1``.
    """

    def load(self) -> MarketPanel:
        raise NotImplementedError(
            "LicensedDataAdapter.load is a hook for your own data license. "
            "Use index_enhancement.data.generate_market for the offline demo. "
            "This package does not download or scrape market data."
        )
