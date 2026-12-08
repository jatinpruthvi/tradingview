"""Execution / paper-trading adapters (external OMS REST bridges)."""

from .openalgo import (
    DEFAULT_OPENALGO_HOST,
    OpenAlgoClient,
    OpenAlgoConfig,
    OpenAlgoError,
    OpenAlgoOrderRequest,
    OpenAlgoSafetyError,
    execute_paper_orders,
    format_openalgo_nfo_symbol,
    load_openalgo_config,
    order_from_delivery_candidate,
    order_from_option_candidate,
)

__all__ = [
    "DEFAULT_OPENALGO_HOST",
    "OpenAlgoClient",
    "OpenAlgoConfig",
    "OpenAlgoError",
    "OpenAlgoOrderRequest",
    "OpenAlgoSafetyError",
    "execute_paper_orders",
    "format_openalgo_nfo_symbol",
    "load_openalgo_config",
    "order_from_delivery_candidate",
    "order_from_option_candidate",
]
