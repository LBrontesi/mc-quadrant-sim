"""Shared pytest configuration."""

from __future__ import annotations

import os

import pytest

_TRUTHY = {"1", "true", "yes", "on"}


def pytest_sessionstart(session: pytest.Session) -> None:
    # CI sets MC_REQUIRE_NATIVE so native-only tests fail loudly instead of
    # skipping when the compiled engine is missing or has a stale ABI.
    if os.getenv("MC_REQUIRE_NATIVE", "").strip().lower() not in _TRUTHY:
        return
    from mc_quadrants.native import native_available

    if not native_available():
        raise pytest.UsageError(
            "MC_REQUIRE_NATIVE is set but the native simulation library could not be "
            "loaded. Build it with ./scripts/build_native.sh."
        )
