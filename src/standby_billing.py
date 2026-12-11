#!/usr/bin/env python3
"""Charge-before-deliver billing for the Apify Standby MCP endpoint.

Contract (mirrors the batch Actor's charge-before-push pattern):
  * Every billable item (review / radar) is charged BEFORE it is placed in the HTTP response.
  * The number of items delivered never exceeds the ``charged_count`` actually confirmed by ``Actor.charge``.
  * The remaining budget (``ChargingManager`` limits and ``ACTOR_MAX_TOTAL_CHARGE_USD``) is consulted before each
    charge so we never request more than the run can pay for.
  * A charge failure is never swallowed: it raises :class:`BillingError`, and the caller must withhold the data.
  * In a billed (pay-per-event) run, a billable call WITHOUT ``X-Actor-Request-ID`` is rejected up-front
    (``missing_request_id``) because the platform cannot attribute the charge to a caller.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from decimal import Decimal
import threading
from typing import Any

REVIEW_EVENT = "review_extracted"
RADAR_EVENT = "app_radar_synthesized"
CHARGE_TIMEOUT_SECS = 30.0


class BillingError(RuntimeError):
    """Raised when a charge cannot be confirmed; the guarded data MUST NOT be delivered."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _read_charge_result(charge_res: Any) -> tuple[int, bool]:
    """Return (charged_count, limit_reached); anything unreadable is treated as 'nothing charged' (fail closed)."""
    if charge_res is None:
        return 0, False
    if isinstance(charge_res, Mapping):
        raw_count = charge_res.get("charged_count", 0)
        raw_limit = charge_res.get("event_charge_limit_reached", False)
    else:
        raw_count = getattr(charge_res, "charged_count", 0)
        raw_limit = getattr(charge_res, "event_charge_limit_reached", False)
    try:
        count = max(0, int(raw_count))
    except (TypeError, ValueError):
        count = 0
    return count, bool(raw_limit)


class StandbyBilling:
    """Per-server billing state shared by all concurrent Standby requests."""

    def __init__(
        self,
        actor_obj: Any,
        loop: asyncio.AbstractEventLoop | None,
        *,
        required: bool,
        configured_events: set[str],
        event_prices: Mapping[str, Decimal],
        max_total_charge_usd: Decimal | None,
        timeout: float = CHARGE_TIMEOUT_SECS,
    ) -> None:
        self._actor = actor_obj
        self._loop = loop
        self.required = required
        self._configured = set(configured_events)
        self._prices = dict(event_prices)
        self._max_total = max_total_charge_usd
        self._timeout = timeout
        self._spent = Decimal(0)
        self._lock = threading.Lock()

    def is_event_billable(self, event_name: str) -> bool:
        return self.required and ((not self._configured) or event_name in self._configured)

    def session(self, request_id: str) -> "BillingSession":
        return BillingSession(self, request_id)

    # -- internals -----------------------------------------------------------------------------------------------
    def _affordable(self, event_name: str, wanted: int) -> int:
        """How many events of this type may still be charged (budget guard). Never negative."""
        limit: int | None = None
        get_cm = getattr(self._actor, "get_charging_manager", None)
        if callable(get_cm):
            cm = get_cm()
            reached = getattr(cm, "is_event_charge_limit_reached", None)
            if callable(reached) and reached(event_name):
                return 0
            max_fn = getattr(cm, "calculate_max_event_charge_count_within_limit", None)
            if callable(max_fn):
                cm_limit = max_fn(event_name)
                if isinstance(cm_limit, int) and not isinstance(cm_limit, bool):
                    limit = max(0, cm_limit)
        price = self._prices.get(event_name)
        if self._max_total is not None and price is not None and price > 0:
            local = int(max(Decimal(0), self._max_total - self._spent) // price)
            limit = local if limit is None else min(limit, local)
        return wanted if limit is None else max(0, min(wanted, limit))

    def charge(self, event_name: str, count: int, request_id: str) -> int:
        """Charge up to ``count`` events. Returns the confirmed charged_count (0..count). Raises BillingError."""
        if count <= 0:
            return 0
        if self._loop is None or not hasattr(self._actor, "charge"):
            raise BillingError("billing_unavailable", "billing is required but no Actor charging channel is available")
        with self._lock:
            try:
                allowed = self._affordable(event_name, count)
                if allowed <= 0:
                    return 0
                fut = asyncio.run_coroutine_threadsafe(
                    self._actor.charge(event_name, count=allowed, request_id=request_id),
                    self._loop,
                )
                try:
                    res = fut.result(timeout=self._timeout)
                except BaseException:
                    fut.cancel()
                    raise
            except BillingError:
                raise
            except Exception as exc:  # noqa: BLE001 - re-raised as a typed, surfaced error (never swallowed)
                raise BillingError("billing_failed", f"charge({event_name}) failed: {type(exc).__name__}: {exc}") from exc
            charged, _limit = _read_charge_result(res)
            charged = min(charged, allowed)
            price = self._prices.get(event_name)
            if price is not None:
                self._spent += price * charged
            return charged


class BillingSession:
    """Billing handle for ONE Standby tools/call (one X-Actor-Request-ID)."""

    def __init__(self, billing: StandbyBilling, request_id: str) -> None:
        self._billing = billing
        self.request_id = request_id
        self.budget_exhausted = False

    def charge_reviews(self, count: int) -> int:
        """Charge for ``count`` reviews; returns how many may be delivered."""
        if not self._billing.is_event_billable(REVIEW_EVENT):
            return count
        if self.budget_exhausted:
            return 0
        charged = self._billing.charge(REVIEW_EVENT, count, self.request_id)
        if charged < count:
            self.budget_exhausted = True
        return charged

    def charge_radar(self) -> bool:
        """Charge one radar; True only when the charge is confirmed."""
        if not self._billing.is_event_billable(RADAR_EVENT):
            return True
        if self.budget_exhausted:
            return False
        charged = self._billing.charge(RADAR_EVENT, 1, self.request_id)
        if charged < 1:
            self.budget_exhausted = True
            return False
        return True
