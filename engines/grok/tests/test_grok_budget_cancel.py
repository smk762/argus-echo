import asyncio
from unittest.mock import AsyncMock, patch

import grok_server
import pytest


def test_open_tts_does_not_refund_on_cancelled_error():
    refund_calls = []

    async def fake_budget_step(step, *args):
        if step is grok_server._charge:
            return "2026-01-01"
        if step is grok_server._refund:
            refund_calls.append(args)
        return None

    async def run():
        with (
            patch.object(grok_server, "_budget_step", side_effect=fake_budget_step),
            patch.object(
                grok_server,
                "_send_tts",
                new=AsyncMock(side_effect=asyncio.CancelledError()),
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await grok_server._open_tts(object(), {"text": "hello world"})

    asyncio.run(run())
    assert refund_calls == []


def test_open_tts_refunds_on_api_error():
    refund_calls = []

    async def fake_budget_step(step, *args):
        if step is grok_server._charge:
            return "2026-01-01"
        if step is grok_server._refund:
            refund_calls.append(args)
        return None

    async def run():
        with (
            patch.object(grok_server, "_budget_step", side_effect=fake_budget_step),
            patch.object(
                grok_server,
                "_send_tts",
                new=AsyncMock(side_effect=grok_server.ApiError(502, "upstream")),
            ),
            pytest.raises(grok_server.ApiError),
        ):
            await grok_server._open_tts(object(), {"text": "hello world"})

    asyncio.run(run())
    assert refund_calls == [(11, "2026-01-01")]
