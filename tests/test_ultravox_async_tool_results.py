#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Ultravox delivers a tool's result once, on the channel its call is on.

An async call gets a placeholder ``client_tool_result`` as soon as Ultravox
invokes it, so its actual result reaches the model as user-side text. A
synchronous call's result goes out as the ``client_tool_result`` itself.
"""

import unittest
from unittest.mock import AsyncMock

import pytest

from pipecat.frames.frames import FunctionCallResultFrame
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection


def _result(tool_call_id: str) -> FunctionCallResultFrame:
    return FunctionCallResultFrame(
        function_name="get_weather",
        tool_call_id=tool_call_id,
        arguments={},
        result={"temperature": 72},
    )


class TestUltravoxToolResultDelivery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        mod = pytest.importorskip("pipecat.services.ultravox.llm")
        self.mod = mod
        self.service = mod.UltravoxRealtimeLLMService(
            params=mod.OneShotInputParams(api_key="test-key", system_prompt="test"),
        )
        self.service._send = AsyncMock()
        self.service._send_user_text = AsyncMock()

    def _tool_result(self, tool_call_id: str, content: str) -> dict:
        return {"role": "tool", "tool_call_id": tool_call_id, "content": content}

    async def test_sync_result_is_sent_as_client_tool_result(self):
        await self.service.push_frame(_result("call-1"))

        self.service._send.assert_awaited_once_with(
            {
                "type": "client_tool_result",
                "invocationId": "call-1",
                "result": '{"temperature": 72}',
            }
        )
        self.service._send_user_text.assert_not_awaited()

    async def test_async_result_is_sent_as_user_text(self):
        # The placeholder already answered the invocation on Ultravox's side.
        self.service._started_placeholder_sent.add("call-1")

        await self.service.push_frame(_result("call-1"))

        self.service._send.assert_not_awaited()
        self.service._send_user_text.assert_awaited_once_with(
            self.mod._ASYNC_TOOL_FINAL_RESULT_TEMPLATE.format(
                tool_call_id="call-1", result='{"temperature": 72}'
            ),
            recorded_in_context=True,
        )

    async def test_a_result_the_context_records_is_not_sent_again(self):
        self.service._started_placeholder_sent.add("call-1")
        context = LLMContext()
        await self.service._handle_context(context, FrameDirection.DOWNSTREAM)
        await self.service.push_frame(_result("call-1"))

        # The assistant aggregator records the result as the call's tool
        # message, or as an async-tool message once the conversation has
        # moved on.
        context.add_message(self._tool_result("call-1", '{"temperature": 72}'))
        await self.service._handle_context(context, FrameDirection.UPSTREAM)
        context.add_message(
            async_tool_messages.build_final_result_message("call-1", '{"temperature": 72}')
        )
        await self.service._handle_context(context, FrameDirection.UPSTREAM)

        self.service._send.assert_not_awaited()
        self.service._send_user_text.assert_awaited_once()

    async def test_a_result_the_first_context_brings_with_it_is_not_sent(self):
        # It belongs to a call made before this one started.
        context = LLMContext(messages=[self._tool_result("call-0", '{"temperature": 72}')])

        await self.service._handle_context(context, FrameDirection.DOWNSTREAM)

        self.service._send.assert_not_awaited()
        self.service._send_user_text.assert_not_awaited()
