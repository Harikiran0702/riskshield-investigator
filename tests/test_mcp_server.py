import asyncio

from mcp import Client

from investigator.mcp_server import build_server

TOOLS = {"get_customer_history", "find_similar_cases", "explain_score", "check_merchant"}


def _run(coro):
    return asyncio.run(coro)


def test_server_lists_four_tools(store, settings):
    async def go():
        async with Client(build_server(store, settings)) as client:
            return await client.list_tools()

    listed = _run(go())
    assert {t.name for t in listed.tools} == TOOLS
    assert all(t.description for t in listed.tools)


def test_tool_call_returns_structured_evidence(store, settings, late_review_id):
    async def go():
        async with Client(build_server(store, settings)) as client:
            return await client.call_tool("find_similar_cases", {"transaction_id": late_review_id})

    result = _run(go())
    assert not result.is_error
    assert result.structured_content["transaction_id"] == late_review_id
    assert len(result.structured_content["cases"]) == settings.similar_cases_k


def test_unknown_transaction_is_a_tool_error(store, settings):
    async def go():
        async with Client(build_server(store, settings)) as client:
            return await client.call_tool("check_merchant", {"transaction_id": "TXN-NOPE"})

    result = _run(go())
    assert result.is_error


def test_expected_errors_reach_the_client_with_their_message(store, settings):
    async def go():
        async with Client(build_server(store, settings)) as client:
            return await client.call_tool("explain_score", {"transaction_id": "TXN-NOPE"})

    result = _run(go())
    assert result.is_error
    assert "Unknown transaction_id: TXN-NOPE" in result.content[0].text
