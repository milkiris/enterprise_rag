import pytest

from mcp_adapter.server import invoke_existing_tool


@pytest.mark.asyncio
async def test_mcp_search_knowledge_base():

    result = await invoke_existing_tool(
        "search_knowledge_base",
        {
            "query": "annual leave policy",
            "top_k": 5,
        },
    )

    assert isinstance(result, dict)
    assert "results" in result
    assert len(result["results"]) > 0