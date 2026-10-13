from mcp.server.fastmcp import FastMCP

from tools.base import ToolError
from core.dependencies import tool_registry


mcp = FastMCP("Enterprise Knowledge Server")


async def invoke_existing_tool(
    tool_name: str,
    arguments: dict,
) -> dict:
    """
    Adapt existing BaseTool results to MCP.
    """

    result = await tool_registry.invoke(
        tool_name=tool_name,
        arguments=arguments,
    )

    if isinstance(result, ToolError):
        raise ValueError(
            f"{result.error_type}: {result.message}"
        )

    return result.model_dump(mode="json")


@mcp.tool()
async def search_knowledge_base(
    query: str,
    top_k: int = 5,
) -> dict:
    """
    Search the enterprise knowledge base
    for relevant document passages.
    """

    return await invoke_existing_tool(
        "search_knowledge_base",
        {
            "query": query,
            "top_k": top_k,
        },
    )


@mcp.tool()
async def list_documents() -> dict:
    """
    List documents available in the
    enterprise knowledge base.
    """

    return await invoke_existing_tool(
        "list_documents",
        {},
    )


@mcp.tool()
async def get_document_metadata(
    document_id: str,
) -> dict:
    """
    Retrieve metadata for a document
    using its document ID.
    """

    return await invoke_existing_tool(
        "get_document_metadata",
        {
            "document_id": document_id,
        },
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")