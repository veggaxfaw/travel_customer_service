"""百炼 WebSearch MCP 客户端（联网搜索增强通道）。

沿用上个项目做法：使用 openai-agents 的 MCPServerStreamableHttp 连接
MCP_DASHSCOPE_BASE_URL（Authorization: Bearer OPENAI_API_KEY），调用工具
bailian_web_search(query, count=5)，解析返回 JSON 里的 pages，输出
[{title, url, snippet}]（过滤空 snippet）。

容错：未配置/未安装 openai-agents/调用异常时返回空列表（节点层还会再捕获一次），
联网只是增强召回，不影响知识库问答主链路。
"""
from __future__ import annotations

import json

from config.mcp_config import McpConfig, load_mcp_config
from utils.logger import get_logger

logger = get_logger("utils.mcp")


class BailianWebSearchMCP:
    def __init__(self, config: McpConfig | None = None):
        self.config = config or load_mcp_config()

    @property
    def configured(self) -> bool:
        return self.config.configured

    async def search(self, query: str, timeout: int | None = None) -> list[dict]:
        if not self.config.configured:
            return []
        try:
            from agents.mcp import MCPServerStreamableHttp
        except ImportError as exc:
            logger.warning("未安装 openai-agents，跳过 Web 搜索：%s", exc)
            return []
        effective_timeout = timeout or self.config.timeout
        server = MCPServerStreamableHttp(
            name="search_mcp",
            params={
                "url": self.config.base_url,
                "headers": {"Authorization": f"Bearer {self.config.api_key}"},
                "timeout": effective_timeout,
            },
            cache_tools_list=True,
            max_retry_attempts=3,
        )
        try:
            await server.connect()
            result = await server.call_tool(
                tool_name=self.config.tool_name,
                arguments={"query": query, "count": 5},
            )
        finally:
            try:
                await server.cleanup()
            except Exception:
                pass
        pages: list[dict] = []
        try:
            text = ""
            if getattr(result, "content", None):
                text = getattr(result.content[0], "text", "") or ""
            elif isinstance(result, dict):
                text = result.get("text", "")
            data = json.loads(text) if text else {}
            pages = data.get("pages") or []
        except Exception as exc:
            logger.warning("解析 Web 搜索结果失败：%s", exc)
            return []
        docs = []
        for item in pages:
            snippet = str(item.get("snippet") or "").strip()
            if not snippet:
                continue
            docs.append({
                "title": str(item.get("title") or "").strip(),
                "url": str(item.get("url") or "").strip(),
                "snippet": snippet,
            })
        return docs


_mcp_client: BailianWebSearchMCP | None = None


def get_mcp_client() -> BailianWebSearchMCP:
    global _mcp_client
    if _mcp_client is None:
        _mcp_client = BailianWebSearchMCP()
    return _mcp_client
