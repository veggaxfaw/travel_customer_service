"""DashScope TextReRank 重排（qwen3-rerank）。"""
from __future__ import annotations

import asyncio

from config.reranker_config import RerankerConfig, load_reranker_config
from utils.logger import get_logger

logger = get_logger("utils.reranker")


class DashScopeReranker:
    def __init__(self, config: RerankerConfig | None = None):
        self.config = config or load_reranker_config()

    @property
    def configured(self) -> bool:
        return self.config.configured

    def _rerank_sync(self, query: str, documents: list[str]) -> list[float]:
        import dashscope

        response = dashscope.TextReRank.call(
            model=self.config.model,
            api_key=self.config.api_key,
            query=query,
            documents=documents,
            instruct=self.config.instruct,
            top_n=len(documents),
        )
        status_code = response.get("status_code") if hasattr(response, "get") else None
        if status_code != 200:
            message = response.get("message") if hasattr(response, "get") else str(response)
            raise RuntimeError(f"DashScope rerank 调用失败: {message}")
        scores = [0.0] * len(documents)
        for item in (response.get("output") or {}).get("results") or []:
            scores[int(item.get("index"))] = float(item.get("relevance_score", 0.0))
        return scores

    async def rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        if not candidates:
            return []
        documents = [str(c.get("content") or c.get("snippet") or "") for c in candidates]
        scores = await asyncio.to_thread(self._rerank_sync, query, documents)
        scored = [{**c, "rerank_score": s} for c, s in zip(candidates, scores)]
        return sorted(scored, key=lambda x: x["rerank_score"], reverse=True)
