"""DashScope（OpenAI 兼容接口）异步 LLM / VL 客户端。

只负责协议适配，不包含业务 Prompt（Prompt 在 processor/query_processor/prompt 中）：
    OpenAIChatClient.chat(messages, json_mode=False)  : 同步返回一段文本；json_mode 请求 JSON 输出，
                                                        模型不支持 response_format 时自动去掉重试一次
    OpenAIChatClient.chat_stream(messages)             : 异步生成器，逐 token 产出（用于答案/陪聊/摘要）
    OpenAIChatClient.describe(image_bytes, prompt)     : VL 模型图片理解（base64 data URL 传入图片）
get_llm_client()/get_vl_client() 返回进程内单例；未配置真实 Key 时只在真正调用时报错，
不影响服务启动与测试（测试注入 FakeLLM）。
"""
from __future__ import annotations

import base64
from typing import Any, AsyncIterator

from config.lm_config import LMConfig, load_lm_config
from utils.logger import get_logger

logger = get_logger("utils.llm")


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return "" if content is None else str(content)


class OpenAIChatClient:
    """封装 openai.AsyncOpenAI，提供 chat/chat_stream。"""

    def __init__(self, config: LMConfig | None = None):
        self.config = config or load_lm_config()
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("缺少依赖 openai，请执行 pip install -r requirements.txt") from exc
            if not self.config.configured:
                raise RuntimeError("OPENAI_API_KEY 未配置或仍为占位符")
            self._client = AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout,
            )
        return self._client

    async def chat(self, messages: list[dict] | str, *, json_mode: bool = False, model: str | None = None) -> str:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        kwargs: dict[str, Any] = {
            "model": model or self.config.llm_model,
            "messages": messages,
            "temperature": self.config.temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        client = self._get_client()
        try:
            resp = await client.chat.completions.create(**kwargs)
        except Exception:
            if not json_mode:
                raise
            # 部分模型不支持 response_format，降级重试一次
            kwargs.pop("response_format", None)
            resp = await client.chat.completions.create(**kwargs)
        return _content_to_text(resp.choices[0].message.content).strip()

    async def chat_stream(self, messages: list[dict] | str, *, model: str | None = None) -> AsyncIterator[str]:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        client = self._get_client()
        stream = await client.chat.completions.create(
            model=model or self.config.llm_model,
            messages=messages,
            temperature=self.config.temperature,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = _content_to_text(chunk.choices[0].delta.content)
            if delta:
                yield delta

    async def describe(self, image_bytes: bytes, prompt: str, *, model: str | None = None) -> str:
        """VL 模型图片理解：图片以 base64 data URL 传入。"""
        b64 = base64.b64encode(image_bytes).decode("ascii")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ]
        client = self._get_client()
        resp = await client.chat.completions.create(
            model=model or self.config.vl_model,
            messages=messages,
            temperature=0.1,
        )
        return _content_to_text(resp.choices[0].message.content).strip().replace("\n", " ")


_llm_client: OpenAIChatClient | None = None


def get_llm_client() -> OpenAIChatClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = OpenAIChatClient()
    return _llm_client


def get_vl_client() -> OpenAIChatClient:
    return get_llm_client()
