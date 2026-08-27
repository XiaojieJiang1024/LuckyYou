from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletion


class OpenAIChat:
    """统一普通补全、JSON 补全与真正的流式输出。"""


    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        # 优先级：
        # 函数参数 > API2D_API_KEY > OPENAI_API_KEY
        resolved_api_key = (
            api_key
            or os.getenv("API2D_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )

        if not resolved_api_key:
            raise ValueError(
                "未找到 API Key，请传入 api_key，"
                "或设置 API2D_API_KEY 环境变量。"
            )

        resolved_base_url = (
            base_url
            or os.getenv("OPENAI_BASE_URL")

        )

        resolved_model = (
            model
            or os.getenv("OPENAI_MODEL")
        )

        self.client = OpenAI(
            api_key=resolved_api_key,
            base_url=resolved_base_url,
        )
        self.model = resolved_model

    def chat(
        self,
        prompt: str,
        stream: bool = False,
        *,
        system_prompt: str | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> str | Iterator[str]:
        """执行聊天补全。

        stream=False：返回完整字符串。
        stream=True：返回文本增量迭代器。
        """
        if stream:
            return self.stream_chat(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
            )

        request: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "stream": False,
        }

        if response_format is not None:
            request["response_format"] = response_format

        if temperature is not None:
            request["temperature"] = temperature

        response = self.client.chat.completions.create(**request)
        return self.filter_result(response)

    def stream_chat(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """逐块返回模型生成的文本。"""
        request: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(prompt, system_prompt),
            "stream": True,
        }

        if temperature is not None:
            request["temperature"] = temperature

        response = self.client.chat.completions.create(**request)

        for chunk in response:
            if not chunk.choices:
                continue

            content = chunk.choices[0].delta.content
            if content:
                yield content

    def chat_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """请求并解析 JSON 对象。

        如果兼容服务不支持 response_format，则自动移除该参数重试。
        同时兼容模型返回 Markdown JSON 代码块的情况。
        """
        json_instruction = (
            "请只返回一个合法的 JSON 对象，不要输出解释文字，"
            "也不要使用 Markdown 代码块。"
        )

        if system_prompt:
            json_system_prompt = f"{system_prompt}\n\n{json_instruction}"
        else:
            json_system_prompt = json_instruction

        # 默认请求 JSON Object 模式。
        actual_response_format = response_format or {
            "type": "json_object"
        }

        try:
            raw = self.chat(
                prompt,
                system_prompt=json_system_prompt,
                response_format=actual_response_format,
            )
        except Exception:
            # 部分 OpenAI 兼容服务不支持 response_format。
            raw = self.chat(
                prompt,
                system_prompt=json_system_prompt,
            )

        if not isinstance(raw, str):
            raise TypeError("chat_json 收到非字符串响应")

        text = self._strip_code_fence(raw)

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"模型返回的内容不是合法 JSON：{text}"
            ) from exc

        if not isinstance(data, dict):
            raise TypeError("JSON 顶层必须是对象")

        return data

    @staticmethod
    def filter_result(response: str | ChatCompletion) -> str:
        """从 ChatCompletion 中提取最终文本。"""
        if isinstance(response, str):
            return response.strip()

        if not response.choices:
            return ""

        return (response.choices[0].message.content or "").strip()

    @staticmethod
    def _build_messages(
        prompt: str,
        system_prompt: str | None,
    ) -> list[dict[str, str]]:
        if not prompt or not prompt.strip():
            raise ValueError("prompt 不能为空")

        messages: list[dict[str, str]] = []

        if system_prompt and system_prompt.strip():
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt.strip(),
                }
            )

        messages.append(
            {
                "role": "user",
                "content": prompt.strip(),
            }
        )

        return messages

    @staticmethod
    def _strip_code_fence(value: str) -> str:
        """移除 ```json ... ``` 或 ``` ... ``` 包裹。"""
        text = value.strip()

        if not text.startswith("```"):
            return text

        lines = text.splitlines()

        if lines:
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        return "\n".join(lines).strip()

    def close(self) -> None:
        """关闭底层 HTTP 客户端。"""
        self.client.close()

    def __enter__(self) -> OpenAIChat:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


