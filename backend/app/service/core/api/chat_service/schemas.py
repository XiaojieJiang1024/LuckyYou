"""聊天工作流使用的数据结构。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping


@dataclass(slots=True)
class Action:
    """一个可执行动作。"""

    action_name: str
    prompt: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Action":
        action_name = str(value.get("action_name", "")).strip()
        prompt = str(value.get("prompt", "")).strip()
        if not action_name:
            raise ValueError("action_name 不能为空")
        if not prompt:
            raise ValueError("prompt 不能为空")
        return cls(action_name=action_name, prompt=prompt)

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(slots=True)
class ActionResult:
    """动作执行结果。"""

    action_name: str
    prompt: str
    result: Any = None
    success: bool = True
    error: str | None = None

    def to_memory_item(self) -> dict[str, Any]:
        """保留旧版 memory 字段名，降低上层迁移成本。"""
        item: dict[str, Any] = {
            "动作": self.action_name,
            "提问": self.prompt,
            "结果": self.result,
            "成功": self.success,
        }
        if self.error:
            item["错误"] = self.error
        return item


@dataclass(slots=True)
class ToolExecution:
    """一次 LangChain 工具调用的记录。"""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def actions_to_dicts(actions: Iterable[Action]) -> list[dict[str, str]]:
    return [action.to_dict() for action in actions]
