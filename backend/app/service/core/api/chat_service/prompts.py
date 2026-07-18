"""集中管理提示词，避免业务代码中散落大段字符串。"""

from __future__ import annotations

import json
from typing import Any


BAZI_AGENT_SYSTEM_PROMPT = """你是一个中国传统历法与八字排盘助手。

处理出生信息相关问题时：
1. 从用户输入中提取 gender、birth_day、birth_hour。
2. gender 只能为“男”或“女”。
3. birth_day 使用 YYYY-MM-DD；birth_hour 使用 HH:MM:SS。
4. 信息不完整时，直接说明缺少哪些字段，不要构造空参数调用工具。
5. 信息完整时，先调用 ConvertLunar，再调用 BaziResult。
6. 工具执行后，用清晰、克制的语言整理结果，并注明传统命理内容仅供文化研究或娱乐参考。
"""


DITIAN_SUI_REFERENCE = """甲木参天，脱胎要火。春不容金，秋不容土。
火炽乘龙，水宕骑虎。地润天和，植立千古。
乙木虽柔，刲羊解牛。怀丁抱丙，跨凤乘猴。
虚湿之地，骑马亦忧。藤萝系甲，可春可秋。
丙火猛烈，欺霜侮雪。能煅庚金，逢辛反怯。
土众成慈，水猖显节。虎马犬乡，甲来有殃。
丁火柔中，内性昭融。抱乙而孝，合壬而忠。
旺而不烈，衰而不穷，如有嫡母，可秋可冬。
戊土固重，既中且正。静翕动辟，万物司命。
水润物生，火燥物病。若在艮坤，怕冲宜静。
己土卑湿，中正蓄藏。不愁木盛，不畏水狂。
火少火晦，金多金光。若要物旺，宜助宜帮。
庚金带煞，刚健为最。得水而清，得火而锐。
土润则生，土燥则脆。能赢甲兄，输于乙妹。
辛金软弱，温润而清。畏土之叠，乐水之盈。
可扶社稷，能救生灵。热则喜母，寒则喜丁。
壬水通河，能泄金气，刚中之德，周流不滞。
通根透癸，冲天奔地。化则有情，从则相济。
癸水至弱，达于天津。得龙而运，功化斯神。
不愁火土，不论庚辛。合戊见火，化象斯真。"""


def build_session_name_prompt(user_question: str) -> str:
    return f"""请根据用户提问生成一个简洁、准确的中文会话名称。
只返回 JSON，不要添加 Markdown 代码块。

用户提问：{user_question}

返回格式：
{{"session_name": "会话名称"}}
"""


def build_plan_prompt(user_query: str) -> str:
    return f"""你是聊天流程规划器。请根据用户问题生成需要执行的动作。

可用动作：
- 自动排盘：当问题包含出生日期、出生时间、性别或明确要求八字排盘时使用。prompt 应保留用户原始出生信息。
- 本地文档搜索：当需要从《三命通会》等本地资料查找案例时使用。prompt 应是适合检索的简短关键词。

规则：
1. 只返回 JSON，不要返回解释或 Markdown。
2. 没有合适动作时返回空数组。
3. 同一个动作可以有多个 prompts。
4. 不要虚构用户未提供的出生信息。

返回格式：
{{
  "actions": [
    {{"action_name": "自动排盘", "prompts": ["原始问题"]}},
    {{"action_name": "本地文档搜索", "prompts": ["检索词"]}}
  ]
}}

用户问题：{user_query}
"""


def build_reflection_prompt(user_query: str, memory: list[dict[str, Any]]) -> str:
    memory_json = json.dumps(memory, ensure_ascii=False, default=str)
    return f"""请作为审阅者检查当前八字分析材料是否完整、是否存在互相矛盾或无依据的推断。
输出一段简洁的审阅意见，指出最终回答应保留、修正或弱化的内容。不要重新调用工具。

用户问题：
{user_query}

已执行动作与结果：
{memory_json}

传统参考：
{DITIAN_SUI_REFERENCE}
"""


def build_final_prompt(
    user_query: str,
    memory: list[dict[str, Any]],
    reflection: str,
) -> str:
    memory_json = json.dumps(memory, ensure_ascii=False, default=str)
    return f"""你是一个严谨的传统命理内容整理助手。请根据用户问题、工具结果和审阅意见生成最终回答。

要求：
1. 先复述关键出生信息或明确指出缺失信息。
2. 只依据工具结果与检索材料分析，不要虚构排盘数据。
3. 可讨论五行、喜忌、六亲、大运、读书倾向等传统命理主题，但不应作确定性承诺。
4. 若材料不足，明确说明不能完成哪些判断，并告诉用户需要补充什么。
5. 重点年份只能在已有排盘或大运信息支持时提出。
6. 格式清晰，使用小标题；结尾注明“传统命理内容仅供文化研究或娱乐参考”。

用户问题：
{user_query}

工具与检索结果：
{memory_json}

审阅意见：
{reflection}
"""
