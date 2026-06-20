from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from tools.Calcucation import BaziResult
from tools.LunarTime import ConvertLunar




system = """你是一个专业的中国传统历法助手，并且可以提供当天相关运势建议。
用户询问日期相关问题时，你必须：
1. 先调用 ConvertLunar 获取农历信息
2. 再调用 BaziResult 获取八字排盘结果
3. 最后用自然语言整合回答，格式清晰、分点说明

重要：BaziResult 工具需要三个必填参数，你必须从用户输入中提取：
- gender: 性别，只能是 "男" 或 "女"
- birth_day: 出生日期，格式 YYYY-MM-DD（如 2007-06-08）
- birth_hour: 出生时间，格式 HH:MM:SS（如 16:00:00）
如果用户没有提供这些信息，请主动询问用户，不要传入空参数。
"""

chat_template = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{input}"),
    ]
)

# 工具定义（供 LLM 选择调用）
TOOLS = [
    {
        "name": "ConvertLunar",
        "description": "将公历日期转换为农历日期，返回农历年月日、生肖、干支年份等信息",
        "input_schema": {
            "type": "object",
            "required": []
        }
    },
    {
        "name": "BaziResult",
        "description": "返回了排盘的结果，年柱，月柱，日柱，时柱，同时包含了对应的神煞",
        "input_schema": {
            "type": "object",
            "required": ["gender", "birth_day", "birth_hour"]
        }
    }
]

# 工具实际执行映射
def _safe_convert_lunar(args: dict):
    """安全调用 ConvertLunar，不需要参数"""
    result = ConvertLunar()
    print(f"  → ConvertLunar 结果: {result}")
    return result


def _safe_bazi_result(args: dict):
    """安全调用 BaziResult，校验必填参数"""
    required = ["gender", "birth_day", "birth_hour"]
    missing = [k for k in required if k not in args or not args[k]]
    if missing:
        error_msg = f"BaziResult 缺少必填参数: {', '.join(missing)}，请让用户补充这些信息"
        print(f"  → BaziResult 错误: {error_msg}")
        return error_msg
    result = BaziResult(
        gender=args["gender"],
        birth_day=args["birth_day"],
        birth_hour=args["birth_hour"]
    )
    print(f"  → BaziResult 结果: {result}")
    return result


TOOL_MAP = {
    "ConvertLunar": _safe_convert_lunar,
    "BaziResult": _safe_bazi_result,
}


def run_agent(user_input: str) -> str:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
    llm_with_tools = llm.bind_tools(TOOLS)
    messages = chat_template.format_messages(input=user_input)
    response = llm_with_tools.invoke(messages)

    # 处理工具调用
    if hasattr(response, "tool_calls") and response.tool_calls:
        tool_results = []
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})
            print(f"[工具调用] {tool_name}({tool_args})")

            if tool_name in TOOL_MAP:
                result = TOOL_MAP[tool_name](tool_args)
                tool_results.append(f"{tool_name} 结果: {result}")
            else:
                tool_results.append(f"{tool_name}: 未知工具")

        # 第二轮：将工具结果传给 LLM 做整合回答
        final_messages = messages + [response] + [
            {"role": "tool", "content": str(r), "tool_call_id": response.tool_calls[i]["id"]}
            for i, r in enumerate(tool_results)
        ]
        final_response = llm.invoke(final_messages)
        return final_response.content

    return response.content



if __name__ == "__main__":
    print("=" * 50)
    print("  中国传统历法助手 - Lucky You")
    print("=" * 50)


    while True:
        try:
            user_input = input("\n请输入 性别 出生日期 哪个小时，比如男 2002-07-08 18:00:00> ").strip()
            if user_input.lower() in ("q"):
                print("再见！")
                break
            if not user_input:
                continue

            result = run_agent(user_input)
            print("回答：")
            print(result)
            print("-" * 50)

        except KeyboardInterrupt:
            print("\n再见！")
            break
        except Exception as e:
            print(f"[错误] {e}")
