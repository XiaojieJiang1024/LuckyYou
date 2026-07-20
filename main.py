from agent import run_agent
from datetime import date

if __name__ == "__main__":
    today = date.today()
    query = f"今天是 {today.year}年{today.month}月{today.day}日，帮我查一下今天的农历日期和黄历注意事项"

    print(f"用户：{query}\n")
    print("助手：")
    run_agent(query)