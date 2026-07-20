import os

from fastapi import FastAPI
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware
from backend.app.router import history_rt, ai_serarch_rt, chat_rt
root_path = os.getenv("ROOT_PATH", "http://localhost:8000")

app = FastAPI(root_path=root_path)



app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有源，生产环境中应该设置具体的源
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有方法
    allow_headers=["*"],  # 允许所有头
)

app.include_router(chat_rt.router)
app.include_router(history_rt.router)
app.include_router(ai_serarch_rt.router)
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# from backend.app.tools.LunarTime import ConvertLunar
#
# result = ConvertLunar()
# print(f"  → ConvertLunar 结果: {result}")