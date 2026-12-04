# FastAPI 应用入口:挂用户端路由 + 管理端路由 + WebSocket + 静态页
import uvicorn
from fastapi import FastAPI

from admin.admin_routes import admin_router
from routes import router

app = FastAPI(title="MindCare 心语 - 智能心理咨询问答系统")

# 用户端(含 /health、静态页与 WebSocket)
app.include_router(router)
# 管理端
app.include_router(admin_router)


if __name__ == "__main__":
    # 启动后端服务,reload 仅开发用
    uvicorn.run("app:app", host="0.0.0.0", port=8000)
