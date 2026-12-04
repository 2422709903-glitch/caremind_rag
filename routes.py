# 用户端 HTTP API + WebSocket 流式问答(协议与 Task 13 计划一致)
import asyncio
import json
import threading
import time
import uuid

from fastapi import APIRouter, WebSocket
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

from base.config import config
from base.logger import logger
from db.mysql_client import MySQLClient
from db.redis_client import RedisClient
from pipeline.faq_chain import FAQChain
from pipeline.intent import IntentClassifier
from pipeline.qa_pipeline import QAPipeline
from pipeline.strategy import StrategySelector
from rag.vector_store import VectorStore

router = APIRouter()

# 全局单例(首次 import 加载 BGE-M3/精排/BERT 模型,约 30-90 秒,启动日志已说明)
logger.info("初始化问答管线(加载模型,可能需要 30-90 秒)...")
_pipeline = QAPipeline(
    mysql_client=MySQLClient(),
    redis_client=RedisClient(),
    vector_store=VectorStore(),
    intent_classifier=IntentClassifier(),
    faq_chain=None,  # 在下方绑定(依赖 redis_client)
    strategy_selector=StrategySelector(),
)
_pipeline.faq_chain = FAQChain(_pipeline.mysql_client, _pipeline.redis_client)
logger.info("问答管线初始化完成")


# LLM 健康探测缓存(避免每次 /health 都花一次 API 调用)
_llm_probe = {"ts": 0.0, "ok": False}
_LLM_PROBE_TTL = 60


def _llm_healthy():
    from helper import call_llm
    now = time.time()
    if now - _llm_probe["ts"] < _LLM_PROBE_TTL:
        return _llm_probe["ok"]
    try:
        reply = call_llm("回复:好", temperature=0)
        ok = bool(reply) and "错误" not in reply
    except Exception:
        ok = False
    _llm_probe.update(ts=now, ok=ok)
    return ok


# ---------- 页面与健康检查 ----------
def get_index():
    import os
    from base.config import config as cfg
    return FileResponse(os.path.join(cfg.PROJECT_ROOT, "static", "index.html"))


@router.get("/")
def index():
    return get_index()


@router.get("/admin")
def admin_page():
    import os
    return FileResponse(os.path.join(config.PROJECT_ROOT, "static", "admin.html"))


@router.get("/health")
def health():
    result = {"status": "ok", "mysql": False, "redis": False, "milvus": False, "llm": False}
    try:
        _pipeline.mysql_client.execute("SELECT 1")
        result["mysql"] = True
    except Exception as e:
        logger.error(f"MySQL 健康检查失败: {e}")
    try:
        result["redis"] = _pipeline.redis_client.client.ping()
    except Exception as e:
        logger.error(f"Redis 健康检查失败: {e}")
    try:
        result["milvus"] = _pipeline.vector_store.count() >= 0
    except Exception as e:
        logger.error(f"Milvus 健康检查失败: {e}")
    result["llm"] = _llm_healthy()
    result["status"] = "ok" if all(result[k] for k in ("mysql", "redis", "milvus")) else "degraded"
    return result


# ---------- 会话管理 ----------
@router.post("/api/create_session")
def create_session():
    return {"session_id": str(uuid.uuid4())}


@router.get("/api/sessions")
def get_sessions():
    sessions = _pipeline.mysql_client.get_sessions()
    return {"sessions": sessions}


@router.get("/api/history/{session_id}")
def get_history(session_id: str):
    history = _pipeline.mysql_client.get_session_messages(session_id)
    return {"session_id": session_id, "history": history}


@router.delete("/api/history/{session_id}")
def clear_history(session_id: str):
    _pipeline.mysql_client.delete_session(session_id)
    return {"session_id": session_id, "message": "已清除"}


# ---------- 问答 ----------
class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    audience: Optional[str] = "public"


@router.post("/api/query")
def query(request: QueryRequest):
    """非流式兜底接口(联调/测试用,前端走 WebSocket)"""
    session_id = request.session_id or str(uuid.uuid4())
    return _pipeline.answer(request.question, session_id, request.audience or "public")


@router.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    """流式问答:收 {type:question} → 推 intent/token/sources/done;收 {type:stop} 中断"""
    await websocket.accept()
    await websocket.send_json({"type": "connected"})

    incoming = asyncio.Queue()

    async def receiver():
        while True:
            try:
                message = await websocket.receive_json()
            except Exception:
                break
            await incoming.put(message)

    recv_task = asyncio.create_task(receiver())
    try:
        while True:
            message = await incoming.get()
            if message.get("type") != "question":
                continue
            question = (message.get("question") or "").strip()
            session_id = message.get("session_id") or str(uuid.uuid4())
            audience = message.get("audience") or "public"
            if not question:
                await websocket.send_json({"type": "error", "message": "问题不能为空"})
                continue

            send_queue = asyncio.Queue()
            stop_event = threading.Event()
            loop = asyncio.get_running_loop()

            # 生成在工作线程执行,避免阻塞事件循环(评审 C1):
            # 其他连接(包括别人的危机响应)不再被一次生成卡住
            def producer():
                try:
                    for event in _pipeline.answer_stream(question, session_id, audience,
                                                         stop_event=stop_event):
                        loop.call_soon_threadsafe(send_queue.put_nowait, event)
                except Exception as e:
                    logger.error(f"生成线程异常: {e}")
                    loop.call_soon_threadsafe(
                        send_queue.put_nowait,
                        {"type": "error", "message": "抱歉,服务暂时不可用,请稍后重试。"})

            threading.Thread(target=producer, daemon=True).start()

            done = False
            while not done:
                event_task = asyncio.create_task(send_queue.get())
                stop_task = asyncio.create_task(incoming.get())
                await asyncio.wait({event_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
                if stop_task.done():
                    message = stop_task.result()
                    event_task.cancel()
                    if message.get("type") == "stop":
                        # 置位后生成线程在下一个 token 边界退出并推送 done(stopped)
                        stop_event.set()
                    # 生成中的其他消息(前端不会发)忽略
                    continue
                stop_task.cancel()
                event = event_task.result()
                await websocket.send_json(event)
                if event["type"] in ("done", "error"):
                    done = True
    except Exception as e:
        logger.error(f"WebSocket 连接异常: {e}")
    finally:
        recv_task.cancel()
        try:
            await websocket.close()
        except Exception:
            pass
