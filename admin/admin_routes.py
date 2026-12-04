# 管理端 API(PRD 第 3 章):登录 / FAQ 管理 / 文档管理 / 状态监控 / 意图类别 / 审计
# 认证:X-Admin-Token 头 → Redis admin:token:{token}(TTL 24h);全部写操作写审计日志
import os
import uuid

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from pydantic import BaseModel
from typing import Optional

from base.config import config
from base.logger import logger
from db.mysql_client import MySQLClient
from db.redis_client import RedisClient
from pipeline.faq_chain import FAQChain

admin_router = APIRouter(prefix="/api/admin")

TOKEN_TTL = 24 * 3600

def _invalidate_faq_caches():
    """FAQ 变更后失效运行中服务链路的缓存与 BM25 索引(评审 I1:必须作用于 serving 实例)。
    延迟 import 避免与 routes 的循环依赖;服务进程内 routes 已加载,复用其单例。"""
    try:
        from routes import _pipeline
        _pipeline.faq_chain.invalidate_cache()  # 清 Redis faq:* 并重建内存 BM25 索引
    except Exception as e:
        logger.error(f"FAQ 缓存失效失败: {e}")
        # 兜底:独立实例清 Redis 键(内存索引无法触及,但答案缓存会清掉)
        try:
            FAQChain(MySQLClient(), RedisClient()).invalidate_cache()
        except Exception as e2:
            logger.error(f"FAQ 缓存兜底失效也失败: {e2}")


def require_admin(x_admin_token: Optional[str] = Header(default=None)):
    if not x_admin_token:
        raise HTTPException(status_code=401, detail="未登录")
    username = RedisClient().get(f"admin:token:{x_admin_token}")
    if not username:
        raise HTTPException(status_code=401, detail="登录已过期,请重新登录")
    return username


# ---------- 登录 ----------
class LoginRequest(BaseModel):
    username: str
    password: str


@admin_router.post("/login")
def login(request: LoginRequest):
    mysql_client = MySQLClient()
    role = mysql_client.verify_admin(request.username, request.password)
    if not role:
        raise HTTPException(status_code=401, detail="账号或密码错误")
    token = str(uuid.uuid4())
    RedisClient().set(f"admin:token:{token}", request.username, ex=TOKEN_TTL)
    mysql_client.add_audit(request.username, "admin_login", request.username, "管理端登录")
    return {"token": token, "role": role}


# ---------- FAQ 管理 ----------
@admin_router.get("/faq")
def list_faqs(review_status: Optional[str] = None, username: str = Depends(require_admin)):
    return {"faqs": MySQLClient().list_faqs(review_status)}


class FAQCreate(BaseModel):
    faq_id: str
    question: str
    answer: str
    category: Optional[str] = ""
    tags: Optional[str] = ""
    intent: Optional[str] = ""
    audience: Optional[str] = "public"
    source_type: Optional[str] = "manual"
    source_id: Optional[str] = ""
    review_status: Optional[str] = "pending"
    is_crisis_related: Optional[int] = 0
    frequency_score: Optional[int] = 0
    license_note: Optional[str] = ""


@admin_router.post("/faq")
def create_faq(request: FAQCreate, username: str = Depends(require_admin)):
    mysql_client = MySQLClient()
    if not request.question.strip() or not request.answer.strip():
        raise HTTPException(status_code=400, detail="问题与答案不能为空")
    if mysql_client.faq_exists(request.faq_id):
        raise HTTPException(status_code=400, detail=f"faq_id 已存在: {request.faq_id}")
    mysql_client.insert_faq(request.model_dump())
    _invalidate_faq_caches()
    mysql_client.add_audit(username, "faq_create", request.faq_id, request.question)
    return {"faq_id": request.faq_id, "message": "已创建"}


@admin_router.put("/faq/{faq_id}")
def update_faq(faq_id: str, fields: dict, username: str = Depends(require_admin)):
    mysql_client = MySQLClient()
    if not mysql_client.faq_exists(faq_id):
        raise HTTPException(status_code=404, detail="FAQ 不存在")
    mysql_client.update_faq(faq_id, fields)
    _invalidate_faq_caches()
    mysql_client.add_audit(username, "faq_update", faq_id, str(fields))
    return {"faq_id": faq_id, "message": "已更新"}


@admin_router.delete("/faq/{faq_id}")
def delete_faq(faq_id: str, username: str = Depends(require_admin)):
    mysql_client = MySQLClient()
    if not mysql_client.faq_exists(faq_id):
        raise HTTPException(status_code=404, detail="FAQ 不存在")
    mysql_client.delete_faq(faq_id)
    _invalidate_faq_caches()
    mysql_client.add_audit(username, "faq_delete", faq_id, "")
    return {"faq_id": faq_id, "message": "已删除"}


# ---------- 文档管理 ----------
@admin_router.get("/documents")
def list_documents(username: str = Depends(require_admin)):
    return {"documents": MySQLClient().list_documents()}


@admin_router.post("/documents/reindex")
def reindex_documents(body: dict, username: str = Depends(require_admin)):
    """重新索引:传 doc_id 单文档,否则全量重灌"""
    from ingestion.ingest_documents import ingest_md_files, ingest_single_file
    doc_id = (body or {}).get("doc_id")
    if doc_id:
        # 用元数据里记录的真实路径(支持上传的 docx/pdf),不再猜测 .md 后缀
        doc = MySQLClient().get_document(doc_id)
        path = (doc or {}).get("file_path") or os.path.join(config.DATA_DIR, f"{doc_id}.md")
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail=f"文档文件不存在: {path}")
        result = ingest_single_file(path)
        MySQLClient().add_audit(username, "doc_reindex", doc_id, str(result))
        return result
    result = ingest_md_files(config.DATA_DIR)
    MySQLClient().add_audit(username, "doc_reindex_all", "data/", str(result))
    return result


@admin_router.post("/documents/upload")
async def upload_document(file: UploadFile = File(...), username: str = Depends(require_admin)):
    # 评审 I2:文件名只取 basename 并做字符白名单,防路径穿越/任意文件写入
    import re
    filename = os.path.basename(file.filename or "")
    if not re.fullmatch(r"[\w一-鿿.-]+", filename or ""):
        raise HTTPException(status_code=400, detail="文件名含非法字符")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".md", ".docx", ".pdf"):
        raise HTTPException(status_code=400, detail="仅支持 .md / .docx / .pdf")
    path = os.path.join(config.DATA_DIR, filename)
    with open(path, "wb") as f:
        f.write(await file.read())
    from ingestion.ingest_documents import ingest_single_file
    try:
        result = ingest_single_file(path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"入库失败: {e}")
    MySQLClient().add_audit(username, "doc_upload", filename, str(result))
    return result


@admin_router.put("/documents/{doc_id}")
def update_document(doc_id: str, fields: dict, username: str = Depends(require_admin)):
    """文档元数据/审核状态更新(PRD 3.3/3.5):审核状态变更联动向量增删"""
    from ingestion.ingest_documents import ingest_single_file
    from rag.vector_store import VectorStore
    mysql_client = MySQLClient()
    doc = mysql_client.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    allowed = {"title", "category", "audience", "review_status"}
    updates = {k: v for k, v in (fields or {}).items() if k in allowed}
    if not updates:
        raise HTTPException(status_code=400, detail="无可更新字段")
    new_status = updates.get("review_status", doc["review_status"])
    old_status = doc["review_status"]
    mysql_client.update_document(doc_id, updates)
    if new_status != old_status:
        if new_status == "approved":
            # 恢复可见:重新入库(按存储路径,幂等)
            path = doc.get("file_path")
            if path and os.path.exists(path):
                ingest_single_file(path)
                mysql_client.update_document(doc_id, {"index_status": "indexed"})
            else:
                mysql_client.update_document(doc_id, {"index_status": "pending"})
        else:
            # 撤下审核:删除向量,标记未索引
            VectorStore().delete_by_doc_id(doc_id)
            mysql_client.update_document(doc_id, {"index_status": "pending"})
    mysql_client.add_audit(username, "doc_update", doc_id, str(updates))
    return {"doc_id": doc_id, "message": "已更新"}


@admin_router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, username: str = Depends(require_admin)):
    from ingestion.ingest_documents import delete_document as _delete
    if not MySQLClient().get_document(doc_id):
        raise HTTPException(status_code=404, detail="文档不存在")
    _delete(doc_id)
    MySQLClient().add_audit(username, "doc_delete", doc_id, "")
    return {"doc_id": doc_id, "message": "已删除(向量 + 元数据)"}


# ---------- 状态监控 ----------
@admin_router.get("/status")
def status(username: str = Depends(require_admin)):
    from routes import health
    return health()


# ---------- 意图类别 ----------
@admin_router.get("/intents")
def list_intents(username: str = Depends(require_admin)):
    return {"intents": MySQLClient().get_intent_categories()}


@admin_router.put("/intents/{code}")
def update_intent(code: str, fields: dict, username: str = Depends(require_admin)):
    mysql_client = MySQLClient()
    if not any(i["code"] == code for i in mysql_client.get_intent_categories()):
        raise HTTPException(status_code=404, detail="意图类别不存在")
    mysql_client.update_intent_category(code, fields)
    mysql_client.add_audit(username, "intent_update", code, str(fields))
    return {"code": code, "message": "已更新"}


# ---------- 审计日志 ----------
@admin_router.get("/audit")
def list_audit(username: str = Depends(require_admin)):
    return {"audit": MySQLClient().list_audit(limit=100)}
