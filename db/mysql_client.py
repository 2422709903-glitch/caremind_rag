# MySQL 客户端:连接管理 + 会话/消息/FAQ/文档/危机资源/意图类别/审计/管理员 的 CRUD
# 线程安全:共享单例被 HTTP 线程池与 WS 工作线程并发使用(评审 C1),
# 所有 execute→fetch/commit 复合序列用 RLock 串行化;autocommit=True 保证即时可见
import hashlib
import json
import threading

import pymysql

from base.config import config
from base.logger import logger


class MySQLClient:
    def __init__(self):
        self.conn = pymysql.connect(
            host=config.MYSQL_HOST,
            port=config.MYSQL_PORT,
            user=config.MYSQL_USER,
            password=config.MYSQL_PASSWORD,
            database=config.MYSQL_DATABASE,
            charset="utf8mb4",
            autocommit=True,
        )
        self.cursor = self.conn.cursor(pymysql.cursors.DictCursor)
        self._lock = threading.RLock()
        logger.info("MySQL 数据库连接成功")

    # ---------- 基础操作(自带锁,公共方法外层再包一层保证复合操作原子性) ----------
    def execute(self, sql, params=None):
        with self._lock:
            self.cursor.execute(sql, params)

    def fetchall(self):
        with self._lock:
            return self.cursor.fetchall()

    def fetchone(self):
        with self._lock:
            return self.cursor.fetchone()

    def commit(self):
        with self._lock:
            self.conn.commit()

    # ---------- 会话 ----------
    def create_session(self, session_id):
        with self._lock:
            self.execute("INSERT IGNORE INTO sessions (id) VALUES (%s)", (session_id,))

    def get_sessions(self):
        with self._lock:
            self.execute(
                "SELECT id AS session_id, title, updated_at FROM sessions ORDER BY updated_at DESC")
            rows = self.fetchall()
        for row in rows:
            if row.get("updated_at"):
                row["updated_at"] = row["updated_at"].strftime("%Y-%m-%d %H:%M")
        return rows

    def update_session_title(self, session_id, title):
        with self._lock:
            self.execute(
                "UPDATE sessions SET title=%s, updated_at=NOW() WHERE id=%s", (title, session_id))

    def update_session_title_if_default(self, session_id, title):
        """仅当标题仍是默认值(首条消息)时更新,后续轮次不覆盖(计划 Task 12)"""
        with self._lock:
            self.execute(
                "UPDATE sessions SET title=%s, updated_at=NOW() WHERE id=%s AND title='新会话'",
                (title, session_id))

    def add_message(self, session_id, role, content, sources_json, intent):
        with self._lock:
            self.execute(
                "INSERT INTO messages (session_id, role, content, sources, intent) "
                "VALUES (%s, %s, %s, %s, %s)",
                (session_id, role, content, sources_json, intent))
            self.execute(
                "UPDATE sessions SET updated_at=NOW() WHERE id=%s", (session_id,))

    def _row_to_message(self, row):
        return {
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources"]) if row.get("sources") else None,
            "intent": row.get("intent"),
            "created_at": row["created_at"].strftime("%Y-%m-%d %H:%M:%S") if row.get("created_at") else None,
        }

    def get_recent_messages(self, session_id, limit=5):
        """最近 limit 条消息(1 轮=2 条,5 轮传 10),按时间正序返回"""
        with self._lock:
            self.execute(
                "SELECT role, content, sources, intent, created_at FROM messages "
                "WHERE session_id=%s ORDER BY id DESC LIMIT %s", (session_id, limit))
            rows = self.fetchall()
        return [self._row_to_message(r) for r in reversed(rows)]

    def get_session_messages(self, session_id):
        with self._lock:
            self.execute(
                "SELECT role, content, sources, intent, created_at FROM messages "
                "WHERE session_id=%s ORDER BY id ASC", (session_id,))
            rows = self.fetchall()
        return [self._row_to_message(r) for r in rows]

    def delete_session(self, session_id):
        with self._lock:
            self.execute("DELETE FROM messages WHERE session_id=%s", (session_id,))
            self.execute("DELETE FROM sessions WHERE id=%s", (session_id,))

    # ---------- FAQ ----------
    def insert_faq(self, row):
        with self._lock:
            self.execute(
                "INSERT INTO faq (faq_id, question, answer, category, tags, intent, audience, "
                "source_type, source_id, review_status, is_crisis_related, frequency_score, license_note) "
                "VALUES (%(faq_id)s, %(question)s, %(answer)s, %(category)s, %(tags)s, %(intent)s, "
                "%(audience)s, %(source_type)s, %(source_id)s, %(review_status)s, %(is_crisis_related)s, "
                "%(frequency_score)s, %(license_note)s)",
                row)

    def faq_exists(self, faq_id):
        with self._lock:
            self.execute("SELECT 1 FROM faq WHERE faq_id=%s", (faq_id,))
            return self.fetchone() is not None

    def faq_count(self):
        with self._lock:
            self.execute("SELECT COUNT(*) AS c FROM faq")
            return self.fetchone()["c"]

    def fetch_faq_questions(self):
        """只取已审核通过的 FAQ 问题(检索链的合规口径)"""
        with self._lock:
            self.execute("SELECT question FROM faq WHERE review_status='approved'")
            return [row["question"] for row in self.fetchall()]

    def fetch_faq_answer(self, question):
        with self._lock:
            self.execute(
                "SELECT faq_id, answer, category, source_type, source_id, review_status "
                "FROM faq WHERE question=%s AND review_status='approved' LIMIT 1", (question,))
            row = self.fetchone()
        if not row:
            return None
        answer = row.pop("answer")
        row["type"] = "mysql"
        return answer, row

    def list_faqs(self, review_status=None):
        with self._lock:
            if review_status:
                self.execute("SELECT * FROM faq WHERE review_status=%s ORDER BY id DESC", (review_status,))
            else:
                self.execute("SELECT * FROM faq ORDER BY id DESC")
            return self.fetchall()

    def update_faq(self, faq_id, fields):
        if not fields:
            return
        allowed = {"question", "answer", "category", "tags", "intent", "audience",
                   "source_type", "source_id", "review_status", "is_crisis_related",
                   "frequency_score", "license_note"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        if not fields:
            return
        set_sql = ", ".join(f"{k}=%s" for k in fields) + ", updated_at=NOW()"
        with self._lock:
            self.execute(f"UPDATE faq SET {set_sql} WHERE faq_id=%s", (*fields.values(), faq_id))

    def delete_faq(self, faq_id):
        with self._lock:
            self.execute("DELETE FROM faq WHERE faq_id=%s", (faq_id,))

    # ---------- 文档 ----------
    def upsert_document(self, doc):
        with self._lock:
            self.execute(
                "INSERT INTO documents (doc_id, title, category, audience, file_path, version, "
                "review_status, index_status, chunk_count) "
                "VALUES (%(doc_id)s, %(title)s, %(category)s, %(audience)s, %(file_path)s, %(version)s, "
                "%(review_status)s, %(index_status)s, %(chunk_count)s) "
                "ON DUPLICATE KEY UPDATE title=VALUES(title), category=VALUES(category), "
                "audience=VALUES(audience), file_path=VALUES(file_path), version=VALUES(version), "
                "review_status=VALUES(review_status), index_status=VALUES(index_status), "
                "chunk_count=VALUES(chunk_count), updated_at=NOW()",
                doc)

    def get_document(self, doc_id):
        with self._lock:
            self.execute("SELECT * FROM documents WHERE doc_id=%s", (doc_id,))
            return self.fetchone()

    def list_documents(self):
        with self._lock:
            self.execute("SELECT * FROM documents ORDER BY id DESC")
            return self.fetchall()

    def update_document(self, doc_id, fields):
        if not fields:
            return
        allowed = {"title", "category", "audience", "review_status", "index_status", "chunk_count", "version"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        if not fields:
            return
        set_sql = ", ".join(f"{k}=%s" for k in fields) + ", updated_at=NOW()"
        with self._lock:
            self.execute(f"UPDATE documents SET {set_sql} WHERE doc_id=%s", (*fields.values(), doc_id))

    def delete_document(self, doc_id):
        with self._lock:
            self.execute("DELETE FROM documents WHERE doc_id=%s", (doc_id,))

    # ---------- 危机资源 ----------
    def get_crisis_resources(self, region="全国"):
        with self._lock:
            self.execute(
                "SELECT name, contact, note FROM crisis_resources "
                "WHERE region=%s AND is_active=1 ORDER BY id", (region,))
            return self.fetchall()

    # ---------- 意图类别 ----------
    def get_intent_categories(self):
        with self._lock:
            self.execute(
                "SELECT code, name, description, priority, is_active, collections, counselor_extra "
                "FROM intent_categories WHERE is_active=1 ORDER BY priority")
            rows = self.fetchall()
        for row in rows:
            row["collections"] = json.loads(row.get("collections") or "[]")
            row["counselor_extra"] = json.loads(row.get("counselor_extra") or "[]")
        return rows

    def update_intent_category(self, code, fields):
        if not fields:
            return
        allowed = {"name", "description", "priority", "is_active", "collections", "counselor_extra"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        if "collections" in fields and isinstance(fields["collections"], list):
            fields["collections"] = json.dumps(fields["collections"], ensure_ascii=False)
        if "counselor_extra" in fields and isinstance(fields["counselor_extra"], list):
            fields["counselor_extra"] = json.dumps(fields["counselor_extra"], ensure_ascii=False)
        if not fields:
            return
        set_sql = ", ".join(f"{k}=%s" for k in fields)
        with self._lock:
            self.execute(f"UPDATE intent_categories SET {set_sql} WHERE code=%s", (*fields.values(), code))

    # ---------- 审计 ----------
    def add_audit(self, operator, action, target, detail=""):
        with self._lock:
            self.execute(
                "INSERT INTO audit_logs (operator, action, target, detail) VALUES (%s, %s, %s, %s)",
                (operator, action, target, detail))

    def list_audit(self, limit=100):
        with self._lock:
            self.execute(
                "SELECT operator, action, target, detail, created_at FROM audit_logs "
                "ORDER BY id DESC LIMIT %s", (limit,))
            rows = self.fetchall()
        for row in rows:
            if row.get("created_at"):
                row["created_at"] = row["created_at"].strftime("%Y-%m-%d %H:%M:%S")
        return rows

    # ---------- 管理员 ----------
    def get_admin(self, username):
        with self._lock:
            self.execute(
                "SELECT username, password_hash, role FROM admin_users WHERE username=%s", (username,))
            return self.fetchone()

    def verify_admin(self, username, password):
        """校验明文密码,通过返回角色,失败返回 None"""
        admin = self.get_admin(username)
        if not admin:
            return None
        stored = admin["password_hash"]
        if "$" in stored:
            salt, expected_hash = stored.split("$", 1)
        else:
            salt, expected_hash = "", stored
        actual_hash = hashlib.sha256((salt + password).encode("utf-8")).hexdigest()
        if actual_hash == expected_hash:
            return admin["role"]
        return None


if __name__ == "__main__":
    client = MySQLClient()
    print(client.get_crisis_resources("全国"))
    print(client.get_intent_categories())
