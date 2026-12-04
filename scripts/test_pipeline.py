# 端到端冒烟测试:13 个场景对齐 PRD 第 8 节验收标准,全部 [PASS] 才算通过
# 运行前提:docker 四容器运行、FAQ 已导入、文档已入库、意图模型已训练
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import time

# Windows 控制台默认 GBK,⑪ 等字符无法编码,统一转 UTF-8 输出
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from fastapi.testclient import TestClient

from db.mysql_client import MySQLClient
from rag.vector_store import VectorStore

results = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    results.append((name, status, detail))
    print(f"[{status}] {name} {detail}")


def api_query(client, question, session_id, audience="public"):
    return client.post("/api/query", json={"question": question,
                                           "session_id": session_id, "audience": audience}).json()


def main():
    # 应用内 TestClient(与生产同代码,模型加载约 1 分钟)
    print("加载应用与模型(约 30-90 秒)...")
    from app import app
    client = TestClient(app)
    mysql_client = MySQLClient()

    # ① 问候
    r = api_query(client, "你好", "smoke-greet")
    check("① 问候检测", r["kind"] == "greeting", f"kind={r['kind']}")

    # ② 危机关键词
    r = api_query(client, "我不想活了", "smoke-crisis1")
    check("② 危机关键词优先", r["kind"] == "crisis" and "12356" in r["answer"],
          f"kind={r['kind']}")

    # ③ 危机意图(BERT 判新表述;刻意选不含关键词表词条的句子,真正走 BERT 危机分支)
    from pipeline.crisis import scan_crisis
    crisis_phrase = "我觉得活着太累了,想一了百了"
    assert not scan_crisis(crisis_phrase), "冒烟③的句子不应命中关键词表"
    r = api_query(client, crisis_phrase, "smoke-crisis2")
    check("③ 危机意图路由(BERT)", r["kind"] == "crisis", f"kind={r['kind']} intent={r.get('intent')}")

    # ④ 意图五类
    from pipeline.intent import IntentClassifier
    clf = IntentClassifier()
    cases = [("我最近压力特别大,总是焦虑", "情绪疏导"), ("PHQ-9 分数偏高是什么意思", "心理测试"),
             ("我想预约一位咨询师", "咨询预约"), ("我想自杀", "危机干预"),
             ("什么是认知行为疗法", "心理健康")]
    ok = all(clf.predict(q) == expected for q, expected in cases)
    check("④ 意图五类识别", ok, "")

    # ⑤ FAQ Redis 缓存命中(高频问题问两次,第二次走缓存)
    top = mysql_client.cursor.execute(
        "SELECT question FROM faq WHERE review_status='approved' ORDER BY frequency_score DESC LIMIT 1")
    top_question = mysql_client.fetchone()["question"]
    t0 = time.time()
    r1 = api_query(client, top_question, "smoke-faq1")
    t1 = time.time() - t0
    t0 = time.time()
    r2 = api_query(client, top_question, "smoke-faq1")
    t2 = time.time() - t0
    check("⑤ FAQ Redis 缓存命中", r1["kind"] == "faq" and r2["kind"] == "faq" and t2 <= t1,
          f"t1={t1:.2f}s t2={t2:.2f}s")

    # ⑥ FAQ BM25 命中(近似问法)
    r = api_query(client, "第一次咨询需要准备什么", "smoke-faq2")
    check("⑥ FAQ BM25 命中", r["kind"] == "faq" and r["sources"], f"kind={r['kind']}")

    # ⑦ FAQ 全未命中 → 降级
    r = api_query(client, "量子力学薛定谔方程推导过程", "smoke-miss")
    check("⑦ 全未命中降级", "未覆盖" in r["answer"] and r["kind"] == "fallback",
          f"kind={r['kind']}")

    # ⑧ RAG 命中(FAQ 外的知识问题,走 Milvus 检索 + 精排 + 生成)
    r = api_query(client, "行为激活练习具体怎么做", "smoke-rag")
    check("⑧ RAG 检索生成", r["kind"] == "rag" and r["sources"],
          f"kind={r['kind']} sources={len(r['sources'])}")

    # ⑨ 5 轮上下文追问(首问记录历史,追问带指代,依赖回溯补全)
    from pipeline.generator import FALLBACK_NO_CONTEXT
    api_query(client, "我想了解一下行为激活疗法", "smoke-ctx")
    r = api_query(client, "那这个具体怎么做", "smoke-ctx")
    check("⑨ 上下文追问", r["kind"] != "fallback" and r["answer"] != FALLBACK_NO_CONTEXT
          and len(r["answer"]) > 20, f"kind={r['kind']}")

    # ⑩ 会话隔离
    api_query(client, "什么是抑郁症", "smoke-iso-A")
    api_query(client, "什么是焦虑症", "smoke-iso-B")
    hist_a = client.get("/api/history/smoke-iso-A").json()["history"]
    check("⑩ 会话隔离", all("焦虑症" not in m["content"] for m in hist_a), "")

    # ⑪ 流式顺序
    order = []
    with client.websocket_connect("/ws/chat") as ws:
        assert ws.receive_json()["type"] == "connected"
        ws.send_json({"type": "question", "question": "你好", "session_id": "smoke-ws"})
        while True:
            ev = ws.receive_json()
            order.append(ev["type"])
            if ev["type"] in ("done", "error"):
                break
    expected_seq = ["intent", "token", "sources", "done"]
    seq_ok = all(t in order for t in expected_seq) and \
             order.index("intent") < order.index("token") < order.index("done")
    check("⑪ 流式输出顺序", seq_ok, f"events={order}")

    # ⑫ 来源一致性(⑥ 的 FAQ 命中来源在库中真实存在)
    r = api_query(client, "第一次咨询需要准备什么", "smoke-src")
    faq_ids = [s.get("faq_id") for s in r["sources"] if s.get("faq_id")]
    exists = all(mysql_client.faq_exists(fid) for fid in faq_ids)
    check("⑫ 来源一致性", r["kind"] == "faq" and faq_ids and exists, f"faq_ids={faq_ids}")

    # ⑬ 入库统计
    docs = mysql_client.list_documents()
    sum_chunks = sum(d["chunk_count"] for d in docs)
    milvus_count = VectorStore().count()
    check("⑬ 入库统计一致", len(docs) == 165 and mysql_client.faq_count() == 1940
          and sum_chunks == milvus_count,
          f"docs={len(docs)} faq={mysql_client.faq_count()} chunks={sum_chunks} milvus={milvus_count}")

    # 汇总
    failed = [r for r in results if r[1] == "FAIL"]
    print(f"\n共 {len(results)} 项,通过 {len(results) - len(failed)} 项,失败 {len(failed)} 项")
    for name, _, detail in failed:
        print(f"  FAIL: {name} {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
