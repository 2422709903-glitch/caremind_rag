# 生成器:历史拼接(最近 5 轮)+ 意图化系统提示词 + 流式生成 + 空检索降级(PRD 2.2.6/2.2.7)
from base.logger import logger
from pipeline.prompts import Prompts

# 检索为空时的降级话术(不调用 LLM,PRD 7.3:不得返回无依据的确定性答案)
FALLBACK_NO_CONTEXT = ("抱歉,当前知识库未覆盖你问的这个问题,我暂时无法给出可靠回答。"
                       "你可以换个问法试试,或联系人工客服获取帮助。信息不足,未覆盖。")

MAX_HISTORY_TURNS = 5


def build_messages(question, intent, history, context_text):
    """组装 messages:system(边界+意图)→ 历史消息 → user(参考资料+问题)"""
    messages = [{"role": "system", "content": Prompts.system_prompt(intent)}]

    # 最近 5 轮历史(user/assistant 交替,role 原样保留)
    for msg in history[-MAX_HISTORY_TURNS * 2:]:
        messages.append({"role": msg["role"], "content": msg["content"]})

    user_content = ""
    if context_text:
        user_content += f"【参考资料】\n{context_text}\n\n"
    user_content += f"【用户问题】\n{question}"
    messages.append({"role": "user", "content": user_content})
    return messages


def format_sources(docs):
    """引用来源:只保留 title/doc_id/category,按 doc_id 去重保序"""
    sources, seen = [], set()
    for doc in docs:
        doc_id = doc.get("doc_id", "")
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        sources.append({"doc_id": doc_id, "title": doc.get("title", ""), "category": doc.get("category", "")})
    return sources


def generate_stream(question, intent, history, docs, stream_fn):
    """流式生成;docs 为空时直接 yield 降级话术,不调用 LLM"""
    if not docs:
        yield FALLBACK_NO_CONTEXT
        return

    context_text = "\n\n".join(
        f"[来源:{d.get('title', '')} ({d.get('doc_id', '')})]\n{d.get('text', '')}" for d in docs)
    messages = build_messages(question, intent, history, context_text)

    try:
        produced = False
        for token in stream_fn(messages):
            produced = True
            yield token
        if not produced:
            yield "抱歉,生成过程出现异常,请稍后重试。"
    except Exception as e:
        logger.error(f"流式生成失败: {e}")
        yield "抱歉,生成过程出现异常,请稍后重试。"
