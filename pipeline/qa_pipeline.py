# 问答主链路编排(设计文档 §8,顺序固定):
# 危机扫描 → 问候 → BERT 意图识别 → 危机/预约分流 → FAQ 三级链 → RAG(策略+Milvus)→ 流式生成 → 落库
import json

from base.config import config
from base.logger import logger
from pipeline.crisis import build_crisis_response, scan_crisis
from pipeline.generator import FALLBACK_NO_CONTEXT, format_sources, generate_stream
from pipeline.greeting import check_greeting
from pipeline.strategy import retrieve_and_merge


class QAPipeline:
    """注入式构造:测试传 fake,生产传真实组件;llm 为流式生成函数,默认 helper.stream_llm"""

    def __init__(self, mysql_client, redis_client, vector_store, intent_classifier,
                 faq_chain, strategy_selector, llm=None):
        from helper import stream_llm
        self.mysql_client = mysql_client
        self.redis_client = redis_client
        self.vector_store = vector_store
        self.intent_classifier = intent_classifier
        self.faq_chain = faq_chain
        self.strategy_selector = strategy_selector
        self.stream_fn = llm or stream_llm

    # ---------- 内部路由 ----------
    def _route_crisis(self, question):
        resources = self.mysql_client.get_crisis_resources("全国")
        answer = build_crisis_response(resources)
        try:
            self.mysql_client.add_audit("system", "crisis_trigger", question, "危机关键词/意图命中")
        except Exception as e:
            logger.error(f"危机审计写入失败: {e}")
        return {"answer": answer, "sources": [], "intent": "危机干预", "kind": "crisis"}

    def _route_appointment(self):
        answer = (f"我理解你想预约心理咨询。当前平台暂未接入线上预约系统,你可以先拨打人工电话 "
                  f"{config.CUSTOMER_SERVICE_CONTACT} 说明预约需求,或留下你的偏好(如时间、咨询方向),"
                  f"工作人员会协助你对接合适的咨询师。")
        return {"answer": answer, "sources": [], "intent": "咨询预约", "kind": "appointment"}

    def _get_categories(self, intent, audience):
        """按意图从 intent_categories 取检索类别,咨询师身份并入 counselor_extra"""
        categories = []
        for row in self.mysql_client.get_intent_categories():
            if row.get("name") == intent:
                categories = list(row.get("collections") or [])
                if audience == "counselor":
                    categories += list(row.get("counselor_extra") or [])
                break
        return categories

    # ---------- 内部回答流程(共用,固定答案直接给 answer;RAG 只给 docs,由调用方拼接) ----------
    def _answer_inner(self, question, session_id, audience):
        """返回 (result_dict, history_list, docs);kind=rag 时 result['answer'] 为空,需调用方生成"""
        # 1. 危机扫描(最高优先级,先于一切)
        if scan_crisis(question):
            return self._route_crisis(question), [], []
        # 2. 问候检测
        greeting = check_greeting(question)
        if greeting:
            return {"answer": greeting, "sources": [], "intent": "greeting", "kind": "greeting"}, [], []
        # 3. BERT 意图识别
        try:
            intent = self.intent_classifier.predict(question)
        except Exception as e:
            logger.error(f"意图识别失败: {e}")
            intent = "心理健康"
        if intent == "危机干预":
            return self._route_crisis(question), [], []
        # 4. FAQ 三级检索链(咨询预约意图也先查 FAQ:咨询流程/费用/准备类问题有标准答案;
        #    未命中时预约意图再走引导话术)
        try:
            faq_answer, faq_sources, need_rag = self.faq_chain.search(question)
        except Exception as e:
            logger.error(f"FAQ 检索链异常: {e}")
            faq_answer, faq_sources, need_rag = None, None, True
        if faq_answer:
            return {"answer": faq_answer, "sources": faq_sources or [], "intent": intent,
                    "kind": "faq"}, [], []
        if not need_rag:
            # 空内容等 FAQ 链判定无需继续的情况,直接降级,不进 RAG(计划 Task 5 约定)
            return {"answer": FALLBACK_NO_CONTEXT, "sources": [], "intent": intent,
                    "kind": "fallback"}, [], []
        if intent == "咨询预约":
            return self._route_appointment(), [], []
        # 5. RAG 检索(生成留给调用方:非流式 join / 流式逐 token)
        history = self.mysql_client.get_recent_messages(session_id, limit=10)  # 5 轮 = 10 条
        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history)
        docs = []
        try:
            categories = self._get_categories(intent, audience)
            strategy = self.strategy_selector.select_strategy(question, history_text)
            docs = retrieve_and_merge(strategy, question, history_text, categories, audience, self.vector_store)
            # 过滤过严导致空召回时,放宽到该身份可见的全部已审核类别再试一次(设计文档 §7)
            if not docs:
                relaxed = self._all_visible_categories(audience)
                if relaxed and relaxed != categories:
                    logger.info(f"按意图类别未召回,放宽到全部可见类别: {relaxed}")
                    docs = retrieve_and_merge(strategy, question, history_text, relaxed, audience, self.vector_store)
        except Exception as e:
            logger.error(f"RAG 检索异常: {e}")
        if not docs:
            return {"answer": FALLBACK_NO_CONTEXT, "sources": [], "intent": intent,
                    "kind": "fallback"}, history, []
        return {"answer": "", "sources": format_sources(docs), "intent": intent,
                "kind": "rag"}, history, docs

    def _all_visible_categories(self, audience):
        """当前身份可见的全部知识库类别(空召回放宽用)"""
        all_public = ["mental_health_knowledge", "self_help_tools", "psychological_scales"]
        if audience == "counselor":
            return all_public + ["supervision_cases"]
        return all_public

    # ---------- 对外接口 ----------
    def answer(self, question, session_id, audience="public"):
        """非流式回答,返回 {answer, sources, intent, kind, session_id};落库用户问题 + 完整回答"""
        result, history, docs = self._answer_inner(question, session_id, audience)
        if result["kind"] == "rag":
            result["answer"] = "".join(
                generate_stream(question, result["intent"], history, docs, self.stream_fn))
        self._save(question, result, session_id)
        result["session_id"] = session_id
        return result

    def answer_stream(self, question, session_id, audience="public", stop_event=None):
        """流式回答:yield 事件 dict(intent/token/sources/done/error);done 后落库。
        stop_event(threading.Event)置位时中断生成,推送 done(stopped=True,部分回答不落库)"""
        try:
            result, history, docs = self._answer_inner(question, session_id, audience)
            yield {"type": "intent", "intent": result["intent"]}
            if result["kind"] == "rag":
                # RAG 回答逐 token 推送,每个 token 前检查中断请求
                answer_parts = []
                for token in generate_stream(question, result["intent"], history, docs, self.stream_fn):
                    if stop_event is not None and stop_event.is_set():
                        result["answer"] = "".join(answer_parts)
                        yield {"type": "sources", "sources": result["sources"]}
                        yield {"type": "done", "answer": result["answer"], "session_id": session_id,
                               "stopped": True}
                        return
                    answer_parts.append(token)
                    yield {"type": "token", "content": token}
                result["answer"] = "".join(answer_parts)
            else:
                # 固定回答(问候/危机/预约/FAQ/降级)整体推送
                if stop_event is not None and stop_event.is_set():
                    yield {"type": "done", "answer": "", "session_id": session_id, "stopped": True}
                    return
                yield {"type": "token", "content": result["answer"]}
            yield {"type": "sources", "sources": result["sources"]}
            self._save(question, result, session_id)
            yield {"type": "done", "answer": result["answer"], "session_id": session_id}
        except Exception as e:
            logger.error(f"流式问答异常: {e}")
            yield {"type": "error", "message": "抱歉,服务暂时不可用,请稍后重试。"}

    def _save(self, question, result, session_id):
        """落库:用户问题 + 系统回答;会话不存在时自动创建,首条问题前 30 字作标题(仅设一次)"""
        try:
            self.mysql_client.create_session(session_id)
            self.mysql_client.add_message(session_id, "user", question, None, result["intent"])
            sources_json = json.dumps(result["sources"], ensure_ascii=False) if result["sources"] else None
            self.mysql_client.add_message(session_id, "assistant", result["answer"],
                                          sources_json, result["intent"])
            if question:
                self.mysql_client.update_session_title_if_default(session_id, question[:30])
        except Exception as e:
            logger.error(f"会话落库失败: {e}")
