# 检索策略:Direct/HyDE/SubQuery/Backtrack 的选择与查询改写,以及召回合并(PRD 2.2.4)
from base.logger import logger
from pipeline.prompts import Prompts

STRATEGIES = ["直接检索", "假设问题检索", "子查询检索", "回溯问题检索"]


class StrategySelector:
    """用 LLM 从四策略中选一(输出非法时兜底"直接检索")"""

    def __init__(self, llm=None):
        from helper import call_llm
        self.llm = llm or call_llm

    def select_strategy(self, query, history_text=""):
        prompt_text = Prompts.strategy_prompt().format(query=query, history=history_text)
        strategy = self.llm(prompt_text).strip()
        if strategy not in STRATEGIES:
            logger.warning(f"策略输出非法 '{strategy}',兜底直接检索")
            strategy = "直接检索"
        logger.info(f"为查询 '{query}' 选择的检索策略:{strategy}")
        return strategy


def _subqueries(query, llm):
    prompt_text = Prompts.subquery_prompt().format(query=query)
    raw = llm(prompt_text)
    lines = [line.strip().lstrip("-•0123456789.、) ").strip() for line in raw.split("\n") if line.strip()]
    return [line for line in lines if line]


def retrieve_and_merge(strategy, query, history_text, categories, audience, vector_store, llm=None):
    """按策略改写查询 → 调用向量库检索 → 按 (doc_id, chunk_index) 去重合并"""
    from helper import call_llm
    llm = llm or call_llm
    docs = []

    if strategy == "子查询检索":
        try:
            subqueries = _subqueries(query, llm)
            if not subqueries:
                logger.warning("未能生成有效的子查询,回退直接检索")
                subqueries = [query]
            for sub_q in subqueries:
                hits = vector_store.hybrid_search(sub_q, categories, audience)
                docs.extend(hits)
                logger.info(f"子查询 '{sub_q}' 检索到 {len(hits)} 条")
        except Exception as e:
            logger.error(f"子查询策略执行失败: {e},回退直接检索")
            docs = vector_store.hybrid_search(query, categories, audience)
    elif strategy == "回溯问题检索":
        try:
            prompt_text = Prompts.backtrack_prompt().format(query=query, history=history_text)
            simplified_query = llm(prompt_text).strip()
            logger.info(f"回溯补全后的查询: '{simplified_query}'")
            docs = vector_store.hybrid_search(simplified_query, categories, audience)
        except Exception as e:
            logger.error(f"回溯策略执行失败: {e},回退直接检索")
            docs = vector_store.hybrid_search(query, categories, audience)
    elif strategy == "假设问题检索":
        try:
            prompt_text = Prompts.hyde_prompt().format(query=query)
            hyde_answer = llm(prompt_text).strip()
            logger.info(f"HyDE 生成的假设答案: '{hyde_answer[:80]}...'")
            search_text = f"问题:{query} 假设答案:{hyde_answer}"
            docs = vector_store.hybrid_search(search_text, categories, audience)
        except Exception as e:
            logger.error(f"HyDE 策略执行失败: {e},回退直接检索")
            docs = vector_store.hybrid_search(query, categories, audience)
    else:  # 直接检索
        docs = vector_store.hybrid_search(query, categories, audience)

    # 按 (doc_id, chunk_index) 去重保序
    seen, merged = set(), []
    for doc in docs:
        key = (doc.get("doc_id"), doc.get("chunk_index"))
        if key in seen:
            continue
        seen.add(key)
        merged.append(doc)
    logger.info(f"策略 {strategy} 合并后共 {len(merged)} 条文档")
    return merged


if __name__ == "__main__":
    selector = StrategySelector()
    print(selector.select_strategy("PHQ-9 是什么", ""))
