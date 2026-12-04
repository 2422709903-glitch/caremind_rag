# RAGAS 评估脚本(参考 edu_rag_project/rag_qa/ragas/eval_ragas.py 适配本项目)
# 评估指标:context_recall / context_precision / faithfulness / answer_relevancy
# 流程:对每条评估问题 → Milvus 混合检索+精排取父块上下文 → 用同一批上下文生成答案
#       → RAGAS 用 DeepSeek 当判官 + BGE-M3 当 embedding 打分 → 结果落 output/ragas/
# 用法: D:/CondaEnvs/edu_rag/python.exe scripts/eval_ragas.py [--data data/eval/ragas_eval.json] [--limit N]
import argparse
import json
import math
import os
import sys
import types
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ragas / langchain 可能间接导入 vertexai,缺包时用空壳占位避免 ImportError(参考项目同款)
_VERTEXAI = "langchain_community.chat_models.vertexai"
if _VERTEXAI not in sys.modules:
    _stub = types.ModuleType(_VERTEXAI)
    _stub.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules[_VERTEXAI] = _stub

from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from base.config import config
from base.logger import logger
from helper import stream_llm
from pipeline.generator import generate_stream
from rag.embedder import Embedder
from rag.vector_store import VectorStore

DEFAULT_DATA = PROJECT_ROOT / "data" / "eval" / "ragas_eval.json"
OUT_DIR = PROJECT_ROOT / "output" / "ragas"

# 评估检索用"来访者可见的全部公众类别"(与线上放宽逻辑一致)
EVAL_CATEGORIES = ["mental_health_knowledge", "self_help_tools", "psychological_scales"]


class _BGEEmbeddings:
    """用项目已有的 BGE-M3 提供 RAGAS 需要的 embed_query / embed_documents(参考项目同款)"""

    def __init__(self, embedding_function):
        self.embedding_function = embedding_function

    def embed_documents(self, texts):
        texts = list(texts)
        if not texts:
            return []
        all_vectors = []
        step = 16
        for i in range(0, len(texts), step):
            batch = texts[i:i + step]
            dense = self.embedding_function(batch)["dense"]
            all_vectors.extend([list(vec) for vec in dense])
        return all_vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def _judge_llm():
    """RAGAS 判官:用项目同款 DeepSeek 配置;ragas 0.2.x 的 llm_factory 不支持 client=,直接包 Langchain"""
    chat = ChatOpenAI(
        model=config.LLM_MODEL,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        temperature=0.1,
        extra_body={"enable_thinking": False},
    )
    return LangchainLLMWrapper(chat)


def _fill_row(vector_store, item):
    """单条样本:混合检索+精排取父块上下文 → 用生成器(与线上同一提示词)生成答案"""
    question = item["question"]
    docs = vector_store.hybrid_search(question, EVAL_CATEGORIES, "public")
    contexts = [d["text"] for d in docs] if docs else []

    if contexts:
        answer = "".join(
            generate_stream(question, "心理健康", [], docs, stream_llm))
    else:
        answer = "未检索到相关内容"

    return {
        "question": question,
        "ground_truth": item["ground_truth"],
        "contexts": contexts,
        "context_titles": [d["title"] for d in docs] if docs else [],
        "answer": answer,
    }


def _scores_dict(result):
    """RAGAS EvaluationResult 不支持 dict(result),读聚合分数字典(参考项目同款)"""
    raw = getattr(result, "_repr_dict", None) or {}
    return {
        k: (None if (isinstance(v, float) and math.isnan(v)) else float(v))
        for k, v in raw.items()
    }


def main(data_path=None, limit=None):
    data_path = Path(data_path or DEFAULT_DATA)
    if not data_path.exists():
        raise SystemExit(f"评测数据不存在: {data_path}")

    items = json.loads(data_path.read_text(encoding="utf-8"))
    if limit:
        items = items[:limit]
    logger.info(f"开始 RAGAS 评估,样本数={len(items)}")

    vector_store = VectorStore()
    rows = [_fill_row(vector_store, item) for item in items]
    logger.info(f"检索与生成完成,上下文命中 {sum(1 for r in rows if r['contexts'])}/{len(rows)} 条")

    dataset = Dataset.from_dict({
        "question": [r["question"] for r in rows],
        "answer": [r["answer"] for r in rows],
        "contexts": [r["contexts"] for r in rows],
        "ground_truth": [r["ground_truth"] for r in rows],
    })

    answer_relevancy.strictness = 1
    result = evaluate(
        dataset=dataset,
        metrics=[context_recall, context_precision, faithfulness, answer_relevancy],
        llm=_judge_llm(),
        embeddings=_BGEEmbeddings(Embedder().embedding_function),
    )
    scores = _scores_dict(result)
    logger.info(f"RAGAS 结果: {scores}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"ragas_result_{stamp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scores": scores,
        "n_samples": len(rows),
        "rows": [
            {
                "question": r["question"],
                "n_contexts": len(r["contexts"]),
                "answer": r["answer"],
                "ground_truth": r["ground_truth"],
                "context_titles": r["context_titles"],
            }
            for r in rows
        ],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"已写出评估结果: {out_path}")
    print(json.dumps(scores, ensure_ascii=False, indent=2))
    print(f"result -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAGAS 评估(RAG 回答质量)")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="评估数据 JSON 路径")
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 条样本")
    args = parser.parse_args()
    main(args.data, args.limit)
