# CLI 调试入口:交互式提问,走完整问答链路(不依赖 HTTP 服务)
import uuid

from db.mysql_client import MySQLClient
from db.redis_client import RedisClient
from pipeline.faq_chain import FAQChain
from pipeline.intent import IntentClassifier
from pipeline.qa_pipeline import QAPipeline
from pipeline.strategy import StrategySelector
from rag.vector_store import VectorStore


def build_pipeline():
    mysql_client = MySQLClient()
    redis_client = RedisClient()
    return QAPipeline(
        mysql_client=mysql_client,
        redis_client=redis_client,
        vector_store=VectorStore(),
        intent_classifier=IntentClassifier(),
        faq_chain=FAQChain(mysql_client, redis_client),
        strategy_selector=StrategySelector(),
    )


if __name__ == "__main__":
    pipeline = build_pipeline()
    session_id = str(uuid.uuid4())
    print("心语问答调试模式(输入 exit 退出)")
    while True:
        question = input("请输入问题: ")
        if question.lower() == "exit":
            break
        result = pipeline.answer(question, session_id)
        print(f"[{result['kind']} | {result['intent']}] AI:", result["answer"])
        if result["sources"]:
            print("来源:", [s["title"] or s["doc_id"] for s in result["sources"]])
