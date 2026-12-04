# FAQ 三级检索链:Redis 精确缓存 → MySQL 精确匹配 → TF-IDF 余弦相似度检索(PRD 2.2.3)
# 命中返回 (答案, 来源列表, False);未命中返回 (None, None, True) 表示需要继续走 RAG
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from base.config import config
from base.logger import logger
from pipeline.preprocess import preprocess_text


class FAQChain:
    def __init__(self, mysql_client, redis_client):
        self.mysql_client = mysql_client
        self.redis_client = redis_client
        self.vectorizer = None
        self.question_vectors = None
        self.original_questions = None
        self._load_data()

    def _load_data(self):
        """构建 TF-IDF 索引:优先读 Redis 缓存,没有则查 MySQL 并回写"""
        original_key = "faq:questions"

        self.original_questions = self.redis_client.get_json(original_key)
        if not self.original_questions:
            questions = self.mysql_client.fetch_faq_questions()
            if not questions:
                logger.warning("未加载到 FAQ 问题")
                self.original_questions = []
                return
            self.original_questions = questions
            self.redis_client.set_json(original_key, self.original_questions)

        self.vectorizer = TfidfVectorizer(tokenizer=preprocess_text, token_pattern=None)
        self.question_vectors = self.vectorizer.fit_transform(self.original_questions)
        logger.info(f"TF-IDF 索引构建完成,共 {len(self.original_questions)} 条问题")

    def search(self, query):
        """三级检索链,顺序固定:Redis → MySQL → TF-IDF 余弦相似度"""
        if not query:
            logger.warning("查询为空")
            return None, None, False

        # 第一级:Redis 精确缓存(载荷契约:{answer, sources},来源与入库时一致)
        cached = self.redis_client.get_json(f"faq:answer:{query}")
        if cached:
            logger.info(f"Redis 缓存命中: {query}")
            if isinstance(cached, dict) and "answer" in cached:
                return cached["answer"], cached.get("sources", []), False
            # 兼容只存了答案文本的旧载荷
            return cached, [{"type": "redis", "faq_id": "", "source_type": "cache"}], False

        # 第二级:MySQL 精确匹配(命中后按统一载荷契约写回缓存)
        mysql_hit = self.mysql_client.fetch_faq_answer(query)
        if mysql_hit:
            answer, meta = mysql_hit
            meta["type"] = "faq"
            logger.info(f"MySQL 精确命中: {query}")
            payload = {"answer": answer, "sources": [meta]}
            self.redis_client.set_json(f"faq:answer:{query}", payload, ex=24 * 3600)
            return answer, [meta], False

        # 第三级:TF-IDF 余弦相似度检索
        if self.vectorizer is None or self.question_vectors is None or not self.original_questions:
            return None, None, True
        tokenized_query = preprocess_text(query)
        if not tokenized_query:
            return None, None, True
        query_vec = self.vectorizer.transform([query])
        cos_scores = cosine_similarity(query_vec, self.question_vectors).flatten()
        best_idx = int(np.argmax(cos_scores))
        best_score = float(cos_scores[best_idx])

        if best_score >= config.FAQ_COSINE_THRESHOLD:
            original_question = self.original_questions[best_idx]
            hit = self.mysql_client.fetch_faq_answer(original_question)
            if hit:
                answer, meta = hit
                meta["type"] = "faq"
                meta["match_level"] = "tfidf"
                meta["cosine_score"] = round(best_score, 4)
                logger.info(f"TF-IDF 命中: '{original_question}' (score={best_score:.4f})")
                payload = {"answer": answer, "sources": [meta]}
                self.redis_client.set_json(f"faq:answer:{query}", payload, ex=24 * 3600)
                return answer, [meta], False
        logger.info(f"FAQ 三级检索未命中 (best_score={best_score:.4f}),进入 RAG")
        return None, None, True

    def invalidate_cache(self):
        """FAQ 变更后失效缓存并重建本实例 TF-IDF 索引(评审 I1:管理端改完立即生效,不等重启)"""
        try:
            for key in self.redis_client.keys("faq:*"):
                self.redis_client.delete(key)
            self._load_data()  # 从 MySQL 重新拉问题列表并重建索引
            logger.info("FAQ 缓存已失效,TF-IDF 索引已重建")
        except Exception as e:
            logger.error(f"FAQ 缓存失效失败: {e}")


if __name__ == "__main__":
    from db.mysql_client import MySQLClient
    from db.redis_client import RedisClient
    chain = FAQChain(MySQLClient(), RedisClient())
    print(chain.search("第一次咨询前需要准备什么"))
