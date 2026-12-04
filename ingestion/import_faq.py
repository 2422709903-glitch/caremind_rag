# FAQ 批量导入:data/faq_full.csv → MySQL faq 表 + Redis 高频预热(PRD 6.2)
# 规则:合成数据(source_type 以 synthetic 开头)自动置 approved;按 faq_id 去重幂等
import argparse
import csv
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from base.config import config
from base.logger import logger
from db.mysql_client import MySQLClient
from db.redis_client import RedisClient

# CSV 的 intent 词汇 → PRD 五类意图规范名(训练脚本也 import 这一份,勿复制)
INTENT_VOCAB_MAP = {
    "咨询服务": "咨询预约",
    "测评解读": "心理测试",
    "心理科普": "心理健康",
    "情绪疏导": "情绪疏导",
    "危机干预": "危机干预",
}

# 高频 FAQ 预热条数与缓存有效期
WARM_CACHE_SIZE = 200
WARM_CACHE_TTL = 24 * 3600

# FAQ 表允许的字段(CSV 14 列全量)
FAQ_FIELDS = ["faq_id", "question", "answer", "category", "tags", "intent",
              "audience", "source_type", "source_id", "review_status",
              "is_crisis_related", "frequency_score", "license_note"]


def validate_faq_row(row):
    """校验一行 FAQ,返回错误列表;空列表表示通过"""
    errors = []
    if not (row.get("question") or "").strip():
        errors.append("question 为空")
    if not (row.get("answer") or "").strip():
        errors.append("answer 为空")
    if row.get("intent") not in INTENT_VOCAB_MAP:
        errors.append(f"intent 非法: {row.get('intent')}")
    return errors


def clean_faq_state(mysql_client, redis_client):
    """清空 faq 表与全部 faq:* 缓存(重复导入/数据换版前调用,避免旧数据残留)"""
    mysql_client.execute("DELETE FROM faq")
    mysql_client.commit()
    for key in redis_client.keys("faq:*"):
        redis_client.delete(key)
    logger.info("已清空 faq 表与 Redis faq:* 缓存")


def import_faqs(csv_path, clean=False):
    """导入全部 FAQ,返回统计 dict:{total, inserted, skipped, approved, warm_cached}
    clean=True 时先清空 faq 表与 Redis 缓存再导入(防重复导入残留旧数据)"""
    mysql_client = MySQLClient()
    redis_client = RedisClient()
    if clean:
        clean_faq_state(mysql_client, redis_client)
    stats = {"total": 0, "inserted": 0, "skipped": 0, "approved": 0, "warm_cached": 0}
    warm_queue = []

    csv_path = os.path.join(config.PROJECT_ROOT, csv_path) if not os.path.isabs(csv_path) else csv_path
    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            stats["total"] += 1
            row = {k: (raw_row.get(k) or "") for k in FAQ_FIELDS}
            errors = validate_faq_row(row)
            if errors:
                logger.warning(f"跳过 {row.get('faq_id')}: {errors}")
                stats["skipped"] += 1
                continue
            if mysql_client.faq_exists(row["faq_id"]):
                stats["skipped"] += 1
                continue
            # 合成数据自动审核通过(用户已定);真实数据保留 CSV 原始状态
            if str(row["source_type"]).startswith("synthetic"):
                row["review_status"] = "approved"
                stats["approved"] += 1
            row["intent"] = INTENT_VOCAB_MAP[row["intent"]]
            row["is_crisis_related"] = int(row["is_crisis_related"] or 0)
            row["frequency_score"] = int(row["frequency_score"] or 0)
            mysql_client.insert_faq(row)
            stats["inserted"] += 1
            warm_queue.append((row["frequency_score"], row["question"], row["answer"],
                               row["faq_id"], row["source_type"]))
            if stats["inserted"] % 200 == 0:
                logger.info(f"已导入 {stats['inserted']} 条...")

    # 全部问题列表写入 Redis(供 TF-IDF 构建使用)
    questions = mysql_client.fetch_faq_questions()
    redis_client.set_json("faq:questions", questions)

    # 按 frequency_score 降序预热高频 FAQ 缓存(载荷含来源,保证追溯)
    warm_queue.sort(key=lambda x: x[0], reverse=True)
    for _, question, answer, faq_id, source_type in warm_queue[:WARM_CACHE_SIZE]:
        payload = {"answer": answer,
                   "sources": [{"type": "faq", "faq_id": faq_id, "source_type": source_type}]}
        redis_client.set_json(f"faq:answer:{question}", payload, ex=WARM_CACHE_TTL)
        stats["warm_cached"] += 1

    logger.info(f"FAQ 导入完成: total={stats['total']} inserted={stats['inserted']} "
                f"skipped={stats['skipped']} approved={stats['approved']} "
                f"warm_cached={stats['warm_cached']}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FAQ CSV 导入 MySQL + Redis 预热")
    parser.add_argument("--csv", default="data/faq_full.csv", help="CSV 路径")
    parser.add_argument("--clean", action="store_true",
                        help="导入前先清空 faq 表与 Redis faq:* 缓存(重复导入/换数据时使用)")
    args = parser.parse_args()
    import_faqs(args.csv, clean=args.clean)
