# Redis 客户端:FAQ 缓存 + 管理端 token,统一 JSON 存取
import json

import redis

from base.config import config
from base.logger import logger


class RedisClient:
    def __init__(self):
        self.client = redis.Redis(
            host=config.REDIS_HOST,
            port=config.REDIS_PORT,
            password=config.REDIS_PASSWORD,
            db=config.REDIS_DB,
            decode_responses=True,
        )
        logger.info("Redis 连接成功")

    def get(self, key):
        return self.client.get(key)

    def set(self, key, value, ex=None):
        return self.client.set(key, value, ex=ex)

    def delete(self, *keys):
        if keys:
            return self.client.delete(*keys)
        return 0

    def get_json(self, key):
        raw = self.client.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return raw

    def set_json(self, key, value, ex=None):
        return self.client.set(key, json.dumps(value, ensure_ascii=False), ex=ex)

    def keys(self, pattern):
        return self.client.keys(pattern)


if __name__ == "__main__":
    client = RedisClient()
    print(client.client.ping())
