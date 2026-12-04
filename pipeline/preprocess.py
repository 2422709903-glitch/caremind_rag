# 文本预处理:jieba 分词 + 停用词过滤(FAQ 检索链与 TF-IDF 共用)
import os

import jieba

from base.config import config

STOPWORDS_PATH = os.path.join(config.DATA_DIR, "cn_stopwords.txt")

# 停用词表加载一次(一行一词)
_STOPWORDS = set()
if os.path.exists(STOPWORDS_PATH):
    with open(STOPWORDS_PATH, encoding="utf-8") as f:
        _STOPWORDS = {line.strip() for line in f if line.strip()}


def preprocess_text(text):
    """分词 + 去停用词 + 去空白单字,返回 token 列表"""
    tokens = jieba.lcut(text)
    return [t.strip() for t in tokens
            if t.strip() and t not in _STOPWORDS and len(t.strip()) > 1]
