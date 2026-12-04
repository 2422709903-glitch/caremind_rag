# 1、导包
import configparser
import os
from dotenv import load_dotenv

load_dotenv()


# 2、定义一个 Config 类,负责读取 config.ini 与 .env,对外暴露全部配置属性
class Config:
    def __init__(self, config_file="config.ini"):

        # 找到项目根目录
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.PROJECT_ROOT = project_root

        # 2.1 读取配置文件,用绝对路径
        self.config = configparser.ConfigParser()
        config_path = os.path.join(project_root, config_file)
        self.config.read(config_path, encoding='utf-8')

        # 2.2 mysql 配置
        self.MYSQL_HOST = self.config.get("mysql", "host", fallback="localhost")
        self.MYSQL_PORT = self.config.getint("mysql", "port", fallback=3312)
        self.MYSQL_USER = self.config.get("mysql", "user", fallback="mindcare")
        self.MYSQL_PASSWORD = self.config.get("mysql", "password", fallback="123456")
        self.MYSQL_DATABASE = self.config.get("mysql", "database", fallback="mindcare")

        # 2.3 redis 配置
        self.REDIS_HOST = self.config.get("redis", "host", fallback="localhost")
        self.REDIS_PORT = self.config.getint("redis", "port", fallback=6381)
        self.REDIS_PASSWORD = self.config.get("redis", "password", fallback="123456")
        self.REDIS_DB = self.config.getint("redis", "db", fallback=0)

        # 2.4 logger 配置,日志路径改成绝对路径,父目录不存在则创建
        log_file = self.config.get("logger", "log_file", fallback="logs/app.log")
        self.LOG_FILE = os.path.join(project_root, log_file)
        os.makedirs(os.path.dirname(self.LOG_FILE), exist_ok=True)

        # 2.5 milvus 配置
        self.MILVUS_HOST = self.config.get("milvus", "host", fallback="localhost")
        self.MILVUS_PORT = self.config.getint("milvus", "port", fallback=19531)
        self.MILVUS_COLLECTION_NAME = self.config.get("milvus", "collection_name", fallback="mindcare_kb")

        # 2.6 embedding 与精排模型路径(相对路径按项目根目录解析)
        self.BGE_M3_PATH = self.config.get("embedding", "bge_m3_path")
        self.RERANKER_PATH = self.config.get("embedding", "reranker_path")
        if self.RERANKER_PATH and not os.path.isabs(self.RERANKER_PATH):
            self.RERANKER_PATH = os.path.join(project_root, self.RERANKER_PATH)

        # 2.7 retrieval 配置(父子块:父块供大模型上下文,子块为检索单元)
        self.PARENT_CHUNK_SIZE = self.config.getint("retrieval", "parent_chunk_size", fallback=1200)
        self.CHILD_CHUNK_SIZE = self.config.getint("retrieval", "child_chunk_size", fallback=300)
        self.CHUNK_OVERLAP = self.config.getint("retrieval", "chunk_overlap", fallback=50)
        self.RECALL_K = self.config.getint("retrieval", "recall_k", fallback=20)
        self.TOP_K = self.config.getint("retrieval", "top_k", fallback=5)
        self.FAQ_COSINE_THRESHOLD = self.config.getfloat("retrieval", "faq_cosine_threshold", fallback=0.2)
        # 精排分数(sigmoid)下限:低于此值的父块视为无关丢弃,全部不达标返回空 → 降级话术
        self.RERANK_THRESHOLD = self.config.getfloat("retrieval", "rerank_threshold", fallback=0.3)

        # 2.8 app 配置
        self.CUSTOMER_SERVICE_CONTACT = self.config.get("app", "customer_service_contact", fallback="")
        self.CRISIS_KEYWORDS = [
            kw.strip() for kw in self.config.get("app", "crisis_keywords", fallback="").split(",") if kw.strip()
        ]

        # 2.9 意图识别配置
        self.INTENT_MODEL_PATH = os.path.join(project_root, self.config.get("intent", "model_path", fallback="models/bert_intent_classifier"))
        self.BERT_BASE_PATH = self.config.get("intent", "bert_base_path")
        self.INTENT_LABELS = [
            label.strip() for label in self.config.get("intent", "labels").split(",") if label.strip()
        ]

        # 2.10 大模型配置(.env)
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        self.OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
        self.LLM_MODEL = os.getenv("LLM_MODEL")

        # 2.11 项目内常用目录
        self.MODELS_DIR = os.path.join(project_root, "models")
        self.DATA_DIR = os.path.join(project_root, "data")


# 模块级单例,全项目统一从这里取配置
config = Config()

if __name__ == "__main__":
    print(config.MYSQL_HOST)
    print(config.LOG_FILE)
    print(config.OPENAI_BASE_URL)
    print(config.CRISIS_KEYWORDS)
