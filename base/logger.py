# 全局日志配置:控制台 + 文件(logs/app.log),文件父目录自动创建
import logging

from base.config import config

logger = logging.getLogger("mindcare")
logger.setLevel(logging.INFO)

# 避免重复添加 handler(模块被多次 import 时)
if not logger.handlers:
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # 控制台输出
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出
    file_handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
