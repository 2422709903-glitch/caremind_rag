# BERT 五分类意图识别推理(PRD 2.2.2):本地加载 models/bert_intent_classifier,零 API 延迟
import torch
from transformers import BertForSequenceClassification, BertTokenizer

from base.config import config
from base.logger import logger


class IntentClassifier:
    """进程内单例:模型加载一次,全项目共用"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            instance = super().__new__(cls)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"加载意图分类模型: {config.INTENT_MODEL_PATH} ({device})")
            instance.tokenizer = BertTokenizer.from_pretrained(config.INTENT_MODEL_PATH)
            instance.model = BertForSequenceClassification.from_pretrained(
                config.INTENT_MODEL_PATH).to(device)
            instance.device = device
            cls._instance = instance
        return cls._instance

    def predict(self, query):
        """返回五类规范名之一;model.config.id2label 由训练脚本写入"""
        encoding = self.tokenizer(
            query, truncation=True, padding=True, max_length=128, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**encoding)
            prediction = torch.argmax(outputs.logits, dim=1).item()
        label = self.model.config.id2label.get(prediction, config.INTENT_LABELS[-1])
        logger.info(f"意图识别: '{query}' -> {label}")
        return label
