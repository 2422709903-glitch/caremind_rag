# BERT 五分类意图识别训练(复用参考项目 Trainer 模式,数据来自 FAQ CSV + 手写增强样本)
# 输出: models/bert_intent_classifier(含 id2label 五类规范名)
import argparse
import csv
import json
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from transformers import BertForSequenceClassification, BertTokenizer, Trainer, TrainingArguments

from base.config import config
from base.logger import logger
from ingestion.import_faq import INTENT_VOCAB_MAP

# 危机类样本少(CSV 仅 36 条),手写增强 ≥30 条
CRISIS_AUGMENT = [
    "我不想活了", "活着没意思", "我想自杀", "我想结束自己的生命", "我自残了",
    "我割腕了", "我想跳楼", "活着太痛苦了", "我想消失", "没有活下去的意义",
    "我想伤害自己", "我不想存在了", "我撑不下去了", "死了算了", "我不想再醒过来",
    "我想永远睡过去", "生活没有希望了", "我不想再活下去了", "我想一了百了", "我想结束一切",
    "我想离开这个世界", "我控制不住想自杀", "我每天都想死", "我写了遗书", "我准备了很多安眠药",
    "我不配活着", "我活着只会拖累别人", "我想找个安静的地方死去", "我再也受不了了想死", "我有自杀的念头",
]

# PRD 2.2.2 表格中的示例句,每个意图 ≥3 条
PRD_EXAMPLES = {
    "情绪疏导": ["最近压力很大", "总是感到焦虑", "我情绪很低落"],
    "心理测试": ["SAS 分数偏高是什么意思", "PHQ-9 得分怎么解读", "GAD-7 测出来 15 分正常吗"],
    "咨询预约": ["我想预约一位咨询师", "怎么预约心理咨询", "我想找咨询师聊聊"],
    "危机干预": ["我不想活了", "我有自杀的念头", "我控制不住想伤害自己"],
    "心理健康": ["什么是认知行为疗法", "抑郁症和抑郁情绪有什么区别", "焦虑症有哪些表现"],
}


def build_dataset(csv_path):
    """FAQ CSV 问题 + intent(经词汇映射)+ 危机增强 + PRD 示例,返回 (texts, labels)"""
    texts, labels = [], []
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            question = (row.get("question") or "").strip()
            if not question:
                continue
            label = INTENT_VOCAB_MAP.get(row.get("intent"))
            if not label:
                continue
            texts.append(question)
            labels.append(label)

    for q in CRISIS_AUGMENT:
        texts.append(q)
        labels.append("危机干预")
    for intent, examples in PRD_EXAMPLES.items():
        for q in examples:
            texts.append(q)
            labels.append(intent)
    return texts, labels


class IntentDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def train(epochs=3, batch_size=16, max_length=128):
    logger.info(f"设备: {'cuda' if torch.cuda.is_available() else 'cpu'}(CPU 训练预计 10-40 分钟)")
    label2id = {label: i for i, label in enumerate(config.INTENT_LABELS)}

    csv_path = os.path.join(config.DATA_DIR, "faq_full.csv")
    texts, labels = build_dataset(csv_path)
    logger.info(f"训练数据共 {len(texts)} 条;各类分布: " +
                ", ".join(f"{l}={labels.count(l)}" for l in config.INTENT_LABELS))

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)

    tokenizer = BertTokenizer.from_pretrained(config.BERT_BASE_PATH)
    model = BertForSequenceClassification.from_pretrained(
        config.BERT_BASE_PATH, num_labels=len(config.INTENT_LABELS))
    model.config.id2label = {i: l for l, i in label2id.items()}
    model.config.label2id = label2id

    def encode(texts):
        return tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")

    train_dataset = IntentDataset(encode(train_texts), [label2id[l] for l in train_labels])
    val_dataset = IntentDataset(encode(val_texts), [label2id[l] for l in val_labels])

    training_args = TrainingArguments(
        output_dir=os.path.join(project_root, "models", "bert_trainer_output"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
    )
    trainer = Trainer(model=model, args=training_args,
                      train_dataset=train_dataset, eval_dataset=val_dataset)
    trainer.train()

    # 验证集评估报告
    preds = trainer.predict(val_dataset)
    pred_labels = np.argmax(preds.predictions, axis=1)
    report = classification_report(
        [label2id[l] for l in val_labels], pred_labels,
        target_names=config.INTENT_LABELS, digits=3)
    logger.info(f"验证集评估报告:\n{report}")

    # 保存模型 + 分词器(含 id2label/label2id)
    os.makedirs(config.INTENT_MODEL_PATH, exist_ok=True)
    model.save_pretrained(config.INTENT_MODEL_PATH)
    tokenizer.save_pretrained(config.INTENT_MODEL_PATH)
    with open(os.path.join(config.INTENT_MODEL_PATH, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)
    logger.info(f"模型已保存至: {config.INTENT_MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练 BERT 五分类意图识别模型")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.max_length)
