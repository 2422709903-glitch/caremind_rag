# 问候语/感谢语规则检测:命中返回固定友好回复,未命中返回 None(PRD 2.2.1)
import random

# 常见问候与感谢表达(含常见变体),子串匹配,不区分大小写
GREETINGS = [
    "你好", "您好", "你们好", "大家好", "hi", "hello", "hey",
    "早上好", "上午好", "中午好", "下午好", "晚上好", "晚安",
    "在吗", "在不在", "有人吗", "还在吗",
    "你是谁", "您是谁", "你叫什么", "你的名字", "你叫什么名字", "你是做什么的",
    "谢谢", "感谢", "多谢", "辛苦了",
]

GREETING_RESPONSES = [
    "你好,我是心语。我可以陪你聊聊心理健康知识、情绪困扰和心理测评相关的问题。需要提醒的是,我不能替代专业的心理咨询或医疗诊断。有什么想聊的吗?",
    "你好呀,我在。这里是心语,心理健康知识辅助平台,可以问我心理科普、情绪调节或测评相关的问题。今天想聊点什么?",
    "我在的。我是心语,专注心理健康知识问答与情绪支持,不替代专业咨询。你最近怎么样?",
]


def check_greeting(query):
    """命中问候/感谢规则时返回随机回复,否则返回 None"""
    if not query:
        return None
    normalized = query.strip().lower()
    if any(greeting in normalized for greeting in GREETINGS):
        return random.choice(GREETING_RESPONSES)
    return None
