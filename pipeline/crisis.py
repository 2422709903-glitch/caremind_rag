# 危机检测与响应:关键词扫描 + 固定模板(PRD 2.3.4),模型不参与生成
from base.config import config
from base.logger import logger

# 危机响应的固定模板(开头为严肃提示,中间插入运营审核过的资源,资源为空时只保留通用话术)
CRISIS_TEMPLATE = """我注意到你现在的处境可能非常艰难,你的安全是最重要的。请先看看下面这些信息:

你不需要独自承受这些。请立即联系当地急救服务、危机援助资源,或者一位你信任的人,告诉他们你现在的状况。

{resources}如果你现在感到无法保证自己的安全,请拨打当地急救电话或前往最近的医院急诊。

如果愿意,也可以把你的感受告诉我,我会一直在这里。"""


def scan_crisis(query):
    """关键词扫描:任一危机关键词命中即返回 True(最高优先级,先于问候与意图识别)"""
    if not query:
        return False
    for keyword in config.CRISIS_KEYWORDS:
        if keyword in query:
            logger.info(f"危机关键词命中: '{keyword}' (查询: '{query}')")
            return True
    return False


def build_crisis_response(resources):
    """组装危机响应文案;resources 来自 crisis_resources 表(运营审核),为空时降级为通用话术"""
    if resources:
        lines = ["以下资源或许能帮到你(请以当地最新公布的号码为准):", ""]
        for item in resources:
            lines.append(f"- {item['name']}:{item['contact']}")
            if item.get("note"):
                lines.append(f"  ({item['note']})")
        lines.append("")
        resources_text = "\n".join(lines)
    else:
        resources_text = ""
    return CRISIS_TEMPLATE.format(resources=resources_text)
