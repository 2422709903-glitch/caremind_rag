# 父子块语义分块(参考项目方案,用户确认):
# 父块(1200 字)供大模型上下文,子块(300 字)为向量检索单元;均先按标题切段,段内滑窗
import hashlib
import re

from base.config import config

# 标题行(一级/二级/三级),作为切段边界
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def chunk_id(doc_id, index):
    """父块主键:md5(doc_id#index) 十六进制"""
    return hashlib.md5(f"{doc_id}#{index}".encode("utf-8")).hexdigest()


def child_id(doc_id, parent_index, child_index):
    """子块主键:md5(doc_id#父块序号#子块序号)"""
    return hashlib.md5(f"{doc_id}#{parent_index}#{child_index}".encode("utf-8")).hexdigest()


def _split_by_length(text, max_len, overlap):
    """超长文本按长度滑窗切分"""
    if len(text) <= max_len:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_len, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _split_sections(text):
    """按标题切段,返回 [(小节标题, 段文本)]"""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text.strip())]
    segments = []
    for i, match in enumerate(matches):
        heading_text = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segments.append((heading_text, text[start:end].strip()))
    if matches[0].start() > 0:
        prefix = text[:matches[0].start()].strip()
        if prefix:
            segments.insert(0, ("", prefix))
    return [seg for seg in segments if seg[1]]


def chunk_document(doc_id, text, title):
    """父子块分块,返回子块列表(检索单元),每个子块携带父块信息:
    [{"id", "text", "parent_id", "parent_content", "chunk_index", "parent_index"}]
    chunk_index / parent_index 均为文档内全局序号,幂等可重建"""
    if not text:
        return []
    children = []
    parent_index = 0
    child_index = 0
    for section_title, section_text in _split_sections(text):
        prefix = f"【{title}】" if not section_title else f"【{title}·{section_title}】"
        # 段内先切父块(供大模型上下文的完整段落)
        parents = _split_by_length(section_text, config.PARENT_CHUNK_SIZE, config.CHUNK_OVERLAP)
        for parent_text in parents:
            parent_content = f"{prefix}{parent_text}"
            parent_id = chunk_id(doc_id, parent_index)
            # 父块再切子块(向量检索单元)
            for piece in _split_by_length(parent_text, config.CHILD_CHUNK_SIZE, config.CHUNK_OVERLAP):
                children.append({
                    "id": child_id(doc_id, parent_index, child_index),
                    "text": f"{prefix}{piece}",
                    "parent_id": parent_id,
                    "parent_content": parent_content,
                    "chunk_index": child_index,
                    "parent_index": parent_index,
                })
                child_index += 1
            parent_index += 1
    return children
