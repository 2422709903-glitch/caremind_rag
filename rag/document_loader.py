# 文档加载器:md(frontmatter)/ docx / pdf 三种格式,解析为统一的 Document(PRD 6.3 解析环节)
import os
import re
from dataclasses import dataclass, field


@dataclass
class Document:
    doc_id: str
    title: str = ""
    collection: str = ""
    audience: str = "public"
    review_status: str = "pending"
    source_type: str = ""
    source_id: str = ""
    tags: list = field(default_factory=list)
    text: str = ""


# frontmatter 为 YAML 风格键值对(数据文件为 9 字段,access_level 按设计忽略)
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_KV_RE = re.compile(r'^([A-Za-z_][\w]*)\s*:\s*(.*)$')


def _parse_frontmatter(text):
    """返回 (frontmatter 字典, 去掉 frontmatter 后的正文)"""
    meta = {}
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return meta, text
    block = match.group(1)
    for line in block.splitlines():
        kv = _KV_RE.match(line)
        if kv:
            meta[kv.group(1)] = kv.group(2).strip()
    return meta, text[match.end():]


def _clean_value(value):
    """去掉引号与列表括号,提取原始值;tags 转 list"""
    value = (value or "").strip()
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    elif value.startswith("'") and value.endswith("'"):
        value = value[1:-1]
    return value


def _meta_to_document(meta, text, path):
    tags_raw = _clean_value(meta.get("tags", ""))
    tags = []
    if tags_raw.startswith("[") and tags_raw.endswith("]"):
        tags = [t.strip().strip('"').strip("'") for t in tags_raw[1:-1].split(",") if t.strip()]
    doc_id = meta.get("doc_id") or os.path.splitext(os.path.basename(path))[0]
    return Document(
        doc_id=doc_id,
        title=_clean_value(meta.get("title", doc_id)),
        collection=meta.get("collection", ""),
        audience=meta.get("audience", "public"),
        review_status=meta.get("review_status", "pending"),
        source_type=meta.get("source_type", ""),
        source_id=meta.get("source_id", ""),
        tags=tags,
        text=text.strip(),
    )


def _load_md(path):
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    meta, text = _parse_frontmatter(raw)
    # 多级标题归一为单级 "# "(分块只依赖标题边界,层级由行序体现)
    text = re.sub(r"^#{2,3}\s+", "# ", text, flags=re.MULTILINE)
    return _meta_to_document(meta, text, path)


def _load_docx(path):
    from docx import Document as DocxDocument
    doc = DocxDocument(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return _meta_to_document({}, "\n".join(paragraphs), path)


def _load_pdf(path):
    import fitz
    pages = []
    with fitz.open(path) as pdf:
        for page in pdf:
            pages.append(page.get_text())
    return _meta_to_document({}, "\n".join(pages), path)


_LOADERS = {
    ".md": _load_md,
    ".markdown": _load_md,
    ".docx": _load_docx,
    ".pdf": _load_pdf,
}


def load_document(path):
    """按扩展名选择加载器;未知扩展名抛 ValueError"""
    ext = os.path.splitext(path)[1].lower()
    loader = _LOADERS.get(ext)
    if not loader:
        raise ValueError(f"不支持的文档格式: {ext}")
    return loader(path)
