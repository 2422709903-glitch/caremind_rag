# 文档入库:md/docx/pdf → 解析 → 语义分块 → BGE-M3 向量化 → Milvus + MySQL 元数据(PRD 6.3)
# 规则:合成数据(source_type 以 synthetic 开头)自动置 approved;同 doc_id 重入先删后插,幂等
import argparse
import glob
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from base.config import config
from base.logger import logger
from db.mysql_client import MySQLClient
from rag.chunker import chunk_document
from rag.document_loader import load_document
from rag.embedder import Embedder
from rag.vector_store import VectorStore

EMBED_BATCH_SIZE = 32


def _resolve_review_status(source_type):
    """合成数据自动审核通过(用户已定);真实数据保留 frontmatter 原始状态"""
    if str(source_type).startswith("synthetic"):
        return "approved"
    return "pending"


def ingest_single_file(path):
    """处理单文件:解析→父子分块→子块向量化→Milvus + MySQL;重入先删后插。返回统计 dict"""
    doc = load_document(path)
    children = chunk_document(doc.doc_id, doc.text, doc.title)
    if not children:
        logger.warning(f"{path}: 分块结果为空,跳过")
        return {"doc_id": doc.doc_id, "chunks": 0, "indexed": False}

    review_status = _resolve_review_status(doc.source_type)
    store = VectorStore()
    embedder = Embedder()

    # 重入时先清理旧向量(幂等 + 版本更新不残留旧内容)
    store.delete_by_doc_id(doc.doc_id)

    records = []
    for i in range(0, len(children), EMBED_BATCH_SIZE):
        batch = children[i:i + EMBED_BATCH_SIZE]
        vec = embedder.encode([c["text"] for c in batch])
        for j, (child, dense, sparse) in enumerate(zip(batch, vec["dense"], vec["sparse"])):
            records.append({
                "id": child["id"],
                "text": child["text"],
                "dense_vector": dense,
                "sparse_vector": sparse,
                "doc_id": doc.doc_id,
                "title": doc.title,
                "category": doc.collection,
                "audience": doc.audience or "public",
                "chunk_index": child["chunk_index"],
                "source_type": doc.source_type,
                "review_status": review_status,
                "parent_id": child["parent_id"],
                "parent_content": child["parent_content"],
                "parent_index": child["parent_index"],
            })
    store.upsert_chunks(records)

    MySQLClient().upsert_document({
        "doc_id": doc.doc_id,
        "title": doc.title,
        "category": doc.collection,
        "audience": doc.audience or "public",
        "file_path": path,
        "version": "1",
        "review_status": review_status,
        "index_status": "indexed",
        "chunk_count": len(children),
    })
    logger.info(f"{doc.doc_id}: {len(children)} 个子块入库完成")
    return {"doc_id": doc.doc_id, "chunks": len(children), "indexed": True}


def delete_document(doc_id):
    """删除文档:清向量 + 删 MySQL 记录(管理端调用)"""
    VectorStore().delete_by_doc_id(doc_id)
    MySQLClient().delete_document(doc_id)
    logger.info(f"文档 {doc_id} 已删除(向量 + 元数据)")


def ingest_md_files(data_dir, limit=None):
    """批量入库目录下全部 md 文档,返回统计 {scanned, indexed, failed, chunks}"""
    pattern = os.path.join(data_dir, "*.md")
    files = sorted(glob.glob(pattern))
    if limit:
        files = files[:limit]
    stats = {"scanned": len(files), "indexed": 0, "failed": 0, "chunks": 0}
    for path in files:
        try:
            result = ingest_single_file(path)
            if result["indexed"]:
                stats["indexed"] += 1
                stats["chunks"] += result["chunks"]
            else:
                stats["failed"] += 1
        except Exception as e:
            logger.error(f"入库失败 {path}: {e}")
            stats["failed"] += 1
    logger.info(f"文档入库完成: scanned={stats['scanned']} indexed={stats['indexed']} "
                f"failed={stats['failed']} chunks={stats['chunks']}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="知识文档入库 Milvus")
    parser.add_argument("--data-dir", default=os.path.join(config.DATA_DIR), help="文档目录")
    parser.add_argument("--doc-id", default=None, help="只处理指定 doc_id 的文件")
    parser.add_argument("--delete", default=None, help="删除指定 doc_id(向量+元数据)")
    args = parser.parse_args()

    if args.delete:
        delete_document(args.delete)
    elif args.doc_id:
        path = os.path.join(args.data_dir, f"{args.doc_id}.md")
        if not os.path.exists(path):
            logger.error(f"文件不存在: {path}")
            sys.exit(1)
        print(ingest_single_file(path))
    else:
        print(ingest_md_files(args.data_dir))
