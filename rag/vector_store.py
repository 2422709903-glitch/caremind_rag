# Milvus 向量库:建集合(稠密+稀疏)→ 批量写入 → 按 doc_id 删除 → 混合检索 + 精排(PRD 2.2.5)
import json

from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
from sentence_transformers import CrossEncoder

from base.config import config
from base.logger import logger
from rag.embedder import Embedder

OUTPUT_FIELDS = ["text", "doc_id", "title", "category", "chunk_index", "review_status",
                 "parent_id", "parent_content", "parent_index"]


class VectorStore:
    """进程内单例:集合 schema 与客户端全项目共用"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            instance = super().__new__(cls)
            instance.uri = f"http://{config.MILVUS_HOST}:{config.MILVUS_PORT}"
            instance.client = MilvusClient(uri=instance.uri)
            instance.embedder = Embedder()
            logger.info(f"加载精排模型: {config.RERANKER_PATH}(CPU)")
            instance.reranker = CrossEncoder(config.RERANKER_PATH, device="cpu")
            instance._create_or_load_collection()
            cls._instance = instance
        return cls._instance

    def _create_or_load_collection(self):
        if not self.client.has_collection(config.MILVUS_COLLECTION_NAME):
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=100)
            schema.add_field("text", DataType.VARCHAR, max_length=65535)
            schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.embedder.dense_dim)
            schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field("doc_id", DataType.VARCHAR, max_length=100)
            schema.add_field("title", DataType.VARCHAR, max_length=500)
            schema.add_field("category", DataType.VARCHAR, max_length=100)
            schema.add_field("audience", DataType.VARCHAR, max_length=50)
            schema.add_field("chunk_index", DataType.INT64)
            schema.add_field("source_type", DataType.VARCHAR, max_length=100)
            schema.add_field("review_status", DataType.VARCHAR, max_length=50)
            # 父子块:子块为检索单元,parent_content 是给大模型的完整上下文
            schema.add_field("parent_id", DataType.VARCHAR, max_length=100)
            schema.add_field("parent_content", DataType.VARCHAR, max_length=65535)
            schema.add_field("parent_index", DataType.INT64)

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector", index_name="dense_index",
                index_type="IVF_FLAT", metric_type="IP", params={"nlist": 128},
            )
            index_params.add_index(
                field_name="sparse_vector", index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX", metric_type="IP",
                params={"drop_ratio_build": 0.2},
            )
            self.client.create_collection(
                collection_name=config.MILVUS_COLLECTION_NAME,
                schema=schema, index_params=index_params,
            )
            logger.info(f"已创建集合 {config.MILVUS_COLLECTION_NAME}")
        else:
            logger.info(f"已加载集合 {config.MILVUS_COLLECTION_NAME}")
        self.client.load_collection(config.MILVUS_COLLECTION_NAME)

    def upsert_chunks(self, records):
        """批量写入/覆盖(主键相同即更新),返回写入条数"""
        if not records:
            return 0
        self.client.upsert(collection_name=config.MILVUS_COLLECTION_NAME, data=records)
        logger.info(f"已写入 {len(records)} 个分块")
        return len(records)

    def delete_by_doc_id(self, doc_id):
        """按 doc_id 删除全部分块(重索引/删除文档时清理旧向量)"""
        result = self.client.delete(
            collection_name=config.MILVUS_COLLECTION_NAME,
            filter=f'doc_id == "{doc_id}"',
        )
        deleted = result.get("delete_count", 0)
        logger.info(f"已删除 doc_id={doc_id} 的 {deleted} 个分块")
        return int(deleted)

    def count(self):
        result = self.client.query(
            collection_name=config.MILVUS_COLLECTION_NAME,
            filter="", output_fields=["count(*)"],
            consistency_level="Strong",
        )
        return int(result[0]["count(*)"]) if result else 0

    @staticmethod
    def _build_expr(categories, audience):
        """类别 + 审核状态 + 可见范围 过滤表达式"""
        cat_list = json.dumps(list(categories), ensure_ascii=False).replace(" ", "")
        if audience == "counselor":
            aud_list = '["public", "counselor"]'
        else:
            aud_list = '["public"]'
        return (f"category in {cat_list} and review_status == \"approved\" "
                f"and audience in {aud_list}")

    def hybrid_search(self, query, categories, audience):
        """稠密+稀疏混合检索(WeightedRanker 0.7/1.0,召回 RECALL_K)→ 去重 → 精排 Top-TOP_K"""
        categories = categories or []
        query_embeddings = self.embedder.encode([str(query)])
        dense_query = query_embeddings["dense"][0]
        sparse_query = query_embeddings["sparse"][0]
        expr = self._build_expr(categories, audience)

        dense_request = AnnSearchRequest(
            data=[dense_query], anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=config.RECALL_K, expr=expr,
        )
        sparse_request = AnnSearchRequest(
            data=[sparse_query], anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=config.RECALL_K, expr=expr,
        )
        results = self.client.hybrid_search(
            collection_name=config.MILVUS_COLLECTION_NAME,
            reqs=[dense_request, sparse_request],
            ranker=WeightedRanker(0.7, 1.0),
            limit=config.RECALL_K,
            output_fields=OUTPUT_FIELDS,
            consistency_level="Strong",
        )[0]

        # 子块命中 → 归并到唯一父块(父块内容为给大模型的上下文)
        parents, seen = {}, set()
        for hit in results:
            entity = hit.get("entity", {})
            parent_id = entity.get("parent_id") or entity.get("id")
            if parent_id in seen:
                continue
            seen.add(parent_id)
            parents[parent_id] = {
                "text": entity.get("parent_content") or entity.get("text", ""),
                "doc_id": entity.get("doc_id", ""),
                "title": entity.get("title", ""),
                "category": entity.get("category", ""),
                "chunk_index": entity.get("parent_index", entity.get("chunk_index")),
                "parent_id": parent_id,
                "review_status": entity.get("review_status", ""),
                "score": float(hit.get("distance", 0.0)),
            }
        hits = list(parents.values())

        # 父块精排(sigmoid 分数):低于阈值的视为无关丢弃,全部不达标返回空 → 上层走降级话术
        if hits:
            pairs = [[query, h["text"]] for h in hits]
            scores = self.reranker.predict(pairs)
            for h, s in zip(hits, scores):
                h["rerank_score"] = float(s)
            hits = [h for h in hits if h["rerank_score"] >= config.RERANK_THRESHOLD]
            hits.sort(key=lambda h: h["rerank_score"], reverse=True)
        return hits[:config.TOP_K]


if __name__ == "__main__":
    store = VectorStore()
    print("count:", store.count())
    print(store.hybrid_search("焦虑怎么办", ["self_help_tools"], "public"))
