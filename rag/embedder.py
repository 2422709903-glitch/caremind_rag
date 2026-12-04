# BGE-M3 编码封装:一次编码同时产出 1024 维稠密向量与稀疏向量(CPU)
from milvus_model.hybrid import BGEM3EmbeddingFunction

from base.config import config
from base.logger import logger


class Embedder:
    """进程内单例:模型加载慢(CPU 数十秒),全项目共用一份"""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            instance = super().__new__(cls)
            logger.info(f"加载 BGE-M3 模型: {config.BGE_M3_PATH}(CPU,约需数十秒)")
            instance.embedding_function = BGEM3EmbeddingFunction(
                model_name_or_path=config.BGE_M3_PATH,
                use_fp16=False,
                device="cpu",
            )
            instance.dense_dim = instance.embedding_function.dim["dense"]
            logger.info(f"BGE-M3 加载完成,dense_dim={instance.dense_dim}")
            cls._instance = instance
        return cls._instance

    def encode(self, texts):
        """返回 {"dense": np.ndarray(n, 1024), "sparse": list[{词项下标: 权重}]}"""
        embeddings = self.embedding_function(list(texts))
        sparse_vectors = []
        sparse_matrix = embeddings["sparse"]
        for i in range(sparse_matrix.shape[0]):
            row = sparse_matrix[[i], :]
            sparse_vectors.append({int(idx): float(value) for idx, value in zip(row.indices, row.data)})
        # milvus-model 返回 dense 为 list[np.ndarray],统一转成 (n, 1024) 的 np.ndarray
        dense = embeddings["dense"]
        if isinstance(dense, list):
            import numpy as np
            dense = np.array(dense)
        return {"dense": dense, "sparse": sparse_vectors}
