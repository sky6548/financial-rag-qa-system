"""
向量数据库管理 - 基于ChromaDB
对应简历：向量数据库搭建与索引策略优化
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    EMBEDDING_MODEL, EMBEDDING_DEVICE,
    CHROMA_PERSIST_DIR, COLLECTION_NAME
)


class VectorStore:
    """向量数据库封装类"""

    def __init__(self, persist_dir: str = None, collection_name: str = None):
        self.persist_dir = persist_dir or CHROMA_PERSIST_DIR
        self.collection_name = collection_name or COLLECTION_NAME

        # 初始化ChromaDB (持久化存储)
        self.client = chromadb.PersistentClient(path=self.persist_dir)

        # 加载Embedding模型
        print(f"[VectorStore] 加载Embedding模型: {EMBEDDING_MODEL} (设备: {EMBEDDING_DEVICE})")
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=EMBEDDING_DEVICE
        )

        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "金融业务知识库"}
        )
        print(f"[VectorStore] 集合 '{self.collection_name}' 已有 {self.collection.count()} 条向量")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """将文本列表转换为向量列表"""
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=64
        )
        return embeddings.tolist()

    def add_documents(self, chunks: List[Dict]) -> int:
        """
        批量添加文档到向量数据库
        chunks: 包含text和metadata的字典列表
        返回添加的文档数量
        """
        if not chunks:
            return 0

        # 提取文本和元数据
        texts = [chunk['text'] for chunk in chunks]
        metadatas = [chunk['metadata'] for chunk in chunks]
        ids = [f"{m['source']}_{m['section']}_{m['chunk_index']}" for m in metadatas]

        # 生成向量
        print(f"[VectorStore] 正在生成 {len(texts)} 个文本的向量...")
        embeddings = self.embed_texts(texts)

        # 存入ChromaDB
        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        count = self.collection.count()
        print(f"[VectorStore] 添加完成，集合共 {count} 条向量")
        return len(texts)

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        向量相似度检索
        query: 用户查询文本
        top_k: 返回最相关的文档块数量
        """
        # 将查询文本向量化
        query_embedding = self.embedding_model.encode(
            [query],
            normalize_embeddings=True
        ).tolist()

        # 在ChromaDB中检索
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )

        # 整理结果
        search_results = []
        if results and results['documents']:
            for i in range(len(results['documents'][0])):
                search_results.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })

        return search_results

    def clear(self):
        """清空向量数据库"""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "金融业务知识库"}
        )
        print(f"[VectorStore] 集合已清空")

    def get_stats(self) -> Dict:
        """获取向量数据库统计信息"""
        return {
            'collection_name': self.collection_name,
            'total_vectors': self.collection.count(),
            'persist_dir': self.persist_dir
        }
