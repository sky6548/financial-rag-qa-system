"""
知识库构建脚本 - 将文档向量化并存入ChromaDB
运行方式: python build_knowledge_base.py
对应简历：非结构化数据向量化处理与存储
"""
import sys
import os
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from config import CHUNK_SIZE, CHUNK_OVERLAP, CHROMA_PERSIST_DIR, COLLECTION_NAME
from rag.document_processor import process_documents
from rag.vector_store import VectorStore


def main():
    kb_dir = "./data/knowledge_base"

    print("=" * 60)
    print("金融知识库构建工具")
    print("=" * 60)

    # 1. 检查知识库目录
    if not os.path.exists(kb_dir):
        print(f"[ERROR] 知识库目录不存在: {kb_dir}")
        return

    files = [f for f in os.listdir(kb_dir) if f.endswith('.md')]
    print(f"[INFO] 发现 {len(files)} 个文档文件:")
    for f in files:
        print(f"  - {f}")

    # 2. 文档处理：读取 -> 切分 -> 分块
    print(f"\n[STEP 1] 文档分块处理 (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    chunks = process_documents(kb_dir, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    print(f"[INFO] 共生成 {len(chunks)} 个文本块")

    # 3. 初始化向量数据库
    print(f"\n[STEP 2] 初始化向量数据库")
    vs = VectorStore(persist_dir=CHROMA_PERSIST_DIR, collection_name=COLLECTION_NAME)

    # 4. 检查是否已有数据
    stats = vs.get_stats()
    if stats['total_vectors'] > 0:
        print(f"[WARN] 向量库中已有 {stats['total_vectors']} 条数据")
        choice = input("是否清空重建? (y/n): ").strip().lower()
        if choice == 'y':
            vs.clear()
            print("[INFO] 已清空旧数据")
        else:
            print("[INFO] 取消操作")
            return

    # 5. 向量化并存储
    print(f"\n[STEP 3] 向量化并存储到ChromaDB")
    count = vs.add_documents(chunks)
    print(f"[OK] 成功添加 {count} 条向量到数据库")

    # 6. 输出统计
    print(f"\n{'=' * 60}")
    stats = vs.get_stats()
    print(f"知识库构建完成!")
    print(f"  集合名称: {stats['collection_name']}")
    print(f"  向量总数: {stats['total_vectors']}")
    print(f"  存储路径: {stats['persist_dir']}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
