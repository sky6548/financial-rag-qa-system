"""
RAG流水线测试脚本 - 端到端验证知识库问答效果
运行方式: python test_rag.py
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from rag.vector_store import VectorStore
from rag.pipeline import RAGPipeline
from config import CHROMA_PERSIST_DIR, COLLECTION_NAME


def main():
    print("=" * 60)
    print("RAG 知识库问答测试")
    print("=" * 60)

    # 初始化
    vs = VectorStore(persist_dir=CHROMA_PERSIST_DIR, collection_name=COLLECTION_NAME)
    stats = vs.get_stats()
    print(f"向量库状态: {stats['total_vectors']} 条向量")

    if stats['total_vectors'] == 0:
        print("[ERROR] 知识库为空! 请先运行 build_knowledge_base.py")
        return

    rag = RAGPipeline(vs)

    # 测试问题列表
    test_questions = [
        "个人定期存款提前支取怎么计算利息？",
        "申请个人住房贷款需要满足什么条件？",
        "理财产品的风险等级是怎么划分的？",
        "大额交易报告的标准是什么？",
        "信用卡逾期还款的利息怎么算？",
    ]

    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*50}")
        print(f"[问题 {i}] {question}")
        print(f"{'='*50}")

        # 检索
        results = vs.search(question, top_k=3)
        print(f"\n检索到 {len(results)} 个相关文档:")
        for j, r in enumerate(results, 1):
            source = r['metadata'].get('source', '未知')
            section = r['metadata'].get('section', '未知')
            print(f"  [{j}] {source} - {section} (相似度距离: {r['distance']:.4f})")

        # RAG问答
        print(f"\n模型回答:")
        response = rag.ask(question, top_k=3)
        print(response['answer'])

    print(f"\n{'='*60}")
    print("测试完成!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
