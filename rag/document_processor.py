"""
文档分块工具 - 将长文档切分为适合向量化的文本块
对应简历：数据清洗与ETL流程设计
"""
import os
from typing import List, Dict


def read_markdown_files(directory: str) -> List[Dict]:
    """读取目录下所有Markdown文件，返回文档列表"""
    documents = []
    for filename in sorted(os.listdir(directory)):
        if filename.endswith('.md'):
            filepath = os.path.join(directory, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            documents.append({
                'source': filename,
                'content': content
            })
    return documents


def split_by_sections(content: str) -> List[Dict]:
    """按Markdown标题将文档拆分为章节"""
    sections = []
    current_title = ""
    current_content = []

    for line in content.split('\n'):
        if line.startswith('#'):
            # 保存上一个章节
            if current_content:
                text = '\n'.join(current_content).strip()
                if text and len(text) > 20:  # 过滤太短的内容
                    sections.append({
                        'title': current_title,
                        'content': text
                    })
            current_title = line.strip('#').strip()
            current_content = [line]
        else:
            current_content.append(line)

    # 保存最后一个章节
    if current_content:
        text = '\n'.join(current_content).strip()
        if text and len(text) > 20:
            sections.append({
                'title': current_title,
                'content': text
            })

    return sections


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """
    滑动窗口方式将文本切分为固定大小的块
    - chunk_size: 每个块的最大字符数
    - chunk_overlap: 相邻块之间的重叠字符数（保证上下文连贯）
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        # 尝试在句号、换行处切分，避免截断句子
        if end < len(text):
            # 从end往前找最近的自然断句点
            for sep in ['。\n', '。', '\n\n', '\n', '，', ' ']:
                last_sep = text[start:end].rfind(sep)
                if last_sep > chunk_size * 0.6:  # 至少用到60%的窗口
                    end = start + last_sep + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - chunk_overlap
        if start >= len(text):
            break

    return chunks


def process_documents(directory: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Dict]:
    """
    完整的文档处理流水线：读取 -> 章节切分 -> 文本分块
    返回所有文本块及其元数据
    """
    documents = read_markdown_files(directory)
    all_chunks = []

    for doc in documents:
        sections = split_by_sections(doc['content'])
        for section in sections:
            chunks = chunk_text(section['content'], chunk_size, chunk_overlap)
            for i, chunk in enumerate(chunks):
                all_chunks.append({
                    'text': chunk,
                    'metadata': {
                        'source': doc['source'],
                        'section': section['title'],
                        'chunk_index': i,
                        'total_chunks': len(chunks)
                    }
                })

    return all_chunks


if __name__ == "__main__":
    # 测试文档处理
    chunks = process_documents("./data/knowledge_base")
    print(f"共处理 {len(chunks)} 个文本块")
    print(f"\n前3个文本块:")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n--- 块 {i+1} ---")
        print(f"来源: {chunk['metadata']['source']}")
        print(f"章节: {chunk['metadata']['section']}")
        print(f"内容: {chunk['text'][:100]}...")
