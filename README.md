# Financial RAG - 金融智能知识库问答系统

基于 RAG（检索增强生成）技术的本地化私有部署金融问答系统。面向银行内网环境，在不连接外网的条件下实现基于业务知识库的智能问答。

## 技术架构

```
用户提问 → Embedding向量化(bge-small-zh-v1.5) → ChromaDB语义检索(Top-K)
    → 上下文注入Prompt → vLLM(Qwen2.5-7B-Instruct)流式生成 → 回答+来源引用
```

| 层级 | 技术 |
|---|---|
| 模型推理 | vLLM + Qwen2.5-7B-Instruct (GPU, PagedAttention) |
| 向量检索 | bge-small-zh-v1.5 (512维) + ChromaDB |
| RAG引擎 | 检索-注入-生成三段式Pipeline |
| 前端 | Streamlit (流式输出/多轮对话/来源追溯) |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入你的 vLLM 服务地址
```

### 3. 构建知识库

```bash
python build_knowledge_base.py
```

### 4. 测试

```bash
python test_rag.py
```

### 5. 启动

```bash
streamlit run app.py
```

## 项目结构

```
financial_rag/
├── app.py                      # Streamlit聊天界面
├── build_knowledge_base.py     # 知识库构建脚本
├── config.py                   # 配置读取
├── test_rag.py                 # RAG端到端测试
├── .env.example                # 环境变量模板
├── requirements.txt            # 依赖列表
├── data/knowledge_base/        # 金融业务文档 (6份)
└── rag/
    ├── document_processor.py   # 文档分块 (滑动窗口+语义断句)
    ├── vector_store.py         # ChromaDB向量数据库封装
    └── pipeline.py             # RAG核心流水线
```

## 知识库内容

覆盖银行业务6大模块：个人存款、个人贷款、理财产品、反洗钱合规、银行卡业务、柜面操作规范。

## 测试结果

- 知识库内问题准确率: 100% (5/5)
- 知识库外问题拒绝率: 100% (2/2), 零幻觉
- 首Token延迟: < 100ms (vLLM PagedAttention)
- 支持跨文档综合检索和多轮对话
