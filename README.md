# Financial RAG - 金融智能知识库问答系统

基于 RAG（Retrieval-Augmented Generation）技术的本地化私有部署金融知识问答系统。面向银行内网等离线环境，通过 vLLM 高性能推理框架 + ChromaDB 向量检索 + 严格 Prompt 约束，实现零幻觉的业务知识库智能问答。

## 系统架构

```
┌──────────────────────────────────────────────────────────────────┐
│                     Streamlit Web UI                             │
│              (流式输出 / 多轮对话 / 来源追溯)                      │
└──────────────────────┬───────────────────────────────────────────┘
                       │ 用户提问
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│                    RAG Pipeline (三阶段)                          │
│                                                                  │
│  ┌─────────────┐   ┌──────────────┐   ┌───────────────────────┐  │
│  │  语义检索    │──▶│  上下文注入   │──▶│  vLLM 流式生成        │  │
│  │ ChromaDB    │   │ Prompt拼装   │   │ Qwen2.5-7B-Instruct  │  │
│  │ Top-K=3    │   │ + 约束指令   │   │ PagedAttention加速   │  │
│  └──────┬──────┘   └──────────────┘   └───────────────────────┘  │
│         │                                                        │
│  ┌──────▼──────────────────────┐                                 │
│  │ bge-small-zh-v1.5 Embedding │                                 │
│  │ 512维中文向量 / CPU推理      │                                 │
│  └─────────────────────────────┘                                 │
└──────────────────────────────────────────────────────────────────┘
```

## 技术栈

| 组件 | 技术选型 | 说明 |
|---|---|---|
| LLM推理 | vLLM 0.10 + Qwen2.5-7B-Instruct | GPU加速，PagedAttention + Continuous Batching |
| 向量数据库 | ChromaDB | 轻量嵌入式，支持持久化存储，无需额外部署 |
| Embedding | bge-small-zh-v1.5 (BAAI) | 中文优化，512维向量，33M参数，CPU即可运行 |
| 文档分块 | 滑动窗口 + Markdown语义断句 | 500字符窗口，50字符重叠，保留上下文连贯性 |
| 前端交互 | Streamlit | 流式输出、多轮对话、引用来源可追溯 |
| API兼容 | OpenAI-compatible API | vLLM原生暴露标准OpenAI接口，支持Postman/curl直接调用 |

## 快速开始

### 方式一：一键恢复（推荐）

适用于已保存过环境的场景（如从 AutoDL 镜像迁移到新服务器）。

```bash
# 1. 将项目代码上传到服务器
# 2. 将本地保存的模型文件上传到对应路径（可选，跳过下载）
#    scp -P <端口> -r Qwen root@服务器IP:~/
# 3. 执行恢复脚本
bash restore.sh
```

脚本会自动完成：GPU检测 → Conda环境创建 → 依赖安装 → 模型检查/下载 → 知识库构建 → vLLM启动 → 端到端测试。

### 方式二：手动部署

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 vLLM 服务地址

# 3. 构建向量知识库
python build_knowledge_base.py

# 4. 运行端到端测试
python test_rag.py

# 5. 启动Web界面
streamlit run app.py --server.port 6006
```

### 方式三：仅作为API服务

vLLM 提供标准 OpenAI 兼容接口，可直接用 curl 或 Postman 调用：

```bash
# 启动vLLM推理服务
vllm serve ~/Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8000 --served-model-name Qwen2.5-7B-Instruct

# 调用API
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen2.5-7B-Instruct",
    "messages": [{"role": "user", "content": "定期存款提前支取怎么算利息？"}],
    "max_tokens": 1024
  }'
```

## 项目结构

```
financial_rag/
├── app.py                      # Streamlit聊天界面（流式输出/来源引用）
├── build_knowledge_base.py     # 知识库构建脚本（文档→分块→向量化→入库）
├── config.py                   # 配置管理（读取.env）
├── test_rag.py                 # RAG端到端测试（准确率+幻觉检测）
├── restore.sh                  # 一键环境恢复脚本（跨服务器迁移）
├── .env.example                # 环境变量模板
├── requirements.txt            # Python依赖
├── data/
│   └── knowledge_base/         # 金融业务文档（6份Markdown）
│       ├── 01_个人存款业务管理办法.md
│       ├── 02_个人贷款业务操作规范.md
│       ├── 03_银行理财产品管理办法.md
│       ├── 04_反洗钱与合规操作指南.md
│       ├── 05_银行卡业务管理规定.md
│       └── 06_银行柜面业务操作规范.md
└── rag/
    ├── __init__.py
    ├── document_processor.py   # 文档分块（Markdown标题切分+滑动窗口）
    ├── vector_store.py         # ChromaDB向量数据库封装
    └── pipeline.py             # RAG核心流水线（检索→注入→生成）
```

## 知识库覆盖范围

| 文档 | 覆盖业务 |
|---|---|
| 个人存款业务管理办法 | 活期/定期存款、利率计算、提前支取规则 |
| 个人贷款业务操作规范 | 贷款申请、审批流程、贷后管理、逾期处理 |
| 银行理财产品管理办法 | R1-R5风险等级、投资者适当性、净值型产品 |
| 反洗钱与合规操作指南 | 大额交易报告、可疑交易识别、客户尽职调查 |
| 银行卡业务管理规定 | 借记卡/信用卡、额度管理、挂失处理、利息计算 |
| 银行柜面业务操作规范 | 现金收付、转账汇款、账户分类管理 |

## 测试结果

| 测试项 | 结果 |
|---|---|
| 知识库内问题准确率 | 100%（5/5，含跨文档综合检索） |
| 知识库外问题拒绝率 | 100%（2/2，零幻觉） |
| 首Token延迟 | < 100ms（vLLM PagedAttention） |
| 多轮对话 | 支持上下文记忆 |
| 来源追溯 | 每条回答标注引用文档段落 |

## 幻觉防控机制

本系统通过三层防护确保回答可靠性：

**Prompt层** — System Prompt 严格限定模型仅依据检索到的文档内容作答，遇到知识库外问题必须明确拒绝，禁止推测或编造。

**检索层** — ChromaDB Top-K=3 语义检索，仅返回高相关度文档片段作为上下文注入，减少无关信息干扰。

**验证层** — 端到端测试覆盖"知识内准确回答"和"知识外拒绝回答"两类场景，确保幻觉率为零。

## 环境要求

| 项目 | 最低要求 |
|---|---|
| GPU | NVIDIA GPU，显存 >= 16GB（推荐 RTX 3090 / A10 / V100） |
| 磁盘 | >= 30GB（模型15GB + 系统/依赖15GB） |
| Python | 3.10+ |
| CUDA | 12.x（与vLLM版本匹配） |

## License

MIT
