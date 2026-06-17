#!/bin/bash
# ============================================
# 金融智能问答系统 - AutoDL服务器一键部署脚本
# 在AutoDL服务器上运行: bash setup.sh
# ============================================

set -e

echo "============================================"
echo " 金融智能问答系统 - 部署安装"
echo "============================================"

# 1. 检查GPU
echo ""
echo "[Step 1] 检查GPU环境..."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || {
    echo "[WARN] 未检测到GPU，Embedding模型将使用CPU模式"
}

# 2. 创建conda环境
echo ""
echo "[Step 2] 创建conda环境 (rag, Python 3.10)..."
if conda env list | grep -q "rag"; then
    echo "[INFO] rag环境已存在，跳过创建"
else
    conda create -n rag python=3.10 -y
fi

# 激活环境
eval "$(conda shell.bash hook)"
conda activate rag

# 3. 安装依赖
echo ""
echo "[Step 3] 安装Python依赖..."
pip install -r requirements.txt -q

# 4. 预下载Embedding模型 (可选，加速首次启动)
echo ""
echo "[Step 4] 检查Embedding模型..."
python -c "
from sentence_transformers import SentenceTransformer
import os
model_name = 'BAAI/bge-small-zh-v1.5'
try:
    model = SentenceTransformer(model_name)
    test = model.encode(['测试'])
    print(f'[OK] Embedding模型 {model_name} 加载成功, 向量维度: {len(test[0])}')
except Exception as e:
    print(f'[WARN] 模型加载失败: {e}')
    print('  可能需要设置HF镜像: export HF_ENDPOINT=https://hf-mirror.com')
"

# 5. 构建知识库
echo ""
echo "[Step 5] 构建知识库..."
python build_knowledge_base.py <<< "y"

# 6. 测试RAG
echo ""
echo "[Step 6] 运行RAG测试..."
python test_rag.py

echo ""
echo "============================================"
echo " 部署完成!"
echo ""
echo " 启动聊天界面: "
echo "   conda activate rag"
echo "   cd ~/financial_rag"
echo "   streamlit run app.py --server.port 8502"
echo "============================================"
