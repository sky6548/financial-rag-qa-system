#!/bin/bash
# ============================================================
# 金融RAG问答系统 - 一键恢复脚本
# 在任何新的GPU服务器上执行此脚本，即可还原完整环境
#
# 用法: bash restore.sh
#
# 【快速恢复流程】（推荐：从本地上传模型，避免服务器下载慢）
#   1. 将项目代码上传到服务器任意目录
#   2. 将本地保存的 Qwen 模型上传到 ~/Qwen/Qwen2.5-7B-Instruct/
#      scp -P <端口> -r "本地路径\Qwen" root@服务器IP:~/
#   3. 将本地保存的 Embedding 模型上传到 ~/.cache/huggingface/hub/
#      scp -P <端口> -r "本地路径\models--BAAI--bge-small-zh-v1.5" \
#        root@服务器IP:~/.cache/huggingface/hub/
#   4. 执行此脚本: bash restore.sh
#      → 脚本会自动检测已有模型，跳过下载，直接完成环境恢复
# ============================================================

set -e

echo "============================================================"
echo "  金融RAG问答系统 - 一键环境恢复"
echo "============================================================"

# ============ 配置区（按需修改）============
MODEL_NAME="Qwen2.5-7B-Instruct"
HF_MIRROR="https://hf-mirror.com"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONDA_ENV_NAME="financial_rag"
PYTHON_VERSION="3.10"
# ==========================================

# 1. 检查GPU
echo ""
echo "[1/7] 检查GPU环境..."
if command -v nvidia-smi &> /dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)
    echo "  [OK] GPU: $GPU_INFO"
else
    echo "  [WARN] 未检测到GPU，模型推理将非常慢"
fi

# 2. 创建Conda环境
echo ""
echo "[2/7] 创建Conda环境 (${CONDA_ENV_NAME}, Python ${PYTHON_VERSION})..."
if conda env list | grep -q "$CONDA_ENV_NAME"; then
    echo "  [INFO] 环境已存在，跳过创建"
else
    conda create -n $CONDA_ENV_NAME python=$PYTHON_VERSION -y
fi
eval "$(conda shell.bash hook)"
conda activate $CONDA_ENV_NAME

# 3. 安装Python依赖
echo ""
echo "[3/7] 安装Python依赖..."
cd "$PROJECT_DIR"

# 优先从完整列表安装（精确版本），失败则从requirements.txt安装
if [ -f "pip_requirements_full.txt" ]; then
    echo "  [INFO] 使用完整包列表安装..."
    pip install -r pip_requirements_full.txt --no-deps 2>/dev/null || {
        echo "  [WARN] 部分包安装失败，回退到基础依赖..."
        pip install -r requirements.txt
    }
else
    echo "  [INFO] 使用requirements.txt安装..."
    pip install -r requirements.txt
fi

# 4. 下载大模型（如果本地没有）
echo ""
echo "[4/7] 检查大模型..."
MODEL_DIR="$HOME/Qwen/$MODEL_NAME"

# 检查关键模型文件（4个safetensors分片 + config.json）
SAFETENSOR_COUNT=$(find "$MODEL_DIR" -name "*.safetensors" 2>/dev/null | wc -l)
HAS_CONFIG=$(test -f "$MODEL_DIR/config.json" && echo "yes" || echo "no")

if [ "$SAFETENSOR_COUNT" -ge 4 ] && [ "$HAS_CONFIG" = "yes" ]; then
    MODEL_SIZE=$(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1)
    echo "  [OK] 模型文件已存在: $MODEL_DIR ($MODEL_SIZE)"
    echo "  [INFO] 检测到 ${SAFETENSOR_COUNT} 个 safetensors 分片 + config.json"
    echo "  [TIP] 如需重新下载，请先删除: rm -rf $MODEL_DIR"
else
    if [ -d "$MODEL_DIR" ]; then
        echo "  [WARN] 模型目录存在但文件不完整 (safetensors: ${SAFETENSOR_COUNT}/4, config: ${HAS_CONFIG})"
        echo "  [INFO] 将重新下载完整模型..."
    fi
    echo "  [INFO] 下载模型 ${MODEL_NAME} (~15GB)..."
    echo "  [INFO] 使用HF镜像: $HF_MIRROR"
    echo "  [TIP] 如果已从本地上传模型文件到 $MODEL_DIR，此步骤将自动跳过"
    
    # 检查磁盘空间（需要至少16GB）
    AVAIL_KB=$(df -k "$HOME" | tail -1 | awk '{print $4}')
    AVAIL_GB=$((AVAIL_KB / 1024 / 1024))
    echo "  [INFO] 磁盘可用空间: ${AVAIL_GB}GB"
    if [ "$AVAIL_GB" -lt 16 ]; then
        echo "  [WARN] 磁盘空间可能不足（需要~15GB），请清理空间或从本地上传模型"
    fi
    
    export HF_ENDPOINT=$HF_MIRROR
    
    pip install huggingface_hub -q
    mkdir -p "$HOME/Qwen"
    huggingface-cli download Qwen/$MODEL_NAME --local-dir "$MODEL_DIR"
    echo "  [OK] 模型下载完成"
fi

# 5. 下载Embedding模型
echo ""
echo "[5/7] 检查Embedding模型 (bge-small-zh-v1.5)..."

# 检查HuggingFace缓存目录
EMBEDDING_CACHE="$HOME/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5"
if [ -d "$EMBEDDING_CACHE" ]; then
    EMBEDDING_SIZE=$(du -sh "$EMBEDDING_CACHE" 2>/dev/null | cut -f1)
    echo "  [OK] Embedding模型缓存已存在 ($EMBEDDING_SIZE)"
    echo "  [TIP] 如需重新下载，请先删除: rm -rf $EMBEDDING_CACHE"
else
    echo "  [INFO] 下载Embedding模型 (~100MB)..."
    echo "  [INFO] 使用HF镜像: $HF_MIRROR"
    echo "  [TIP] 如果已从本地上传到 $EMBEDDING_CACHE，此步骤将自动跳过"
    export HF_ENDPOINT=$HF_MIRROR
    pip install sentence-transformers -q
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5')"
    echo "  [OK] Embedding模型下载完成"
fi

# 验证Embedding模型可用性
echo "  [INFO] 验证Embedding模型..."
python -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
print('  [OK] Embedding模型加载验证通过')
" 2>/dev/null || echo "  [WARN] Embedding模型验证失败，后续构建知识库时可能出错"

# 6. 构建知识库
echo ""
echo "[6/7] 构建向量知识库..."
cd "$PROJECT_DIR"
if [ -d "chroma_db" ] && [ "$(ls -A chroma_db | wc -l)" -gt 0 ]; then
    echo "  [OK] 知识库已存在，跳过构建"
else
    python build_knowledge_base.py <<< "y"
fi

# 7. 验证测试
echo ""
echo "[7/7] 运行验证测试..."

# 启动vLLM（后台运行）
echo "  [INFO] 启动vLLM推理服务..."
cd "$MODEL_DIR"
nohup vllm serve . --host 0.0.0.0 --port 8000 --served-model-name $MODEL_NAME > /tmp/vllm.log 2>&1 &
VLLM_PID=$!
echo "  [INFO] vLLM PID: $VLLM_PID"

# 等待vLLM就绪
echo "  [INFO] 等待vLLM启动（约60秒）..."
for i in $(seq 1 60); do
    if curl -s http://localhost:8000/v1/models > /dev/null 2>&1; then
        echo "  [OK] vLLM服务已就绪"
        break
    fi
    if [ $i -eq 60 ]; then
        echo "  [WARN] vLLM启动超时，请检查 /tmp/vllm.log"
    fi
    sleep 2
done

# 运行RAG测试
cd "$PROJECT_DIR"
python test_rag.py

# 完成
echo ""
echo "============================================================"
echo "  环境恢复完成!"
echo ""
echo "  启动聊天界面:"
echo "    conda activate $CONDA_ENV_NAME"
echo "    cd $PROJECT_DIR"
echo "    streamlit run app.py --server.port 6006"
echo ""
echo "  vLLM服务地址: http://localhost:8000/v1"
echo "  查看vLLM日志: tail -f /tmp/vllm.log"
echo ""
echo "  【备份模型到本地】（换服务器时可快速恢复）"
echo "    scp -P <SSH端口> -r root@服务器IP:~/Qwen 本地保存目录"
echo "    scp -P <SSH端口> -r root@服务器IP:~/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5 本地保存目录"
echo "============================================================"
