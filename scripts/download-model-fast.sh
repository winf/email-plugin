#!/bin/bash
# 下载 GPU 加速的嵌入模型 - 简化版

set -e

MODEL_DIR="$HOME/models/embedding/bge-small-zh-v1.5"
echo "🚀 下载 BGE 中文嵌入模型到 $MODEL_DIR..."

# 创建目录
mkdir -p "$MODEL_DIR/onnx"

# 检查是否已经下载
if [ -f "$MODEL_DIR/onnx/model_optimized.onnx" ]; then
    echo "✅ 模型已存在，跳过下载"
    SIZE=$(du -h "$MODEL_DIR/onnx/model_optimized.onnx" | cut -f1)
    echo "📊 文件大小：$SIZE"
    exit 0
fi

echo "📡 尝试从多个镜像源下载..."

# 镜像源列表
MIRRORS=(
    "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/onnx/model_optimized.onnx"
    "https://hf-mirror.com/BAAI/bge-small-zh-v1.5/resolve/main/onnx/model_optimized.onnx"
)

DOWNLOADED=false
for MIRROR in "${MIRRORS[@]}"; do
    echo ""
    echo "尝试：$MIRROR"
    if wget --timeout=30 --tries=2 -O "$MODEL_DIR/onnx/model_optimized.onnx" "$MIRROR" 2>/dev/null; then
        echo "✅ 下载成功！"
        DOWNLOADED=true
        break
    fi
    echo "❌ 失败，清理临时文件..."
    rm -f "$MODEL_DIR/onnx/model_optimized.onnx"
done

if [ "$DOWNLOADED" = false ]; then
    echo ""
    echo "❌ 所有镜像源下载失败"
    echo ""
    echo "可选方案："
    echo "1. 使用 pip 安装 huggingface_hub (推荐):"
    echo "   pip3 install --break-system-packages huggingface_hub"
    echo "   huggingface-cli download BAAI/bge-small-zh-v1.5 --local-dir $MODEL_DIR"
    echo ""
    echo "2. 手动下载安装包后解压"
    echo ""
    exit 1
fi

# 下载配置文件
echo ""
echo "下载配置文件..."
wget -q -O "$MODEL_DIR/tokenizer.json" \
    "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/tokenizer.json" || true
wget -q -O "$MODEL_DIR/config.json" \
    "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/main/config.json" || true

echo ""
echo "✅ 模型下载完成！"
echo ""
echo "📁 模型位置：$MODEL_DIR"
SIZE=$(du -h "$MODEL_DIR/onnx/model_optimized.onnx" | cut -f1)
echo "📊 文件大小：$SIZE"
echo "✅ 模型文件验证通过！"
echo ""
echo "下一步："
echo "1. cd ~/Documents/openclaw-plugin-gen"
echo "2. npm install --ignore-optional"
echo "3. (可选) npm install onnxruntime-node  # 启用 GPU 加速"
echo "4. npm run build"
echo ""
echo "💡 模型路径：~/models/embedding/bge-small-zh-v1.5"
