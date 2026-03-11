#!/bin/bash
# 邮箱插件快速启动脚本

echo "🦞 OpenClaw 邮箱插件 - 快速启动"
echo "================================"
echo ""

# 检查模型
if [ ! -d ~/models/embedding/bge-small-zh-v1.5-onnx/onnx ]; then
    echo "❌ BGE 模型未下载"
    echo "   运行：bash scripts/download-model.sh"
    exit 1
fi
echo "✅ BGE 模型已就绪"

# 检查 Python 依赖
if ! python3 -c "import onnxruntime" 2>/dev/null; then
    echo "❌ Python onnxruntime-gpu 未安装"
    echo "   运行：pip3 install onnxruntime-gpu --break-system-packages"
    exit 1
fi
echo "✅ Python onnxruntime-gpu 已就绪"

# 检查配置
if [ ! -f ~/.openclaw/plugins/email/config.json ]; then
    echo "❌ 邮箱配置不存在"
    echo "   创建配置文件：~/.openclaw/plugins/email/config.json"
    exit 1
fi
echo "✅ 邮箱配置已就绪"

# 检查插件
if [ ! -d ~/.npm-global/lib/node_modules/openclaw/plugins/email ]; then
    echo "❌ 插件未安装"
    echo "   运行：npm run build && npm link"
    exit 1
fi
echo "✅ 插件已安装"

echo ""
echo "🎉 所有检查通过！"
echo ""
echo "📧 邮箱账户:"
echo "   xiexun@orbbec.com"
echo "   IMAP: imap.qiye.aliyun.com:993"
echo "   SMTP: smtp.qiye.aliyun.com:465"
echo ""
echo "🚀 使用方法:"
echo "   /agent 我有新邮件吗？"
echo "   /agent 帮我找一下关于项目的邮件"
echo "   /agent 检查邮箱 GPU 状态"
echo ""
echo "📊 性能指标:"
echo "   GPU 加速：44ms/条"
echo "   收件箱：604 封邮件"
echo ""
