# 📧 openclaw-plugin-email

OpenClaw 邮箱插件 - 支持 IMAP/SMTP、邮件 Relay 和本地 RAG 知识库（使用 FAISS）

## ✨ 功能特性

- ✅ **IMAP 收信** - 连接阿里邮箱/任意 IMAP 邮箱读取邮件
- ✅ **SMTP 发信** - 通过 SMTP 发送邮件
- ✅ **FAISS RAG 知识库** - 使用 Facebook FAISS 进行向量语义搜索
- ✅ **本地缓存** - 所有邮件向量化后本地存储，保护隐私
- ✅ **OpenClaw 集成** - 提供 6 个工具供 AI 调用

## 🚀 快速开始

### 1. 安装依赖

```bash
cd ~/Documents/openclaw-plugin-gen
npm install
npm run build
```

### 2. 配置 OpenClaw

在 OpenClaw 配置中添加插件配置：

```json
{
  "plugins": {
    "email": {
      "enabled": true,
      "accounts": [
        {
          "id": "aliyun",
          "name": "阿里邮箱",
          "email": "your-email@aliyun.com",
          "imap": {
            "host": "imap.aliyun.com",
            "port": 993,
            "secure": true
          },
          "smtp": {
            "host": "smtp.aliyun.com",
            "port": 465,
            "secure": true
          },
          "auth": {
            "user": "your-email@aliyun.com",
            "pass": "your-app-password"
          },
          "rag": {
            "enabled": true,
            "indexPath": "~/.openclaw/plugins/email/faiss-index"
          }
        }
      ],
      "syncInterval": 300000
    }
  }
}
```

### 3. 链接到 OpenClaw

```bash
# 在插件目录创建链接
cd ~/Documents/openclaw-plugin-gen
npm link

# 在 OpenClaw 目录链接插件
cd ~/.npm-global/lib/node_modules/openclaw
npm link @openclaw/email
```

### 4. 重启 OpenClaw

```bash
openclaw gateway restart
```

## 🛠️ 可用工具

插件提供 6 个工具供 OpenClaw AI 调用：

### 1. `email_search` - 语义搜索邮件

使用 FAISS 向量搜索查找相关邮件。

```json
{
  "name": "email_search",
  "parameters": {
    "query": "项目进度",
    "accountId": "aliyun",
    "limit": 5
  }
}
```

### 2. `email_get` - 获取邮件详情

获取指定邮件的完整内容。

```json
{
  "name": "email_get",
  "parameters": {
    "accountId": "aliyun",
    "emailId": "12345"
  }
}
```

### 3. `email_send` - 发送邮件

通过指定邮箱账户发送邮件。

```json
{
  "name": "email_send",
  "parameters": {
    "accountId": "aliyun",
    "to": ["recipient@example.com"],
    "subject": "会议通知",
    "text": "明天下午 3 点开会..."
  }
}
```

### 4. `email_sync` - 同步邮件

手动同步邮箱账户（可选指定账户）。

```json
{
  "name": "email_sync",
  "parameters": {
    "accountId": "aliyun"
  }
}
```

### 5. `email_list_accounts` - 列出账户

列出所有配置的邮箱账户。

```json
{
  "name": "email_list_accounts",
  "parameters": {}
}
```

### 6. `email_rag_stats` - RAG 统计

获取 RAG 索引的统计信息。

```json
{
  "name": "email_rag_stats",
  "parameters": {
    "accountId": "aliyun"
  }
}
```

## 💡 使用示例

### 搜索邮件

```
/agent 帮我找一下上周关于项目进度的邮件
```

AI 会调用 `email_search` 工具，使用 FAISS 语义搜索找到最相关的邮件。

### 发送邮件

```
/agent 给 team@example.com 发个邮件，主题是"会议通知"，内容是"明天下午 3 点开会"
```

### 分析邮件

```
/agent 总结一下最近收到的所有客户反馈邮件
```

AI 会先搜索相关邮件，然后阅读内容并生成总结。

## 🔧 开发

```bash
# 开发模式（监听编译）
npm run dev

# 构建
npm run build

# 清理
rm -rf dist/
```

## 📁 项目结构

```
openclaw-plugin-email/
├── src/
│   ├── index.ts              # 插件入口
│   ├── services/
│   │   └── email-service.ts  # IMAP/SMTP 服务
│   └── rag/
│       └── rag-service.ts    # FAISS RAG 服务
├── dist/                      # 编译输出
├── package.json
├── tsconfig.json
├── README.md
└── DEVELOPMENT.md
```

## 🔐 安全注意事项

1. **凭据存储** - 使用 OpenClaw 的 secret 管理，不要硬编码密码
2. **SSL/TLS** - 始终启用加密连接（secure: true）
3. **本地存储** - FAISS 索引存储在本地，确保文件权限正确
4. **访问控制** - 限制工具的访问权限

## 📊 性能优化

- **FAISS 向量搜索** - O(log N) 复杂度，支持百万级邮件
- **增量同步** - 只同步未读邮件，避免重复处理
- **批量处理** - 批量添加向量到索引
- **本地缓存** - 索引持久化到磁盘，重启后快速加载

## 🚧 待办事项

- [ ] 实现邮件 Relay 功能（自动转发）
- [ ] 支持真正的嵌入模型（如 Xenova Transformers）
- [ ] 添加邮件附件索引
- [ ] 实现邮件分类/标签
- [ ] 添加单元测试
- [ ] 支持多账户联合搜索
- [ ] 添加邮件摘要生成

## 📄 许可证

MIT

## 🤝 贡献

欢迎提交 Issue 和 PR！这是一个开源项目，旨在为 OpenClaw 社区提供完整的邮箱管理解决方案。
