import type { OpenClawPluginApi } from "openclaw/plugin-sdk";
import { z } from "zod";
import { EmailService } from "./services/email-service.js";
import { RagService } from "./rag/rag-service.js";
import * as path from "path";
import * as fs from "fs";

// 隐藏邮箱地址，避免 QQ 机器人把 @ 识别为 URL
// 保留用户名，如 "junmo@orbbec.com" -> "junmo (邮箱)"
function maskEmail(from: string): string {
  return from.replace(/([a-zA-Z0-9._%+-]+)@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g, '$1 (邮箱)');
}

const emailAccountSchema = z.object({
  id: z.string(),
  name: z.string(),
  email: z.string().email(),
  imap: z.object({
    host: z.string(),
    port: z.number().default(993),
    secure: z.boolean().default(true),
  }),
  smtp: z.object({
    host: z.string(),
    port: z.number().default(465),
    secure: z.boolean().default(true),
  }),
  auth: z.object({
    user: z.string(),
    pass: z.string(),
  }),
  rag: z
    .object({
      enabled: z.boolean().default(true),
      indexPath: z.string(),
    })
    .optional(),
});

const pluginConfigSchema = z.object({
  enabled: z.boolean().default(true),
  accounts: z.array(emailAccountSchema),
  syncInterval: z.number().default(300000),
  rebuildIndex: z.boolean().default(false), // 重建索引模式
  useGpu: z.boolean().default(false), // 是否使用 GPU 加速，默认使用 CPU
});

// 使用 Map 存储多账户服务实例，避免模块变量泄露
const servicesMap = new Map<string, { email: EmailService; rag: RagService }>();

// 模块级变量存储配置和 API 引用
let _api: OpenClawPluginApi | null = null;
let _pluginConfig: any = null;
let _accounts: any[] = [];
let _modelPath: string = "";
let _rebuildIndex: boolean = false;

/**
 * 异步初始化服务（在 register 中 fire-and-forget 调用）
 */
async function initializeServices() {
  if (!_api || !_pluginConfig || _accounts.length === 0) {
    return;
  }

  const logger = _api.logger;
  logger.info("[Email] Initializing services...");

  // 为每个账户初始化服务
  for (const account of _accounts) {
    try {
      const emailService = new EmailService([account], logger);
      const ragService = new RagService(logger, _pluginConfig.useGpu || false);

      if (account.rag?.enabled) {
        await ragService.initializeIndex(account.id, account.rag.indexPath, _modelPath);
      }

      // 初始同步
      await emailService.syncAccount(account.id, ragService);

      servicesMap.set(account.id, { email: emailService, rag: ragService });
      logger.info(`[Email] Account ${account.id} initialized`);
    } catch (error) {
      logger.error(`[Email] Failed to initialize account ${account.id}: ${error}`);
    }
  }

  // 定时同步
  const syncInterval = _pluginConfig.syncInterval || 300000;
  setInterval(async () => {
    try {
      for (const [accountId, services] of servicesMap.entries()) {
        await services.email.syncAccount(accountId, services.rag);
      }
    } catch (error) {
      logger.error(`[Email] Scheduled sync failed: ${error}`);
    }
  }, syncInterval);

  logger.info(`[Email] Services initialized successfully with ${_accounts.length} account(s)`);
}

export default {
  id: "email",
  name: "Email",
  description: "Email plugin with IMAP/SMTP and RAG knowledge base using FAISS",
  configSchema: pluginConfigSchema,

  /**
   * 注册方法（同步）：注册工具并启动异步初始化
   */
  register(api: OpenClawPluginApi) {
    const logger = api.logger;
    logger.info("[Email] Plugin registering...");

    // 保存 API 引用供 initializeServices 使用
    _api = api;

    const config = api.runtime.config.loadConfig();
    // 尝试从 plugins.entries.email.config 读取配置 (来自 openclaw.json)
    _pluginConfig = (config as any).plugins?.entries?.email?.config as any;

    // 如果没找到，尝试从 plugins.email 读取配置 (来自 config.json)
    if (!_pluginConfig) {
      _pluginConfig = (config as any).plugins?.email as any;
    }

    if (!_pluginConfig) {
      logger.warn("[Email] No email config found, plugin disabled");
      return;
    }

    if (_pluginConfig.enabled === false) {
      logger.info("[Email] Plugin disabled in config");
      return;
    }

    _accounts = _pluginConfig.accounts || [];
    if (_accounts.length === 0) {
      logger.warn("[Email] No accounts configured");
      return;
    }

    _modelPath = (_pluginConfig.modelPath as string) || `${process.env.HOME}/models/embedding/bge-small-zh`;
    _rebuildIndex = _pluginConfig.rebuildIndex || false; // 重建索引模式

    logger.info(`[Email] Found ${_accounts.length} account(s) to configure${_rebuildIndex ? ' (rebuild mode)' : ''}`);

    // 注册工具（同步注册，execute 可以是异步的）
    api.registerTool({
      name: "email_search",
      description: "搜索已同步的历史邮件。当用户用自然语言询问周报、测试报告、项目进展、会议纪要、提测邮件、某人发过的邮件、某个主题的邮件内容时，优先调用此工具。支持关键词搜索和语义搜索，当查询包含周报时返回全部周报邮件。",
      parameters: z.object({
        query: z.string().describe("用户想查找的邮件主题、关键词或自然语言问题，例如: 项目周报、最近测试报告、张三发过的提测邮件"),
        accountId: z.string().describe("邮箱账户 ID,企业邮箱使用 orbbec"),
        limit: z.number().optional().describe("普通搜索返回的结果数量,周报搜索会忽略该限制并返回全部周报"),
      }),
      label: "搜索历史邮件",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_search called with query: "${params.query}", accountId: "${params.accountId}", limit: ${params.limit}`);

        if (!params.accountId) {
          return { content: [{ type: "text", text: "❌ 缺少 accountId 参数" }], details: {} };
        }

        const services = servicesMap.get(params.accountId);
        if (!services?.rag) {
          return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未初始化` }], details: {} };
        }

        try {
          const results = await services.rag.search(params.accountId, params.query, params.limit);
          if (results.length === 0) {
            return { content: [{ type: "text", text: "📭 未找到相关邮件\n\n💡 提示：可以尝试用更通用的关键词，如「周报」「测试报告」「项目」等" }], details: {} };
          }

          // 优化返回格式，便于 Agent 后续调用 email_get
          const text = results.map((r: any, idx: number) => {
            const scorePercent = (r.score * 100).toFixed(1);
            const preview = r.email.text ? r.email.text.substring(0, 200).replace(/\n/g, ' ').replace(/[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g, '(邮箱)') : '(无正文)';
            return `[${idx + 1}] 📧 ${r.email.subject}\n    📤 发件人：${maskEmail(r.email.from)}\n    📅 时间：${r.email.date}\n    🎯 相似度：${scorePercent}%\n    📋 邮件ID：${r.email.id}\n    📝 预览：${preview}...`;
          }).join("\n\n");

          const helpText = results.length > 0
            ? `\n\n💡 想查看完整内容？请用 email_get 工具，传入上面显示的「邮件ID」`
            : "";

          return {
            content: [{ type: "text", text: text + helpText }],
            details: {
              count: results.length,
              // 把每个结果的 emailId 存到 details 里，方便 Agent 后续读取
              results: results.map((r: any, idx: number) => ({
                index: idx + 1,
                emailId: r.email.id,
                subject: r.email.subject,
                from: r.email.from,
                date: r.email.date,
                score: r.score,
              })),
            },
          };

          // 保存最近搜索结果，供 email_get_by_index 使用
          lastSearchResults = results;
        } catch (e) {
          logger.error(`[Tool] email_search failed: ${e}`);
          return { content: [{ type: "text", text: "❌ 搜索失败" }], details: {} };
        }
      },
    });

    api.registerTool({
      name: "email_get",
      description: "根据邮件ID读取指定邮件的完整正文。**必须提供邮件ID**才能调用此工具。当用户说「读取ID为314的邮件」「把这封邮件完整内容发给我」「查看某个邮件的正文」时，必须让用户提供邮件ID（emailId），然后用此工具读取。邮件ID可以从 email_search 返回结果中获得（显示为「邮件ID」或「🔖 ID」）。",
      parameters: z.object({
        accountId: z.string().describe("邮箱账户 ID;企业邮箱使用 orbbec"),
        emailId: z.string().describe("邮件ID(emailId),必须是有效的数字ID,如 260、314、322 等.用户在搜索结果中可以看到每封邮件的 ID"),
      }),
      label: "按邮件ID读取",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_get called with accountId: "${params.accountId}", emailId: "${params.emailId}"`);

        const services = servicesMap.get(params.accountId);
        if (!services?.rag) {
          return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未初始化` }], details: {} };
        }

        const email = await services.rag.getFullEmailContent(params.accountId, params.emailId);
        if (!email) {
          return { content: [{ type: "text", text: "📭 邮件未找到" }], details: {} };
        }

        // 构建更友好的邮件内容展示
        const text = [
          `📧 邮件主题：${email.subject}`,
          ``,
          `📤 发件人：${maskEmail(email.from)}`,
          `📥 收件人：${Array.isArray(email.to) ? email.to.join(", ") : email.to}`,
          `📅 发送时间：${email.date}`,
          `🔖 邮件ID：${email.id}`,
          ``,
          `━━━━━━━━━━━━━━━━━━━━`,
          `📝 正文内容：`,
          `━━━━━━━━━━━━━━━━━━━━`,
          email.text || "(无正文)",
        ].join("\n");

        return {
          content: [{ type: "text", text }],
          details: {
            emailId: email.id,
            subject: email.subject,
            from: email.from,
            date: email.date,
            messageId: email.messageId,
            hasText: !!email.text,
          },
        };
      },
    });

    // 新增：读取最近一次搜索结果的第 N 封邮件（便捷工具）
    let lastSearchResults: any[] = [];

    api.registerTool({
      name: "email_get_by_index",
      description: "读取最近一次搜索结果的第 N 封邮件的完整内容。**重要前提**：必须先调用 email_search 进行搜索后才能使用！当用户说「读取第 3 封邮件」「查看第 1 封的全文」「看看刚才搜索结果里第二封」「把第 5 封的正文发给我」时调用此工具。如果用户没有指定序号但知道邮件主题，可以让用户提供邮件ID后改用 email_get 工具。索引从 1 开始。注意：如果当前会话没有执行过 email_search，此工具会返回错误。",
      parameters: z.object({
        accountId: z.string().describe("邮箱账户 ID;企业邮箱使用 orbbec"),
        index: z.number().describe("邮件序号,从 1 开始,必须是最近一次 email_search 返回结果中的有效序号(范围 1-当前搜索结果数量)"),
      }),
      label: "按序号读取邮件",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_get_by_index called with accountId: "${params.accountId}", index: ${params.index}`);

        const idx = params.index - 1; // 转为 0-based
        if (idx < 0 || idx >= lastSearchResults.length) {
          return {
            content: [{
              type: "text",
              text: `❌ 无效的邮件序号 ${params.index}。最近一次搜索共有 ${lastSearchResults.length} 封邮件，序号范围 1-${lastSearchResults.length}`
            }],
            details: {}
          };
        }

        const targetEmail = lastSearchResults[idx];
        logger.info(`[Tool] email_get_by_index: reading emailId=${targetEmail.email.id}`);

        const services = servicesMap.get(params.accountId);
        if (!services?.rag) {
          return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未初始化` }], details: {} };
        }

        const fullEmail = await services.rag.getFullEmailContent(params.accountId, targetEmail.email.id);
        if (!fullEmail) {
          return { content: [{ type: "text", text: "📭 邮件未找到" }], details: {} };
        }

        const text = [
          `📧 邮件主题：${fullEmail.subject}`,
          ``,
          `📤 发件人：${maskEmail(fullEmail.from)}`,
          `📥 收件人：${Array.isArray(fullEmail.to) ? fullEmail.to.join(", ") : fullEmail.to}`,
          `📅 发送时间：${fullEmail.date}`,
          `🔖 邮件ID：${fullEmail.id}`,
          ``,
          `━━━━━━━━━━━━━━━━━━━━`,
          `📝 正文内容：`,
          `━━━━━━━━━━━━━━━━━━━━`,
          fullEmail.text || "(无正文)",
        ].join("\n");

        return {
          content: [{ type: "text", text }],
          details: {
            emailId: fullEmail.id,
            index: params.index,
            subject: fullEmail.subject,
          },
        };
      },
    });

    api.registerTool({
      name: "email_send",
      description: "发送邮件。当用户明确要求发邮件、回复邮件、通知某人、把某段内容整理后发给指定收件人时调用此工具。仅在用户明确表达发送意图时使用。",
      parameters: z.object({
        accountId: z.string().describe("发件邮箱账户 ID;企业邮箱使用 orbbec"),
        to: z.array(z.string()).min(1).describe("收件人邮箱地址列表"),
        subject: z.string().describe("邮件主题"),
        text: z.string().describe("纯文本邮件正文"),
      }),
      label: "发送邮件",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_send called with accountId: "${params.accountId}", toCount: ${params.to?.length || 0}, subject: "${params.subject}"`);

        const services = servicesMap.get(params.accountId);
        if (!services?.email) {
          return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未初始化` }], details: {} };
        }

        try {
          await services.email.sendEmail(params.accountId, params.to, params.subject, params.text);
          return { content: [{ type: "text", text: `✅ 邮件已发送到 ${params.to.join(", ")}` }], details: {} };
        } catch (e) {
          logger.error(`[Tool] email_send failed: ${e}`);
          return { content: [{ type: "text", text: "❌ 发送失败" }], details: {} };
        }
      },
    });

    api.registerTool({
      name: "email_get_recent",
      description: "获取最近的邮件列表。当用户说「最近有什么邮件」「看看最新收到的邮件」「最近收到的重要邮件有哪些」时调用此工具。返回按时间倒序排列的最近邮件摘要。",
      parameters: z.object({
        accountId: z.string().describe("邮箱账户 ID;企业邮箱使用 orbbec"),
        limit: z.number().optional().describe("返回最近多少封邮件,默认 10 封"),
      }),
      label: "查看最近邮件",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_get_recent called with accountId: "${params.accountId}", limit: ${params.limit}`);

        const services = servicesMap.get(params.accountId);
        if (!services?.rag) {
          return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未初始化` }], details: {} };
        }

        try {
          const indexData = services.rag.getIndexData();
          if (!indexData || indexData.documents.length === 0) {
            return { content: [{ type: "text", text: "📭 暂无已同步的邮件" }], details: {} };
          }

          // 按时间倒序排列
          const sortedDocs = [...indexData.documents].sort((a, b) => {
            const dateA = new Date(a.metadata.date).getTime();
            const dateB = new Date(b.metadata.date).getTime();
            return dateB - dateA;
          });

          const limit = Math.min(params.limit || 10, sortedDocs.length);
          const recentDocs = sortedDocs.slice(0, limit);

          const indexDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "faiss-index");
          const results = [];

          for (let i = 0; i < recentDocs.length; i++) {
            const doc = recentDocs[i];
            const emailFile = path.join(indexDir, `${params.accountId}-${doc.id}.json`);
            try {
              let fullEmail;
              if (fs.existsSync(emailFile)) {
                fullEmail = JSON.parse(fs.readFileSync(emailFile, "utf-8"));
              } else {
                fullEmail = {
                  id: doc.id,
                  subject: doc.metadata.subject,
                  from: doc.metadata.from,
                  to: doc.metadata.to,
                  date: doc.metadata.date,
                  text: doc.metadata.text,
                };
              }
              const preview = fullEmail.text ? fullEmail.text.substring(0, 100).replace(/\n/g, ' ').replace(/[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g, '(邮箱)') : '(无正文)';
              results.push({
                index: i + 1,
                emailId: fullEmail.id,
                subject: fullEmail.subject,
                from: fullEmail.from,
                date: fullEmail.date,
                preview: preview + '...',
              });
            } catch (err) {
              logger.warn(`[Tool] Failed to load email ${doc.id}: ${err}`);
            }
          }

          const text = results.map((r) =>
            `[${r.index}] 📧 ${r.subject}\n    📤 ${r.from}\n    📅 ${r.date}\n    🔖 ID: ${r.emailId}\n    📝 ${r.preview}`
          ).join("\n\n");

          const helpText = `\n\n💡 想查看完整内容？请用 email_get 工具，传入上面显示的「ID」`;

          return {
            content: [{ type: "text", text: "📬 最近收到的邮件：\n\n" + text + helpText }],
            details: { count: results.length, results },
          };
        } catch (e) {
          logger.error(`[Tool] email_get_recent failed: ${e}`);
          return { content: [{ type: "text", text: "❌ 获取最近邮件失败" }], details: {} };
        }
      },
    });

    // 新增：按日期范围查询邮件
    api.registerTool({
      name: "email_get_by_date_range",
      description: "查询指定日期范围内的所有邮件。当用户说「本周一以来的邮件」「查询3月1日到3月5日的邮件」「上周的邮件有哪些」「查看这个月的所有邮件」时调用此工具。支持自然语言日期描述，如「本周」「上周」「本月」「2024年1月」等。",
      parameters: z.object({
        accountId: z.string().describe("邮箱账户 ID;企业邮箱使用 orbbec"),
        startDate: z.string().describe("开始日期，支持格式：YYYY-MM-DD 或自然语言如「本周一」「2024-01-01」「上月」"),
        endDate: z.string().describe("结束日期，支持格式：YYYY-MM-DD 或自然语言如「今天」「本周三」「2024-01-31」"),
      }),
      label: "按日期范围查询邮件",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_get_by_date_range called with accountId: "${params.accountId}", startDate: "${params.startDate}", endDate: "${params.endDate}"`);

        const services = servicesMap.get(params.accountId);
        if (!services?.rag) {
          return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未初始化` }], details: {} };
        }

        try {
          // 解析日期
          const startDateStr = params.startDate;
          const endDateStr = params.endDate;
          let startDate = parseNaturalDate(startDateStr);
          let endDate = parseNaturalDate(endDateStr);

          if (!startDate || !endDate) {
            return { content: [{ type: "text", text: "❌ 日期格式不正确，请使用 YYYY-MM-DD 格式或自然语言如「本周一」「2024-01-01」" }], details: {} };
          }

          // 如果开始日期是具体某天（如本周一），结束日期是"今天"，则只查当天
          const startIsSpecificDay = isSpecificWeekday(startDateStr);
          const endIsToday = endDateStr.toLowerCase() === "今天" || endDateStr.toLowerCase() === "today";
          if (startIsSpecificDay && endIsToday) {
            // 只查开始日期那一天
            endDate = new Date(startDate);
            endDate.setHours(23, 59, 59, 999);
          } else {
            // 结束日期设为当天最后一秒
            endDate.setHours(23, 59, 59, 999);
          }

          const indexData = services.rag.getIndexData();
          if (!indexData || indexData.documents.length === 0) {
            return { content: [{ type: "text", text: "📭 暂无已同步的邮件" }], details: {} };
          }

          // 按日期过滤
          const filteredDocs = indexData.documents.filter(doc => {
            const docDate = new Date(doc.metadata.date);
            return docDate >= startDate && docDate <= endDate;
          });

          // 按时间倒序
          const sortedDocs = filteredDocs.sort((a, b) => {
            return new Date(b.metadata.date).getTime() - new Date(a.metadata.date).getTime();
          });

          if (sortedDocs.length === 0) {
            return { content: [{ type: "text", text: `📭 ${params.startDate} 至 ${params.endDate} 期间没有找到邮件` }], details: {} };
          }

          const text = sortedDocs.map((doc, idx) => {
            const date = new Date(doc.metadata.date).toLocaleString("zh-CN");
            return `[${idx + 1}] 📧 ${doc.metadata.subject}\n    📤 发件人：${maskEmail(doc.metadata.from)}\n    📅 时间：${date}\n    🔖 ID：${doc.id}`;
          }).join("\n\n");

          const dateRange = `${startDate.toLocaleDateString("zh-CN")} - ${endDate.toLocaleDateString("zh-CN")}`;

          return {
            content: [{ type: "text", text: `📬 ${dateRange} 期间的邮件（共 ${sortedDocs.length} 封）：\n\n${text}` }],
            details: { count: sortedDocs.length, startDate: dateRange },
          };
        } catch (e) {
          logger.error(`[Tool] email_get_by_date_range failed: ${e}`);
          return { content: [{ type: "text", text: "❌ 查询失败" }], details: {} };
        }
      },
    });

    // 新增：按日期范围 + 语义搜索
    api.registerTool({
      name: "email_search_by_date_range",
      description: "在指定日期范围内语义搜索邮件。当用户说「本周关于项目的邮件」「上周周报邮件」「本月测试报告」「3月份关于GPU的邮件」时调用此工具。先按日期过滤，再进行语义搜索。",
      parameters: z.object({
        accountId: z.string().describe("邮箱账户 ID;企业邮箱使用 orbbec"),
        query: z.string().describe("搜索关键词或自然语言问题，如：项目进度、周报、测试报告、GPU问题"),
        startDate: z.string().describe("开始日期，支持格式：YYYY-MM-DD 或自然语言如「本周一」「2024-01-01」「上月」"),
        endDate: z.string().describe("结束日期，支持格式：YYYY-MM-DD 或自然语言如「今天」「本周三」「2024-01-31」"),
        limit: z.number().optional().describe("返回结果数量，默认 5"),
      }),
      label: "日期范围语义搜索",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_search_by_date_range called with accountId: "${params.accountId}", query: "${params.query}", startDate: "${params.startDate}", endDate: "${params.endDate}"`);

        const services = servicesMap.get(params.accountId);
        if (!services?.rag) {
          return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未初始化` }], details: {} };
        }

        try {
          // 解析日期
          const startDateStr = params.startDate;
          const endDateStr = params.endDate;
          let startDate = parseNaturalDate(startDateStr);
          let endDate = parseNaturalDate(endDateStr);

          if (!startDate || !endDate) {
            return { content: [{ type: "text", text: "❌ 日期格式不正确，请使用 YYYY-MM-DD 格式或自然语言如「本周一」「2024-01-01」" }], details: {} };
          }

          // 如果开始日期是具体某天（如本周一），结束日期是"今天"，则只查当天
          const startIsSpecificDay = isSpecificWeekday(startDateStr);
          const endIsToday = endDateStr.toLowerCase() === "今天" || endDateStr.toLowerCase() === "today";
          if (startIsSpecificDay && endIsToday) {
            // 只查开始日期那一天
            endDate = new Date(startDate);
            endDate.setHours(23, 59, 59, 999);
          } else {
            // 结束日期设为当天最后一秒
            endDate.setHours(23, 59, 59, 999);
          }

          endDate.setHours(23, 59, 59, 999);

          // 先获取日期范围内的所有文档
          const indexData = services.rag.getIndexData();
          if (!indexData || indexData.documents.length === 0) {
            return { content: [{ type: "text", text: "📭 暂无已同步的邮件" }], details: {} };
          }

          // 按日期过滤
          const filteredDocs = indexData.documents.filter(doc => {
            const docDate = new Date(doc.metadata.date);
            return docDate >= startDate && docDate <= endDate;
          });

          if (filteredDocs.length === 0) {
            return { content: [{ type: "text", text: `📭 ${params.startDate} 至 ${params.endDate} 期间没有找到邮件` }], details: {} };
          }

          // 对过滤后的文档进行语义搜索
          const results = await services.rag.searchInDocuments(filteredDocs, params.query, params.limit || 5);

          if (results.length === 0) {
            return { content: [{ type: "text", text: `📭 在 ${params.startDate} 至 ${params.endDate} 期间没有找到与「${params.query}」相关的邮件` }], details: {} };
          }

          const text = results.map((r: any, idx: number) => {
            const scorePercent = (r.score * 100).toFixed(1);
            const date = new Date(r.email.metadata.date).toLocaleString("zh-CN");
            const preview = r.email.metadata.text ? r.email.metadata.text.substring(0, 150).replace(/\n/g, ' ').replace(/[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g, '(邮箱)') : '(无正文)';
            return `[${idx + 1}] 📧 ${r.email.metadata.subject}\n    📤 发件人：${maskEmail(r.email.metadata.from)}\n    📅 时间：${date}\n    🎯 相似度：${scorePercent}%\n    🔖 ID：${r.email.id}\n    📝 预览：${preview}...`;
          }).join("\n\n");

          return {
            content: [{ type: "text", text: `🔍 在 ${params.startDate} 至 ${params.endDate} 期间搜索「${params.query}」的结果：\n\n${text}` }],
            details: { count: results.length, query: params.query, dateRange: `${params.startDate} - ${params.endDate}` },
          };
        } catch (e) {
          logger.error(`[Tool] email_search_by_date_range failed: ${e}`);
          return { content: [{ type: "text", text: "❌ 搜索失败" }], details: {} };
        }
      },
    });

    // 辅助函数：判断是否为具体某天（如本周一，而非本周）
    function isSpecificWeekday(dateStr: string): boolean {
      const lower = dateStr.toLowerCase();
      // 本周一到本周日、上周一到上周日
      const specificDays = [
        "本周一", "本周二", "本周三", "本周四", "本周五", "本周六", "本周日",
        "上周一", "上周二", "上周三", "上周四", "上周五", "上周六", "上周日"
      ];
      return specificDays.some(day => lower.includes(day));
    }

    // 辅助函数：解析自然语言日期
    function parseNaturalDate(dateStr: string): Date | null {
      const now = new Date();
      const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());

      // 尝试直接解析 YYYY-MM-DD 格式
      if (/^\d{4}-\d{2}-\d{2}$/.test(dateStr)) {
        const d = new Date(dateStr + "T00:00:00");
        if (!isNaN(d.getTime())) return d;
      }

      const lower = dateStr.toLowerCase();

      // 今天
      if (lower === "今天" || lower === "today") {
        return today;
      }

      // 昨天
      if (lower === "昨天" || lower === "yesterday") {
        const d = new Date(today);
        d.setDate(d.getDate() - 1);
        return d;
      }

      // 本周
      if (lower === "本周" || lower === "this week") {
        const d = new Date(today);
        const day = d.getDay();
        const diff = d.getDate() - day + (day === 0 ? -6 : 1); // 调整到周一
        return new Date(d.setDate(diff));
      }

      // 上周
      if (lower === "上周" || lower === "last week") {
        const d = new Date(today);
        const day = d.getDay();
        const diff = d.getDate() - day + (day === 0 ? -6 : 1) - 7;
        return new Date(d.setDate(diff));
      }

      // 本月
      if (lower === "本月" || lower === "this month") {
        return new Date(today.getFullYear(), today.getMonth(), 1);
      }

      // 上月
      if (lower === "上月" || lower === "last month") {
        return new Date(today.getFullYear(), today.getMonth() - 1, 1);
      }

      // 本周X (周一到周日)
      const weekDays = ["本周日", "本周一", "本周二", "本周三", "本周四", "本周五", "本周六"];
      for (let i = 0; i < weekDays.length; i++) {
        if (lower === weekDays[i] || lower === "本周" + ["日", "一", "二", "三", "四", "五", "六"][i]) {
          const d = new Date(today);
          const day = d.getDay();
          const diff = d.getDate() - day + (day === 0 ? -6 : 1) + i;
          return new Date(d.setDate(diff));
        }
      }

      // 上周X
      for (let i = 0; i < weekDays.length; i++) {
        if (lower === "上周" + ["日", "一", "二", "三", "四", "五", "六"][i]) {
          const d = new Date(today);
          const day = d.getDay();
          const diff = d.getDate() - day + (day === 0 ? -6 : 1) - 7 + i;
          return new Date(d.setDate(diff));
        }
      }

      return null;
    }

    api.registerTool({
      name: "email_sync",
      description: "同步邮箱，拉取最新邮件并为新邮件增量建立索引。当用户要求刷新邮件、同步最新邮件、导入新邮件、更新搜索索引时调用此工具。不会重建全部索引，只会处理新增邮件。",
      parameters: z.object({
        accountId: z.string().optional().describe("可选邮箱账户 ID;不填则同步所有已配置账户"),
      }),
      label: "同步最新邮件",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_sync called with accountId: "${params.accountId || 'ALL'}"`);

        try {
          if (params.accountId) {
            const services = servicesMap.get(params.accountId);
            if (!services) {
              return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未找到` }], details: {} };
            }
            await services.email.syncAccount(params.accountId, services.rag);
            return { content: [{ type: "text", text: `✅ 已同步账户 ${params.accountId}` }], details: {} };
          } else {
            // 同步所有账户
            for (const [accountId, services] of servicesMap.entries()) {
              await services.email.syncAccount(accountId, services.rag);
            }
            return { content: [{ type: "text", text: "✅ 已同步所有账户" }], details: {} };
          }
        } catch (e) {
          logger.error(`[Tool] email_sync failed: ${e}`);
          return { content: [{ type: "text", text: "❌ 同步失败" }], details: {} };
        }
      },
    });

    api.registerTool({
      name: "email_list_accounts",
      description: "列出当前可用的邮箱账户。当用户询问有哪些邮箱、可用账户、默认用哪个邮箱发送或搜索时调用此工具。",
      parameters: z.object({}),
      label: "列出邮箱账户",
      execute: async () => {
        logger.info(`[Tool] email_list_accounts called`);

        const accountIds = Array.from(servicesMap.keys());
        const text = accountIds.length > 0
          ? accountIds.map((id) => `📧 账户 ID: ${id}`).join("\n\n")
          : "未配置邮箱账户";
        return { content: [{ type: "text", text }], details: { count: accountIds.length } };
      },
    });

    api.registerTool({
      name: "email_rag_stats",
      description: "查看邮件索引统计信息。当用户想知道已同步多少邮件、索引大小、向量维度、本地缓存情况时调用此工具。",
      parameters: z.object({
        accountId: z.string().describe("邮箱账户 ID;企业邮箱使用 orbbec"),
      }),
      label: "查看索引统计",
      execute: async (_toolCallId: string, params: any) => {
        logger.info(`[Tool] email_rag_stats called with accountId: "${params.accountId}"`);

        const services = servicesMap.get(params.accountId);
        if (!services?.rag) {
          return { content: [{ type: "text", text: `❌ 账户 ${params.accountId} 未初始化` }], details: {} };
        }

        const stats = services.rag.getStats(params.accountId);
        if (!stats) {
          return { content: [{ type: "text", text: "📭 索引未找到" }], details: {} };
        }

        return {
          content: [{
            type: "text",
            text: `📊 RAG 索引统计\n` +
              `账户：${params.accountId}\n` +
              `邮件数量：${stats.totalDocuments} (本地文件：${stats.emailFiles})\n` +
              `向量维度：${stats.modelDim}\n` +
              `索引大小：${(stats.indexSize / 1024 / 1024).toFixed(2)} MB`,
          }],
          details: { ...stats },
        };
      },
    });

    api.registerTool({
      name: "email_gpu_status",
      description: "查看邮件向量化模型与 GPU 加速状态。当用户询问邮件搜索是否启用 GPU、当前是否走 CPU、向量模型是否正常时调用此工具。",
      parameters: z.object({}),
      label: "查看 GPU 状态",
      execute: async () => {
        logger.info(`[Tool] email_gpu_status called`);

        // 获取第一个服务的 GPU 状态
        const firstService = servicesMap.values().next().value;
        if (!firstService?.rag) {
          return { content: [{ type: "text", text: "❌ 服务未初始化" }], details: {} };
        }

        const gpuStatus = await firstService.rag.getGpuStatus();
        return {
          content: [{
            type: "text",
            text: `🎮 GPU 加速状态\n` +
              `CUDA 加速：${gpuStatus.available ? '✅ 已启用' : '⚠️ 未启用 (使用 CPU)'}\n` +
              `向量维度：${gpuStatus.modelDim}\n` +
              `\n💡 提示：确保已下载模型到 ~/models/embedding/bge-small-zh`,
          }],
          details: gpuStatus,
        };
      },
    });

    logger.info("[Email] Tools registered successfully");

    // 注册命令（直接触发，不经过 Agent）
    api.registerCommand({
      name: "email_search",
      description: "使用 FAISS 语义搜索查找相关邮件",
      acceptsArgs: true,
      requireAuth: false,
      handler: async (ctx) => {
        // 移除命令前缀，只保留搜索关键词
        const commandBody = ctx.commandBody.trim();
        const query = commandBody.replace(/^\/?email_search\s+/i, '').trim();

        logger.info(`[Command] email_search called with query: "${query}"`);

        if (!query) {
          return { text: "❌ 请提供搜索关键词，例如：/email_search 周报", isError: true };
        }

        // 使用默认账户 orbbec
        const services = servicesMap.get("orbbec");
        logger.info(`[Command] servicesMap size: ${servicesMap.size}, has orbbec: ${servicesMap.has("orbbec")}`);

        if (!services?.rag) {
          logger.error(`[Command] RAG service not found for orbbec`);
          return { text: "❌ 邮件服务未初始化", isError: true };
        }

        try {
          logger.info(`[Command] Starting search for: "${query}"`);
          const results = await services.rag.search("orbbec", query, 5);
          logger.info(`[Command] Search returned ${results.length} results`);

          if (results.length === 0) {
            return { text: "📭 未找到相关邮件" };
          }
          const text = results.map((r: any) =>
            `📧 ${r.email.subject}\n发件人：${maskEmail(r.email.from)}\n时间：${r.email.date}\n相似度：${(r.score * 100).toFixed(1)}%\n预览：${r.email.text ? r.email.text.substring(0, 150).replace(/[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}/g, '(邮箱)') : '(无正文)'}...`
          ).join("\n\n---\n\n");
          return { text };
        } catch (e) {
          logger.error(`[Command] email_search failed: ${e}`);
          return { text: "❌ 搜索失败", isError: true };
        }
      },
    });

    // 异步初始化服务（fire-and-forget，不阻塞注册）
    initializeServices().catch((err) => {
      logger.error(`[Email] Background initialization failed: ${err}`);
    });
  },
};
