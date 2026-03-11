import { ImapFlow } from "imapflow";
import { createTransport, Transporter } from "nodemailer";
import { simpleParser } from "mailparser";
import type { PluginLogger } from "openclaw/plugin-sdk";
import type { RagService } from "../rag/rag-service.js";
import * as fs from "fs";
import * as path from "path";

interface SyncState {
  lastUid: number;
  lastSyncAt: string;
  emailCount: number;
}

export interface EmailAccountConfig {
  id: string;
  name: string;
  email: string;
  imap: {
    host: string;
    port: number;
    secure: boolean;
  };
  smtp: {
    host: string;
    port: number;
    secure: boolean;
  };
  auth: {
    user: string;
    pass: string;
  };
  rag?: {
    enabled: boolean;
    indexPath: string;
  };
}

export interface EmailMessage {
  id: string;
  accountId: string;
  messageId: string;
  from: string;
  to: string[];
  subject: string;
  text: string;
  html?: string;
  date: Date;
  headers: Record<string, string>;
  attachments?: Array<{
    filename: string;
    contentType: string;
    content: Buffer;
  }>;
}

export class EmailService {
  private accounts: Map<string, EmailAccountConfig>;
  private imapClients: Map<string, ImapFlow>;
  private smtpClients: Map<string, Transporter>;
  private logger: PluginLogger;
  private stateDir: string;

  constructor(accounts: EmailAccountConfig[], logger: PluginLogger) {
    this.accounts = new Map(accounts.map((a) => [a.id, a]));
    this.imapClients = new Map();
    this.smtpClients = new Map();
    this.logger = logger;
    this.stateDir = path.join(process.env.HOME || "", ".openclaw", "plugins", "email", "state");
    // 确保状态目录存在
    try {
      fs.mkdirSync(this.stateDir, { recursive: true });
    } catch (error) {
      this.logger.warn(`[Email] Failed to create state dir: ${error}`);
    }
  }

  /**
   * 读取同步状态
   */
  private readSyncState(accountId: string): SyncState | null {
    const stateFile = path.join(this.stateDir, `${accountId}-sync.json`);
    try {
      if (fs.existsSync(stateFile)) {
        const content = fs.readFileSync(stateFile, "utf-8");
        return JSON.parse(content) as SyncState;
      }
    } catch (error) {
      this.logger.warn(`[Email] Failed to read sync state for ${accountId}: ${error}`);
    }
    return null;
  }

  /**
   * 保存同步状态
   */
  private saveSyncState(accountId: string, state: SyncState): void {
    try {
      const stateFile = path.join(this.stateDir, `${accountId}-sync.json`);
      fs.writeFileSync(stateFile, JSON.stringify(state, null, 2), "utf-8");
      this.logger.debug(`[Email] Saved sync state for ${accountId}: lastUid=${state.lastUid}`);
    } catch (error) {
      this.logger.warn(`[Email] Failed to save sync state for ${accountId}: ${error}`);
    }
  }

  async syncAllAccounts(ragService: any): Promise<void> {
    for (const [accountId, config] of this.accounts) {
      try {
        await this.syncAccount(accountId, ragService);
      } catch (error) {
        this.logger.error(`[Email] Sync failed for ${accountId}: ${error}`);
      }
    }
  }

  async syncAccount(accountId: string, ragService: any): Promise<void> {
    const config = this.accounts.get(accountId);
    if (!config) throw new Error(`Account ${accountId} not found`);

    this.logger.info(`[Email] Syncing ${accountId}...`);

    // 读取上次的同步状态
    const syncState = this.readSyncState(accountId);
    const lastUid = syncState?.lastUid || 0;

    const imap = await this.getImapClient(accountId);
    const lock = await imap.getMailboxLock("INBOX");

    try {
      const BATCH_SIZE = 10; // 每 10 封邮件向量化一次
      let batch: EmailMessage[] = [];
      let maxUid = lastUid;
      let newEmailCount = 0;
      let totalEmailCount = 0;

      // 增量同步：只获取 UID 大于 lastUid 的邮件
      // 如果 lastUid 为 0，则同步所有邮件
      const fetchQuery = lastUid > 0
        ? { uid: `${lastUid + 1}:*` }  // 只获取新邮件
        : { seq: "1:*" };               // 首次同步：获取所有邮件

      this.logger.info(`[Email] Fetching emails (lastUid=${lastUid})...`);

      for await (const message of imap.fetch(fetchQuery, { envelope: true, source: true, uid: true })) {
        totalEmailCount++;
        const parsed: any = await simpleParser(message.source);

        // 解析收件人（处理不同格式）
        const toAddresses: string[] = [];
        if (Array.isArray(parsed.to)) {
          toAddresses.push(...parsed.to.map((t: any) => t.text || String(t)));
        } else if (parsed.to?.text) {
          toAddresses.push(parsed.to.text);
        } else if (typeof parsed.to === 'string') {
          toAddresses.push(parsed.to);
        }

        const email: EmailMessage = {
          id: message.uid.toString(),
          accountId,
          messageId: parsed.messageId || "",
          from: parsed.from?.text || "",
          to: toAddresses,
          subject: parsed.subject || "",
          text: parsed.text || "",
          html: parsed.html,
          date: parsed.date || new Date(),
          headers: Object.fromEntries(
            Array.from((parsed.headers as any).entries()).map((e: any) => [e[0], e[1]])
          ),
        };

        batch.push(email);

        // 更新最大 UID
        if (message.uid > maxUid) {
          maxUid = message.uid;
          newEmailCount++;
        }

        // 每下载一封邮件都记录日志
        this.logger.info(`[Email] #${totalEmailCount} UID=${message.uid} From: ${parsed.from?.text?.substring(0, 30) || 'unknown'} Subject: ${parsed.subject?.substring(0, 40) || '(no subject)'}`);

        // 达到批次大小时，立即处理（每 10 封向量化一次）
        if (batch.length >= BATCH_SIZE) {
          this.logger.info(`[Email] Processing batch of ${batch.length} emails...`);

          if (config.rag?.enabled) {
            await (ragService as any).addEmails(accountId, batch);
          }

          batch = [];

          // 每批保存一次同步状态
          this.saveSyncState(accountId, {
            lastUid: maxUid,
            lastSyncAt: new Date().toISOString(),
            emailCount: (syncState?.emailCount || 0) + newEmailCount,
          });
        }
      }

      // 处理剩余的邮件（不足 10 封）
      if (batch.length > 0) {
        this.logger.info(`[Email] Processing remaining ${batch.length} emails...`);

        if (config.rag?.enabled) {
          await (ragService as any).addEmails(accountId, batch);
        }

        // 保存最终同步状态
        this.saveSyncState(accountId, {
          lastUid: maxUid,
          lastSyncAt: new Date().toISOString(),
          emailCount: (syncState?.emailCount || 0) + newEmailCount,
        });
      }

      this.logger.info(`[Email] Sync completed: ${newEmailCount}/${totalEmailCount} new emails from ${accountId} (maxUid=${maxUid})`);
    } finally {
      lock.release();
    }
  }

  async sendEmail(
    accountId: string,
    to: string[],
    subject: string,
    text: string,
    html?: string
  ): Promise<void> {
    const config = this.accounts.get(accountId);
    if (!config) throw new Error(`Account ${accountId} not found`);

    const smtp = await this.getSmtpClient(accountId);

    await smtp.sendMail({
      from: config.email,
      to,
      subject,
      text,
      html,
    });

    this.logger.info(`[Email] Sent email to ${to.join(", ")}`);
  }

  private async getImapClient(accountId: string): Promise<ImapFlow> {
    const existing = this.imapClients.get(accountId);
    if (existing) {
      try {
        await existing.noop();
        return existing;
      } catch {
        try { existing.close(); } catch {}
        this.imapClients.delete(accountId);
      }
    }

    const config = this.accounts.get(accountId);
    if (!config) {
      throw new Error(`Account ${accountId} configuration not found`);
    }

    const client = new ImapFlow({
      host: config.imap.host,
      port: config.imap.port,
      secure: config.imap.secure,
      auth: {
        user: config.auth.user,
        pass: config.auth.pass,
      },
      logger: false,
      connectionTimeout: 30000, // 30s 超时
    });

    await client.connect();
    this.imapClients.set(accountId, client);
    this.logger.info(`[Email] Connected to IMAP ${accountId}`);
    return client;
  }

  private async getSmtpClient(accountId: string): Promise<Transporter> {
    const existing = this.smtpClients.get(accountId);
    if (existing) {
      return existing;
    }

    const config = this.accounts.get(accountId)!;
    const transport = createTransport({
      host: config.smtp.host,
      port: config.smtp.port,
      secure: config.smtp.secure,
      auth: {
        user: config.auth.user,
        pass: config.auth.pass,
      },
      connectionTimeout: 10000,
      socketTimeout: 30000,
    });

    // 验证连接
    try {
      await transport.verify();
      this.logger.info(`[Email] SMTP connection verified for ${accountId}`);
    } catch (error) {
      this.logger.warn(`[Email] SMTP verify failed for ${accountId}: ${error}`);
    }

    this.smtpClients.set(accountId, transport);
    return transport;
  }

  close(): void {
    for (const client of this.imapClients.values()) {
      try {
        client.close();
      } catch (error) {
        this.logger.warn(`[Email] Failed to close IMAP client: ${error}`);
      }
    }
    this.imapClients.clear();
    
    for (const transport of this.smtpClients.values()) {
      try {
        transport.close();
      } catch (error) {
        this.logger.warn(`[Email] Failed to close SMTP transport: ${error}`);
      }
    }
    this.smtpClients.clear();
  }
}
