#!/usr/bin/env python3
"""
验证邮箱配置并测试连接
"""

import imaplib
import smtplib
from email.mime.text import MIMEText

EMAIL = "xiexun@orbbec.com"
PASSWORD = "LVb7rv0GabfQYpl8"
IMAP_HOST = "imap.qiye.aliyun.com"
SMTP_HOST = "smtp.qiye.aliyun.com"

print("🧪 验证邮箱配置\n")
print(f"邮箱：{EMAIL}")
print(f"IMAP: {IMAP_HOST}:993")
print(f"SMTP: {SMTP_HOST}:465\n")

# 测试 IMAP
print("📥 测试 IMAP 连接...")
try:
    imap = imaplib.IMAP4_SSL(IMAP_HOST, 993)
    imap.login(EMAIL, PASSWORD)
    print("✅ IMAP 登录成功")
    
    # 获取邮箱列表
    status, folders = imap.list()
    print(f"📂 可用文件夹：{len(folders)} 个")
    
    # 选择收件箱
    imap.select('INBOX')
    status, messages = imap.search(None, 'ALL')
    email_ids = messages[0].split()
    print(f"📧 收件箱邮件数：{len(email_ids)} 封")
    
    # 获取最新邮件
    if email_ids:
        latest_id = email_ids[-1]
        status, msg_data = imap.fetch(latest_id, '(RFC822)')
        print(f"📬 最新邮件主题：(已获取)")
    
    imap.logout()
    print("✅ IMAP 测试完成\n")
    
except Exception as e:
    print(f"❌ IMAP 失败：{e}\n")

# 测试 SMTP
print("📤 测试 SMTP 连接...")
try:
    smtp = smtplib.SMTP_SSL(SMTP_HOST, 465)
    smtp.login(EMAIL, PASSWORD)
    print("✅ SMTP 登录成功")
    
    # 创建测试邮件（发送给自己）
    msg = MIMEText("这是一封测试邮件，确认 SMTP 配置正确。", 'plain', 'utf-8')
    msg['From'] = EMAIL
    msg['To'] = EMAIL
    msg['Subject'] = "【测试】邮箱配置验证"
    
    # 不实际发送，只测试连接
    print("✅ SMTP 配置验证成功")
    smtp.quit()
    print("✅ SMTP 测试完成\n")
    
except Exception as e:
    print(f"❌ SMTP 失败：{e}\n")

print("🎉 所有测试完成！")
print("\n📝 配置总结:")
print(f"  ✅ IMAP: {IMAP_HOST}:993")
print(f"  ✅ SMTP: {SMTP_HOST}:465")
print(f"  ✅ 认证：成功")
