#!/usr/bin/env python3
"""
测试邮箱连接
"""

import imaplib
import smtplib
from email.mime.text import MIMEText

# 配置
EMAIL = "xiexun@orbbec.com"
PASSWORD = "LVb7rv0GabfQYpl8"

# 常见的企业邮箱服务器配置
SERVERS = [
    # 网易企业邮箱
    {
        "name": "网易企业邮箱",
        "imap": "imap.qiye.163.com",
        "smtp": "smtp.qiye.163.com",
    },
    # 腾讯企业邮箱
    {
        "name": "腾讯企业邮箱",
        "imap": "imap.exmail.qq.com",
        "smtp": "smtp.exmail.qq.com",
    },
    # 阿里企业邮箱
    {
        "name": "阿里企业邮箱",
        "imap": "imap.mxhichina.com",
        "smtp": "smtp.mxhichina.com",
    },
    # Office 365
    {
        "name": "Office 365",
        "imap": "outlook.office365.com",
        "smtp": "smtp.office365.com",
    },
    # Gmail
    {
        "name": "Gmail",
        "imap": "imap.gmail.com",
        "smtp": "smtp.gmail.com",
    },
]

def test_imap(host, port=993):
    """测试 IMAP 连接"""
    try:
        imap = imaplib.IMAP4_SSL(host, port)
        imap.login(EMAIL, PASSWORD)
        imap.select('INBOX')
        print(f"✅ IMAP 成功 - {host}:{port}")
        imap.logout()
        return True
    except Exception as e:
        print(f"❌ IMAP 失败 - {host}:{port} - {e}")
        return False

def test_smtp(host, port=465):
    """测试 SMTP 连接"""
    try:
        smtp = smtplib.SMTP_SSL(host, port)
        smtp.login(EMAIL, PASSWORD)
        print(f"✅ SMTP 成功 - {host}:{port}")
        smtp.quit()
        return True
    except Exception as e:
        print(f"❌ SMTP 失败 - {host}:{port} - {e}")
        return False

print("🧪 测试邮箱服务器配置\n")
print(f"邮箱：{EMAIL}\n")

for server in SERVERS:
    print(f"\n📧 测试：{server['name']}")
    print("-" * 50)
    imap_ok = test_imap(server['imap'])
    smtp_ok = test_smtp(server['smtp'])
    
    if imap_ok and smtp_ok:
        print(f"\n🎉 找到正确的配置！")
        print(f"IMAP: {server['imap']}:993")
        print(f"SMTP: {server['smtp']}:465")
        break

print("\n✅ 测试完成")
