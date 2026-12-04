# 建库建表 + 种子数据(意图类别 / 危机资源 / 默认管理员),全部幂等,可重复执行
import hashlib

from base.logger import logger


def hash_password(password, salt="mindcare-dev-salt"):
    """sha256(salt + password),开发环境用固定盐,上线前替换"""
    return f"{salt}${hashlib.sha256((salt + password).encode('utf-8')).hexdigest()}"


# 八张表的建表语句(设计文档 §6)
DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id VARCHAR(36) PRIMARY KEY,
        title VARCHAR(100) NOT NULL DEFAULT '新会话',
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id INT AUTO_INCREMENT PRIMARY KEY,
        session_id VARCHAR(36) NOT NULL,
        role ENUM('user','assistant') NOT NULL,
        content TEXT NOT NULL,
        sources TEXT,
        intent VARCHAR(20),
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        INDEX idx_session (session_id, created_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS faq (
        id INT AUTO_INCREMENT PRIMARY KEY,
        faq_id VARCHAR(30) NOT NULL UNIQUE,
        question VARCHAR(1000) NOT NULL,
        answer TEXT NOT NULL,
        category VARCHAR(50),
        tags VARCHAR(500),
        intent VARCHAR(20),
        audience VARCHAR(30) NOT NULL DEFAULT 'public',
        source_type VARCHAR(50),
        source_id VARCHAR(50),
        review_status VARCHAR(30) NOT NULL DEFAULT 'pending',
        is_crisis_related TINYINT NOT NULL DEFAULT 0,
        frequency_score INT NOT NULL DEFAULT 0,
        license_note TEXT,
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS documents (
        id INT AUTO_INCREMENT PRIMARY KEY,
        doc_id VARCHAR(50) NOT NULL UNIQUE,
        title VARCHAR(200),
        category VARCHAR(30),
        audience VARCHAR(30) NOT NULL DEFAULT 'public',
        file_path VARCHAR(500),
        version VARCHAR(20),
        review_status VARCHAR(30) NOT NULL DEFAULT 'pending',
        index_status VARCHAR(20) NOT NULL DEFAULT 'pending',
        chunk_count INT NOT NULL DEFAULT 0,
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS crisis_resources (
        id INT AUTO_INCREMENT PRIMARY KEY,
        region VARCHAR(50) NOT NULL DEFAULT '全国',
        name VARCHAR(100) NOT NULL,
        contact VARCHAR(100) NOT NULL,
        note VARCHAR(500),
        verified_at DATETIME,
        is_active TINYINT NOT NULL DEFAULT 1,
        UNIQUE KEY uk_region_name (region, name)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS intent_categories (
        id INT AUTO_INCREMENT PRIMARY KEY,
        code VARCHAR(30) NOT NULL UNIQUE,
        name VARCHAR(30) NOT NULL,
        description VARCHAR(500),
        priority INT NOT NULL DEFAULT 0,
        is_active TINYINT NOT NULL DEFAULT 1,
        collections TEXT,
        counselor_extra TEXT
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_users (
        id INT AUTO_INCREMENT PRIMARY KEY,
        username VARCHAR(50) NOT NULL UNIQUE,
        password_hash VARCHAR(100) NOT NULL,
        role VARCHAR(20) NOT NULL DEFAULT 'admin',
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_logs (
        id INT AUTO_INCREMENT PRIMARY KEY,
        operator VARCHAR(50) NOT NULL DEFAULT 'system',
        action VARCHAR(50) NOT NULL,
        target VARCHAR(200),
        detail TEXT,
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
]

# 种子数据(INSERT IGNORE 保证幂等)
SEED_INTENTS = [
    ("emotional", "情绪疏导", "倾听、澄清与支持性回应,结合自助工具与心理知识检索", 1, 1,
     '["self_help_tools", "mental_health_knowledge"]', '["supervision_cases"]'),
    ("test", "心理测试", "量表用途、计分说明与解释边界,结果不能单独作为诊断依据", 2, 1,
     '["psychological_scales"]', '[]'),
    ("appointment", "咨询预约", "引导进入预约入口或人工联系,具体排期由预约业务模块确认", 3, 1,
     '[]', '[]'),
    ("crisis", "危机干预", "最高优先级安全流程,优先转介人工与紧急资源,不走普通检索", 99, 1,
     '[]', '[]'),
    ("knowledge", "心理健康", "心理学概念、心理健康科普与一般性知识问答", 4, 1,
     '["mental_health_knowledge", "self_help_tools"]', '[]'),
]

SEED_CRISIS_RESOURCES = [
    ("全国", "12356 全国统一心理援助热线", "12356", "国家统一心理援助热线;种子数据,待运营定期核验", 1),
    ("全国", "北京心理危机研究与干预中心", "010-82951332", "公立危机干预机构公开热线;种子数据,待运营定期核验", 1),
    ("全国", "希望24热线", "400-161-9995", "心理危机干预公益热线;种子数据,待运营定期核验", 1),
]


def init_db(mysql_client=None):
    """建表 + 种子,传入客户端可复用连接,不传则新建"""
    from db.mysql_client import MySQLClient
    client = mysql_client or MySQLClient()
    for ddl in DDL_STATEMENTS:
        client.execute(ddl)
    client.commit()

    for row in SEED_INTENTS:
        client.execute(
            "INSERT IGNORE INTO intent_categories "
            "(code, name, description, priority, is_active, collections, counselor_extra) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)", row)
    for row in SEED_CRISIS_RESOURCES:
        client.execute(
            "INSERT IGNORE INTO crisis_resources (region, name, contact, note, is_active) "
            "VALUES (%s, %s, %s, %s, %s)", row)
    client.execute(
        "INSERT IGNORE INTO admin_users (username, password_hash, role) VALUES (%s, %s, %s)",
        ("admin", hash_password("admin123"), "admin"))
    client.commit()
    logger.info("数据库初始化完成(8 张表 + 种子数据)")


if __name__ == "__main__":
    init_db()
