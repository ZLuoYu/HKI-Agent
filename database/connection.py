
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import sessionmaker, declarative_base


# 明确读取项目根目录下的 .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)

# 读取 MySQL 配置
MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "housekeeping_ai")

if not MYSQL_USER or not MYSQL_PASSWORD:
    raise RuntimeError(
        "MySQL 配置不完整，请检查项目根目录下的 .env 文件。"
    )

# 使用 URL.create，避免密码包含特殊字符时连接地址解析错误
DATABASE_URL = URL.create(
    drivername="mysql+pymysql",
    username=MYSQL_USER,
    password=MYSQL_PASSWORD,
    host=MYSQL_HOST,
    port=MYSQL_PORT,
    database=MYSQL_DATABASE,
    query={"charset": "utf8mb4"},
)

# 创建连接池
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=1800,
    pool_size=5,
    max_overflow=10,
    echo=False,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)

Base = declarative_base()


def get_db():
    """为后续 FastAPI 接口提供数据库会话。"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def test_connection():
    """验证 MySQL 连接和当前数据库。"""
    with engine.connect() as connection:
        result = connection.execute(
            text(
                "SELECT VERSION(), DATABASE(), CURRENT_USER()"
            )
        ).fetchone()

        return {
            "mysql_version": result[0],
            "database": result[1],
            "user": result[2],
        }
