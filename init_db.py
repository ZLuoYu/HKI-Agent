
from sqlalchemy import inspect

from database.connection import Base, engine, SessionLocal
from database import models  # 确保所有模型类已经注册
from services.candidate_media import CandidateMedia  # 注册简历图片材料表
from database.job_requirements import ensure_role_templates


def main():
    print("正在检查 MySQL 数据库连接……")

    with engine.connect() as connection:
        print("数据库连接成功：", connection.engine.url.database)

    print("正在创建缺失的数据表……")
    Base.metadata.create_all(bind=engine)

    print("正在检查三类岗位初始模板……")
    db = SessionLocal()
    try:
        ensure_role_templates(db)
    finally:
        db.close()

    inspector = inspect(engine)
    tables = inspector.get_table_names()

    expected_tables = [
        "employers",
        "candidates",
        "job_requirements",
        "resumes",
        "interviews",
        "interview_answers",
        "interview_evaluations",
        "candidate_media",
    ]

    print("\n当前数据库中的数据表：")
    for table in tables:
        print(" -", table)

    missing = [table for table in expected_tables if table not in tables]

    if missing:
        print("\n以下数据表尚未创建：", missing)
    else:
        print("\n全部核心数据表创建成功！")


if __name__ == "__main__":
    main()
