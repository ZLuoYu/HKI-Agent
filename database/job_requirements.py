"""Reusable role templates and employer-specific job requirement versions."""
from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import desc
from sqlalchemy.orm import Session

from database.models import Employer, JobRequirement


ROLE_TEMPLATES: list[dict[str, Any]] = [
    {
        "role_code": "childcare",
        "job_name": "育儿嫂",
        "core_responsibilities": [
            "负责婴幼儿日常照护、喂养、睡眠和卫生护理",
            "根据月龄安排适宜的游戏、早期互动及辅食制作",
            "观察并及时向家长反馈婴幼儿状态和异常情况",
            "保持婴幼儿活动区域及用品清洁、安全",
        ],
        "ability_requirements": [
            "掌握婴幼儿喂养、睡眠、卫生及生长发育基础知识",
            "具备婴幼儿安全风险识别和常见突发情况应对意识",
            "能与家长进行准确、及时、尊重的照护交接",
        ],
        "eligibility_requirements": [
            "有婴幼儿照护经验，能说明具体服务案例",
            "健康状况符合岗位要求，证书及经历可核验",
        ],
        "required_certificates": ["育婴员/母婴护理相关证书（按雇主要求）"],
    },
    {
        "role_code": "housekeeper",
        "job_name": "家政保姆",
        "core_responsibilities": [
            "按家庭要求完成日常清洁、整理及衣物洗护",
            "根据家庭安排准备日常餐食并维护厨房卫生",
            "妥善使用和保管家庭物品，保护雇主隐私",
            "发现设施、卫生或安全问题时及时向雇主反馈",
        ],
        "ability_requirements": [
            "掌握常见材质、清洁剂和家用设备的安全使用方法",
            "具备时间安排、任务优先级管理和细节检查能力",
            "能按家庭偏好沟通、记录并调整服务内容",
        ],
        "eligibility_requirements": [
            "有家务保洁或家庭服务经验，能说明具体工作范围",
            "健康状况符合岗位要求，工作经历及推荐人可核验",
        ],
        "required_certificates": ["健康证明或雇主要求的相关证书"],
    },
    {
        "role_code": "elder_care",
        "job_name": "老人护理员",
        "core_responsibilities": [
            "协助老人进行日常起居、饮食、清洁和活动",
            "按约定协助用药提醒、康复活动及护理记录",
            "观察老人身体和情绪变化，及时联系家属或专业人员",
            "维护居家环境安全，预防跌倒等常见风险",
        ],
        "ability_requirements": [
            "了解老年人常见照护需求及隐私、尊严保护要求",
            "具备跌倒、噎食等风险识别和紧急联络意识",
            "能清晰记录照护情况并与家属进行交接沟通",
        ],
        "eligibility_requirements": [
            "有老人照护经验，能说明服务对象情况和实际职责",
            "健康状况符合岗位要求，护理资质及经历可核验",
        ],
        "required_certificates": ["养老护理员/护理相关证书（按雇主要求）"],
    },
]


def _as_lines(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [line.strip(" •-\t") for line in value.splitlines() if line.strip(" •-\t")]
    return []


def compose_requirement_text(job_name: str, data: dict[str, Any]) -> str:
    labels = [
        ("工作地点", data.get("work_location")),
        ("服务对象年龄/情况", data.get("recipient_age")),
        ("住家要求", data.get("live_in")),
        ("薪资范围", data.get("salary_range")),
    ]
    role = next((item for item in ROLE_TEMPLATES if item["role_code"] == data.get("role_code")), None)
    lines = []
    if role:
        lines.append(f"岗位类型：{role['job_name']}")
    lines.append(f"招聘职位名称：{job_name}")
    for label, value in labels:
        if value:
            lines.append(f"{label}：{str(value).strip()}")
    for label, key in (
        ("必须/优先证书", "required_certificates"),
        ("核心工作职责", "core_responsibilities"),
        ("能力要求", "ability_requirements"),
        ("任职要求", "eligibility_requirements"),
        ("雇主补充要求", "additional_requirements"),
    ):
        values = _as_lines(data.get(key))
        if values:
            lines.append(f"{label}：\n" + "\n".join(f"- {item}" for item in values))
    return "\n\n".join(lines)


def ensure_role_templates(db: Session) -> list[JobRequirement]:
    """Insert the three built-in templates once; never overwrite user data."""
    rows: list[JobRequirement] = []
    for template in ROLE_TEMPLATES:
        code = f"ROLE-{template['role_code'].upper()}"
        row = (
            db.query(JobRequirement)
            .filter(JobRequirement.job_code == code, JobRequirement.version == 1)
            .first()
        )
        if row is None:
            data = {**template, "record_type": "role_template"}
            row = JobRequirement(
                employer_id=None,
                job_name=template["job_name"],
                job_code=code,
                version=1,
                requirement_text=compose_requirement_text(template["job_name"], data),
                requirement_data=data,
            )
            db.add(row)
        rows.append(row)
    db.commit()
    for row in rows:
        db.refresh(row)
    return rows


def create_job_posting_version(
    db: Session,
    *,
    role_code: str,
    data: dict[str, Any],
    job_code: str | None = None,
    employer_name: str | None = None,
) -> JobRequirement:
    template = next((item for item in ROLE_TEMPLATES if item["role_code"] == role_code), None)
    if template is None:
        raise ValueError("请选择有效的岗位类型")

    employer_id = None
    employer_name = (employer_name or "").strip()
    if employer_name:
        employer = db.query(Employer).filter(Employer.name == employer_name).first()
        if employer is None:
            employer = Employer(name=employer_name)
            db.add(employer)
            db.flush()
        employer_id = employer.id

    posting_code = job_code or f"POST-{uuid.uuid4().hex[:20].upper()}"
    latest = (
        db.query(JobRequirement)
        .filter(JobRequirement.job_code == posting_code)
        .order_by(desc(JobRequirement.version))
        .first()
    )
    version = latest.version + 1 if latest else 1
    merged = {**template, **data, "role_code": role_code, "record_type": "job_posting"}
    job_name = str(data.get("job_name") or template["job_name"]).strip()[:100]
    merged["job_name"] = job_name
    row = JobRequirement(
        employer_id=employer_id if employer_id is not None else (latest.employer_id if latest else None),
        job_name=job_name,
        job_code=posting_code,
        version=version,
        requirement_text=compose_requirement_text(job_name, merged),
        requirement_data=merged,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def serialize_job_requirement(row: JobRequirement) -> dict[str, Any]:
    data = row.requirement_data if isinstance(row.requirement_data, dict) else {}
    return {
        "id": row.id,
        "job_code": row.job_code,
        "version": row.version,
        "job_name": row.job_name,
        "employer_id": row.employer_id,
        "employer_name": row.employer.name if row.employer else None,
        "requirement_text": row.requirement_text or "",
        "requirement_data": data,
        "record_type": data.get("record_type", "legacy"),
        "role_code": data.get("role_code"),
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
