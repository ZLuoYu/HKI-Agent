import hashlib
import json
import re
import unicodedata
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, Optional

from sqlalchemy import desc
from sqlalchemy.orm import Session

from database.connection import SessionLocal
from database.models import (
    Candidate,
    Resume,
    JobRequirement,
    Interview,
    InterviewAnswer,
    InterviewEvaluation,
)
from services.resume_evidence import (
    EVIDENCE_SCHEMA_VERSION,
    build_resume_evidence_items,
)


def _json_safe(value: Any) -> Any:
    """将对象转换为可写入 MySQL JSON 字段的数据。"""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, Decimal):
        return float(value)

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    return str(value)


def _to_int(value: Any) -> Optional[int]:
    """安全转换整数评分。"""

    if value is None or isinstance(value, bool):
        return None

    try:
        if isinstance(value, (int, float, Decimal)):
            return int(round(float(value)))

        if isinstance(value, str):
            match = re.search(r"-?\d+(?:\.\d+)?", value)
            if match:
                return int(round(float(match.group(0))))

    except (ValueError, TypeError, OverflowError):
        return None

    return None


def _to_percent(value: Any) -> Optional[Decimal]:
    """将百分比转换为 0-100 范围内的 Decimal。"""

    if value is None or isinstance(value, bool):
        return None

    try:
        number = Decimal(str(value))

        if not number.is_finite():
            return None

        number = max(Decimal("0"), min(Decimal("100"), number))

        return number.quantize(Decimal("0.01"))

    except (InvalidOperation, ValueError, TypeError):
        return None


def _find_value(data: dict, *keys: str) -> Any:
    """从多个兼容字段名中查找第一个非空值。"""

    if not isinstance(data, dict):
        return None

    for key in keys:
        value = data.get(key)

        if value is not None and value != "":
            return value

    return None


def _safe_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def calculate_file_sha256(file_path: str | Path | None) -> Optional[str]:
    """Hash a resume file in chunks so exact re-uploads can be reused early."""
    if not file_path:
        return None
    path = Path(file_path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _resume_text_sha256(parsed_text: str | None) -> Optional[str]:
    if not parsed_text or not parsed_text.strip():
        return None
    normalized = unicodedata.normalize("NFKC", parsed_text)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _existing_resume_result(db: Session, resume: Resume) -> Dict[str, Any]:
    candidate = db.query(Candidate).filter(Candidate.id == resume.candidate_id).first()
    return {
        "candidate_id": resume.candidate_id,
        "resume_id": resume.id,
        "candidate_name": candidate.name if candidate else "未知候选人",
        "phone": candidate.phone if candidate else None,
        "email": candidate.email if candidate else None,
        "parsed_data": resume.parsed_data if isinstance(resume.parsed_data, dict) else {},
        "parsed_text": resume.parsed_text or "",
        "file_name": resume.file_name,
        "reused_resume": True,
    }


def _find_existing_resume(
    db: Session,
    *,
    source_file_hash: Optional[str],
    text_hash: Optional[str],
    parsed_text: Optional[str] = None,
) -> Optional[Resume]:
    """Find exact uploaded files or text-only resumes without creating a row."""
    if source_file_hash:
        resume = (
            db.query(Resume)
            .filter(Resume.parsed_data["source_file_hash"].as_string() == source_file_hash)
            .order_by(desc(Resume.id))
            .first()
        )
        if resume is not None:
            return resume

        # Backfill old uploads only when their original file is still present and
        # its bytes match. Text alone is insufficient because embedded images
        # may contain certificates or portfolio evidence.
        if parsed_text:
            possible_matches = (
                db.query(Resume)
                .filter(Resume.parsed_text == parsed_text)
                .order_by(desc(Resume.id))
                .all()
            )
            for resume in possible_matches:
                if resume.parsed_text != parsed_text:
                    continue
                if calculate_file_sha256(resume.file_path) == source_file_hash:
                    data = dict(resume.parsed_data) if isinstance(resume.parsed_data, dict) else {}
                    data["source_file_hash"] = source_file_hash
                    if text_hash:
                        data["resume_text_hash"] = text_hash
                    resume.parsed_data = data
                    db.flush()
                    return resume
        return None

    if text_hash:
        resume = (
            db.query(Resume)
            .filter(Resume.parsed_data["resume_text_hash"].as_string() == text_hash)
            .order_by(desc(Resume.id))
            .first()
        )
        if resume is not None:
            return resume

    # Legacy/manual records may predate stored text hashes. Verify the exact
    # string in Python because MySQL text comparisons can be case-insensitive.
    if parsed_text:
        for resume in (
            db.query(Resume)
            .filter(Resume.parsed_text == parsed_text)
            .order_by(desc(Resume.id))
            .all()
        ):
            if resume.parsed_text == parsed_text:
                data = dict(resume.parsed_data) if isinstance(resume.parsed_data, dict) else {}
                if text_hash:
                    data["resume_text_hash"] = text_hash
                    resume.parsed_data = data
                    db.flush()
                return resume
    return None


def find_existing_resume(
    *,
    source_file_hash: Optional[str] = None,
    parsed_text: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Public preflight lookup used before spending time parsing a resume again."""
    db: Session = SessionLocal()
    try:
        text_hash = _resume_text_sha256(parsed_text)
        resume = _find_existing_resume(
            db,
            source_file_hash=source_file_hash,
            text_hash=text_hash,
            parsed_text=parsed_text,
        )
        if resume is None:
            return None
        result = _existing_resume_result(db, resume)
        db.commit()
        return result
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def save_candidate_and_resume(
    file_name: str,
    file_path: str,
    parsed_text: str,
    parsed_data: dict,
) -> Dict[str, Any]:
    """保存候选人和简历；内容相同的简历复用已有记录。"""

    db: Session = SessionLocal()

    try:
        parsed_data = parsed_data or {}
        parsed_data["evidence_schema_version"] = EVIDENCE_SCHEMA_VERSION
        parsed_data["evidence_items"] = build_resume_evidence_items(
            parsed_data,
            parsed_text=parsed_text or "",
            file_name=file_name or "",
        )
        source_file_hash = (
            parsed_data.get("source_file_hash")
            or calculate_file_sha256(file_path)
        )
        text_hash = _resume_text_sha256(parsed_text)
        if source_file_hash:
            parsed_data["source_file_hash"] = source_file_hash
        if text_hash:
            parsed_data["resume_text_hash"] = text_hash

        existing_resume = _find_existing_resume(
            db,
            source_file_hash=source_file_hash,
            text_hash=text_hash,
            parsed_text=parsed_text,
        )
        if existing_resume is not None:
            result = _existing_resume_result(db, existing_resume)
            db.commit()
            return result

        name = parsed_data.get("name")
        phone = parsed_data.get("phone")
        email = parsed_data.get("email")

        candidate = None

        if phone:
            candidate = (
                db.query(Candidate)
                .filter(Candidate.phone == phone)
                .order_by(desc(Candidate.id))
                .first()
            )

        if candidate is None and email:
            candidate = (
                db.query(Candidate)
                .filter(Candidate.email == email)
                .order_by(desc(Candidate.id))
                .first()
            )

        if candidate is None:

            if not name:
                suffix = hashlib.sha256(
                    (
                        f"{file_name}|{file_path}|"
                        f"{datetime.now().isoformat()}"
                    ).encode("utf-8")
                ).hexdigest()[:8]

                name = f"待完善候选人-{suffix}"

            candidate = Candidate(
                name=str(name)[:100],
                phone=phone,
                email=email,
            )

            db.add(candidate)
            db.flush()

        else:

            if name and candidate.name.startswith("待完善候选人-"):
                candidate.name = str(name)[:100]

            if phone and not candidate.phone:
                candidate.phone = phone

            if email and not candidate.email:
                candidate.email = email

        resume = Resume(
            candidate_id=candidate.id,
            file_name=file_name,
            file_path=file_path,
            parsed_text=parsed_text,
            parsed_data=_json_safe(parsed_data),
        )

        db.add(resume)
        db.flush()

        result = {
            "candidate_id": candidate.id,
            "resume_id": resume.id,
            "candidate_name": candidate.name,
            "phone": candidate.phone,
            "email": candidate.email,
            "parsed_data": parsed_data,
            "reused_resume": False,
        }

        db.commit()

        return result

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def save_job_requirement(
    job_name: str,
    requirement_text: str,
    requirement_data: Optional[dict] = None,
    employer_id: Optional[int] = None,
) -> int:
    """保存岗位要求，相同文本复用已有版本。"""

    db: Session = SessionLocal()

    try:
        job_name = (job_name or "未识别岗位").strip()[:100]
        requirement_text = (requirement_text or "").strip()

        normalized_name = re.sub(
            r"\s+",
            "",
            job_name,
        ).lower()

        digest = hashlib.sha256(
            normalized_name.encode("utf-8")
        ).hexdigest()[:16]

        job_code = f"JOB-{digest}"

        latest = (
            db.query(JobRequirement)
            .filter(JobRequirement.job_code == job_code)
            .order_by(desc(JobRequirement.version))
            .first()
        )

        existing_versions = (
            db.query(JobRequirement)
            .filter(
                JobRequirement.job_code == job_code,
                JobRequirement.employer_id == employer_id,
                JobRequirement.requirement_text == requirement_text,
            )
            .order_by(desc(JobRequirement.version))
            .all()
        )
        for existing in existing_versions:
            # Verify exact Python equality because the database collation may
            # compare text case-insensitively.
            if (existing.requirement_text or "") == requirement_text:
                return existing.id

        version = latest.version + 1 if latest else 1

        job = JobRequirement(
            employer_id=employer_id,
            job_name=job_name,
            job_code=job_code,
            version=version,
            requirement_text=requirement_text,
            requirement_data=_json_safe(requirement_data)
            if requirement_data is not None
            else None,
        )

        db.add(job)
        db.flush()

        job_id = job.id

        db.commit()

        return job_id

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def create_interview_record(
    session_id: str,
    candidate_id: int,
    job_requirement_id: Optional[int] = None,
    resume_id: Optional[int] = None,
    metadata: Optional[dict] = None,
) -> int:
    """创建面试记录，并关联候选人、岗位和简历。"""

    db: Session = SessionLocal()

    try:
        existing = (
            db.query(Interview)
            .filter(Interview.session_id == session_id)
            .first()
        )

        if existing is not None:
            return existing.id

        candidate = (
            db.query(Candidate)
            .filter(Candidate.id == candidate_id)
            .first()
        )

        if candidate is None:
            raise ValueError(
                f"候选人不存在：candidate_id={candidate_id}"
            )

        if resume_id is not None:

            resume = (
                db.query(Resume)
                .filter(
                    Resume.id == resume_id,
                    Resume.candidate_id == candidate_id,
                )
                .first()
            )

            if resume is None:
                raise ValueError(
                    "简历不存在，或简历不属于当前候选人。"
                )

        interview = Interview(
            session_id=session_id,
            candidate_id=candidate_id,
            job_requirement_id=job_requirement_id,
            resume_id=resume_id,
            status="running",
            started_at=datetime.now(),
            metadata_json=_json_safe(metadata or {}),
        )

        db.add(interview)
        db.flush()

        interview_id = interview.id

        db.commit()

        return interview_id

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def save_interview_answer(
    session_id: str,
    question_order: int,
    question_text: str,
    answer_text: str,
    question_type: Optional[str] = None,
    score: Optional[dict] = None,
    asked_at: Optional[datetime] = None,
    answered_at: Optional[datetime] = None,
    response_duration_seconds: Optional[int] = None,
) -> int:
    """保存单道面试题及回答，重复调用时更新原记录。"""

    db: Session = SessionLocal()

    try:
        interview = (
            db.query(Interview)
            .filter(Interview.session_id == session_id)
            .first()
        )

        if interview is None:
            raise ValueError(
                f"面试记录不存在：{session_id}"
            )

        answer = (
            db.query(InterviewAnswer)
            .filter(
                InterviewAnswer.interview_id == interview.id,
                InterviewAnswer.question_order == question_order,
            )
            .first()
        )

        if answer is None:

            answer = InterviewAnswer(
                interview_id=interview.id,
                question_order=question_order,
                question_text=question_text or "未记录题目",
            )

            db.add(answer)

        answer.question_text = question_text or answer.question_text
        answer.answer_text = answer_text
        answer.question_type = question_type
        answer.score = _json_safe(score) if score is not None else None
        answer.asked_at = asked_at
        answer.answered_at = answered_at or datetime.now()
        answer.response_duration_seconds = response_duration_seconds

        db.flush()

        answer_id = answer.id

        db.commit()

        return answer_id

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def save_interview_evaluation(
    session_id: str,
    report: dict,
    evaluator_version: Optional[str] = None,
) -> int:
    """
    保存最终评估报告。

    同一场面试重复保存时更新原报告，不重复插入。
    完整报告同时保存到 report_json，便于历史报告回看。
    """

    db: Session = SessionLocal()

    try:
        interview = (
            db.query(Interview)
            .filter(Interview.session_id == session_id)
            .first()
        )

        if interview is None:
            raise ValueError(
                f"面试记录不存在：{session_id}"
            )

        report = report or {}

        evaluation = (
            db.query(InterviewEvaluation)
            .filter(
                InterviewEvaluation.interview_id == interview.id
            )
            .first()
        )

        if evaluation is None:

            evaluation = InterviewEvaluation(
                interview_id=interview.id
            )

            db.add(evaluation)

        # 完整原始报告
        evaluation.report_json = _json_safe(report)

        # 兼容旧评分字段
        evaluation.final_score = _to_int(
            _find_value(
                report,
                "final_score",
                "overall_score",
                "total_score",
            )
        )

        evaluation.requirement_score = _to_int(
            _find_value(
                report,
                "requirement_score",
                "requirements_score",
                "job_requirement_score",
            )
        )

        evaluation.professional_score = _to_int(
            _find_value(
                report,
                "professional_score",
                "professional_ability_score",
            )
        )

        evaluation.hard_requirement_score = _to_int(
            _find_value(
                report,
                "hard_requirement_score",
                "hard_requirements_score",
            )
        )

        # 新增百分比字段
        evaluation.overall_match_percent = _to_percent(
            _find_value(
                report,
                "overall_match_percent",
                "overall_score",
            )
        )

        evaluation.requirement_match_percent = _to_percent(
            _find_value(
                report,
                "requirement_match_percent",
                "requirement_score",
            )
        )

        evaluation.hard_requirement_percent = _to_percent(
            _find_value(
                report,
                "hard_requirement_percent",
                "hard_requirement_score",
            )
        )

        evaluation.professional_match_percent = _to_percent(
            _find_value(
                report,
                "professional_match_percent",
                "professional_score",
            )
        )

        # 新增结构化 JSON 字段
        evaluation.dimension_scores = _json_safe(
            _find_value(
                report,
                "dimension_scores",
                "professional_dimensions",
            ) or {}
        )

        evaluation.requirement_details = _json_safe(
            _find_value(
                report,
                "requirement_details",
                "requirement_evaluations",
            ) or []
        )

        evaluation.competency_details = _json_safe(
            _find_value(
                report,
                "competency_details",
                "competency_evaluations",
            ) or []
        )

        # 评估结论
        evaluation.recommendation = _find_value(
            report,
            "recommendation",
            "recommendation_level",
            "suggestion",
        )

        evaluation.interview_conclusion = _find_value(
            report,
            "interview_conclusion",
            "conclusion",
            "summary",
        )

        evaluation.strengths = _json_safe(
            _find_value(report, "strengths") or []
        )

        evaluation.risks = _json_safe(
            _find_value(
                report,
                "risks",
                "risk_points",
            ) or []
        )

        evaluation.evaluator_version = evaluator_version
        evaluation.updated_at = datetime.now()

        interview.status = "completed"
        interview.ended_at = datetime.now()

        db.flush()

        evaluation_id = evaluation.id

        db.commit()

        return evaluation_id

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


def get_interview_evaluation(session_id: str) -> Optional[Dict[str, Any]]:
    """按 session_id 获取一场面试的完整评估报告。"""

    db: Session = SessionLocal()

    try:
        interview = (
            db.query(Interview)
            .filter(Interview.session_id == session_id)
            .first()
        )

        if interview is None or interview.evaluation is None:
            return None

        evaluation = interview.evaluation

        return {
            "evaluation_id": evaluation.id,
            "interview_id": interview.id,
            "session_id": interview.session_id,
            "candidate_id": interview.candidate_id,
            "job_requirement_id": interview.job_requirement_id,
            "resume_id": interview.resume_id,
            "status": interview.status,
            "started_at": (
                interview.started_at.isoformat()
                if interview.started_at else None
            ),
            "ended_at": (
                interview.ended_at.isoformat()
                if interview.ended_at else None
            ),
            "overall_match_percent": (
                float(evaluation.overall_match_percent)
                if evaluation.overall_match_percent is not None
                else None
            ),
            "requirement_match_percent": (
                float(evaluation.requirement_match_percent)
                if evaluation.requirement_match_percent is not None
                else None
            ),
            "hard_requirement_percent": (
                float(evaluation.hard_requirement_percent)
                if evaluation.hard_requirement_percent is not None
                else None
            ),
            "professional_match_percent": (
                float(evaluation.professional_match_percent)
                if evaluation.professional_match_percent is not None
                else None
            ),
            "dimension_scores": evaluation.dimension_scores or {},
            "requirement_details": evaluation.requirement_details or [],
            "competency_details": evaluation.competency_details or [],
            "recommendation": evaluation.recommendation,
            "interview_conclusion": evaluation.interview_conclusion,
            "strengths": evaluation.strengths or [],
            "risks": evaluation.risks or [],
            "report": evaluation.report_json or {},
            "evaluator_version": evaluation.evaluator_version,
        }

    finally:
        db.close()


def get_candidate_evaluations(
    candidate_id: int,
    limit: int = 20,
) -> list:
    """查询候选人的历史面试评估，按面试结束时间倒序排列。"""

    db: Session = SessionLocal()

    try:
        limit = max(1, min(int(limit), 100))

        rows = (
            db.query(Interview, InterviewEvaluation)
            .join(
                InterviewEvaluation,
                InterviewEvaluation.interview_id == Interview.id,
            )
            .filter(Interview.candidate_id == candidate_id)
            .order_by(desc(Interview.ended_at))
            .limit(limit)
            .all()
        )

        results = []

        for interview, evaluation in rows:

            results.append({
                "evaluation_id": evaluation.id,
                "interview_id": interview.id,
                "session_id": interview.session_id,
                "candidate_id": interview.candidate_id,
                "job_requirement_id": interview.job_requirement_id,
                "status": interview.status,
                "started_at": (
                    interview.started_at.isoformat()
                    if interview.started_at else None
                ),
                "ended_at": (
                    interview.ended_at.isoformat()
                    if interview.ended_at else None
                ),
                "overall_match_percent": (
                    float(evaluation.overall_match_percent)
                    if evaluation.overall_match_percent is not None
                    else None
                ),
                "requirement_match_percent": (
                    float(evaluation.requirement_match_percent)
                    if evaluation.requirement_match_percent is not None
                    else None
                ),
                "hard_requirement_percent": (
                    float(evaluation.hard_requirement_percent)
                    if evaluation.hard_requirement_percent is not None
                    else None
                ),
                "professional_match_percent": (
                    float(evaluation.professional_match_percent)
                    if evaluation.professional_match_percent is not None
                    else None
                ),
                "recommendation": evaluation.recommendation,
                "interview_conclusion": evaluation.interview_conclusion,
                "evaluator_version": evaluation.evaluator_version,
            })

        return results

    finally:
        db.close()


def mark_interview_status(
    session_id: str,
    status: str,
) -> bool:
    """更新面试状态。"""

    db: Session = SessionLocal()

    try:
        interview = (
            db.query(Interview)
            .filter(Interview.session_id == session_id)
            .first()
        )

        if interview is None:
            return False

        interview.status = status

        if status in {"completed", "failed", "cancelled"}:
            interview.ended_at = datetime.now()

        db.commit()

        return True

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()
