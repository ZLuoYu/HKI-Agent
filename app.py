from pathlib import Path
import shutil
import uuid
import asyncio
import base64
import json
import re


from fastapi import (
    FastAPI,
    BackgroundTasks,
    UploadFile,
    File,
    Form,
    HTTPException,
    WebSocket,
    WebSocketDisconnect
)

from datetime import datetime

from services.resume_parser import (
    extract_resume_text,
    parse_resume_structured,
    parse_resume_text_structured,
    extract_embedded_images,
)

from database.connection import SessionLocal
from database.models import Resume, JobRequirement
from sqlalchemy import text as sql_text
from tempfile import NamedTemporaryFile
from services.candidate_media import (
    CandidateMedia, MEDIA_TYPES, ALLOWED_IMAGE_EXTENSIONS,
    MAX_IMAGE_BYTES, save_media_record, serialize_media,
    classify_media_record,
)
from services.resume_evidence import (
    EVIDENCE_SCHEMA_VERSION,
    build_resume_evidence_items,
)

from database.service import (
    save_candidate_and_resume,
    calculate_file_sha256,
    find_existing_resume,
    save_job_requirement,
    create_interview_record,
    save_interview_answer,
    save_interview_evaluation,
    mark_interview_status,
)
from database.job_requirements import (
    ensure_role_templates,
    create_job_posting_version,
    serialize_job_requirement,
)

from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from vision.vision_worker import vision_worker

from services.aliyun_asr import AliyunRealtimeASR
from services.aliyun_tts import AliyunTTS
from agent import HousekeepingAgent
from interview_evaluator import InterviewEvaluator
from services.qr_web_parser import (
    parse_qr_resume,
    parse_resume_url,
)
# ============================================================
# 1. 创建 FastAPI
# ============================================================

app = FastAPI(
    title="智慧家政AI面试官"
)


# ============================================================
# 2. 路径
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

TEMPLATE_DIR = BASE_DIR / "templates"

RESUME_DIR = (
    BASE_DIR
    / "data"
    / "resumes"
)

RESUME_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. 面试参数
# ============================================================

MAX_INTERVIEW_ROUNDS = 10


# ============================================================
# ASR回答结束判断
# ============================================================

NORMAL_SILENCE_SECONDS = 3.5

SHORT_ANSWER_SILENCE_SECONDS = 5.5

SHORT_ANSWER_LENGTH = 8


# ============================================================
# 明显属于填充词/不完整开头的内容
# ============================================================

FILLER_WORDS = {
    "嗯",
    "嗯嗯",
    "啊",
    "啊啊",
    "哦",
    "哦哦",
    "呃",
    "额",
    "唔",
    "那个",
    "这个",
    "然后",
    "就是",
    "我",
    "我们",
    "最近",
    "按照",
    "主要",
    "其实",
    "因为",
    "所以",
    "对",
    "对的"
}


# ============================================================
# 4. 面试会话
# ============================================================

INTERVIEW_SESSIONS = {}



# ============================================================
# 数据库持久化辅助函数
# ============================================================

def resolve_candidate_resume(
    resume_text: str,
    candidate_id: int | None = None,
    resume_id: int | None = None,
):
    """解析并确认候选人与简历数据库 ID。

    兼容旧版前端：如果前端暂时没有提交 ID，优先按简历文本查找上传时
    已保存的简历；仍找不到时才创建一个候选人/简历记录。
    """
    db = SessionLocal()
    try:
        if resume_id is not None:
            resume = db.query(Resume).filter(Resume.id == resume_id).first()
            if resume is None:
                raise ValueError(f"简历记录不存在：resume_id={resume_id}")
            if candidate_id is not None and resume.candidate_id != candidate_id:
                raise ValueError("所选简历与候选人 ID 不匹配")
            return resume.candidate_id, resume.id

        if candidate_id is not None:
            resume = (
                db.query(Resume)
                .filter(Resume.candidate_id == candidate_id)
                .order_by(Resume.id.desc())
                .first()
            )
            if resume is not None:
                return candidate_id, resume.id

        # 旧版前端未提交 ID 时，尝试匹配上传接口已经保存的简历。
        if resume_text:
            resume = (
                db.query(Resume)
                .filter(Resume.parsed_text == resume_text)
                .order_by(Resume.id.desc())
                .first()
            )
            if resume is not None:
                return resume.candidate_id, resume.id
    finally:
        db.close()

    # 没有匹配记录（例如客户端直接调用 start-interview），创建一个可关联记录。
    created = save_candidate_and_resume(
        file_name="面试提交的简历文本.txt",
        file_path="",
        parsed_text=resume_text,
        parsed_data={"source": "start-interview-fallback"},
    )
    return created["candidate_id"], created["resume_id"]


def persist_interview_start(session_id: str, session: dict, request) -> None:
    """创建岗位与面试记录；失败时抛出异常，避免出现无关联面试。"""
    candidate_id, resume_id = resolve_candidate_resume(
        resume_text=session.get("resume_text", ""),
        candidate_id=getattr(request, "candidate_id", None),
        resume_id=getattr(request, "resume_id", None),
    )

    job_requirement_id = session.get("job_requirement_id")
    if job_requirement_id is None:
        job_requirement_id = save_job_requirement(
            job_name=session.get("job_name") or "未识别岗位",
            requirement_text=session.get("job_requirement", ""),
            requirement_data=None,
        )

    create_interview_record(
        session_id=session_id,
        candidate_id=candidate_id,
        job_requirement_id=job_requirement_id,
        resume_id=resume_id,
        metadata={"max_rounds": MAX_INTERVIEW_ROUNDS},
    )

    session["candidate_id"] = candidate_id
    session["resume_id"] = resume_id
    session["job_requirement_id"] = job_requirement_id


# ============================================================
# 新增：面试综合评估辅助函数
# 不修改原有 Agent、语音及视觉业务流程
# ============================================================

def create_interview_evaluator(session_id: str) -> InterviewEvaluator:
    """为每次面试创建独立的评估器。"""

    evaluator = InterviewEvaluator()
    evaluator.start_session(session_id)

    return evaluator


def collect_resume_evidence(session: dict) -> dict:
    """收集简历自述证书和简历图片识别线索，不把它们直接当作已核验证书。"""
    evidence = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "items": [],
        "certificates": [],
        "images": [],
    }
    resume_id = session.get("resume_id")
    candidate_id = session.get("candidate_id")
    if not resume_id and not candidate_id:
        return evidence

    db = SessionLocal()
    try:
        resume_query = db.query(Resume)
        if resume_id:
            resume_query = resume_query.filter(Resume.id == resume_id)
        else:
            resume_query = resume_query.filter(Resume.candidate_id == candidate_id)
        resume = resume_query.order_by(Resume.id.desc()).first()
        parsed_data = getattr(resume, "parsed_data", None) if resume else None
        if isinstance(parsed_data, dict):
            evidence_items = parsed_data.get("evidence_items")
            all_evidence_items = (
                evidence_items
                if isinstance(evidence_items, list)
                else build_resume_evidence_items(
                    parsed_data,
                    parsed_text=getattr(resume, "parsed_text", "") or "",
                    file_name=getattr(resume, "file_name", "") or "",
                )
            )
            # The full provenance record remains on Resume.parsed_data. Only
            # job-relevant claims are copied into the interview report; avoid
            # duplicating contact, identity, and address data there.
            private_resume_fields = {
                "name", "age", "gender", "phone", "email", "address", "hometown"
            }
            evidence["items"] = [
                item for item in all_evidence_items
                if isinstance(item, dict) and item.get("field") not in private_resume_fields
            ]
            certificates = parsed_data.get("certificates") or parsed_data.get("certificate_text") or []
            if isinstance(certificates, str):
                certificates = [item.strip() for item in re.split(r"[、，,;；\n]+", certificates) if item.strip()]
            if isinstance(certificates, list):
                evidence["certificates"] = [
                    {
                        "name": str(item.get("name") or item.get("certificate") or item)
                        if isinstance(item, dict) else str(item),
                        "source": "简历提取",
                        "verification_status": "待核验",
                    }
                    for item in certificates
                    if item
                ]

        media_query = db.query(CandidateMedia)
        if resume_id:
            media_query = media_query.filter(
                CandidateMedia.candidate_id == candidate_id,
                (CandidateMedia.resume_id == resume_id)
                | CandidateMedia.resume_id.is_(None),
            )
        else:
            media_query = media_query.filter(CandidateMedia.candidate_id == candidate_id)
        for row in media_query.order_by(CandidateMedia.id.asc()).all():
            if len(evidence["images"]) >= 30:
                break
            analysis = row.analysis_result if isinstance(row.analysis_result, dict) else {}
            category = analysis.get("category") or row.media_type
            source_type = row.source_type or ""
            is_resume_image = source_type in ("resume_upload", "embedded_resume")
            is_certificate = row.media_type == "certificate" or category == "certificate"
            if not (is_certificate or is_resume_image):
                continue
            def as_list(value):
                if isinstance(value, list):
                    return value
                if isinstance(value, str) and value.strip():
                    return [value.strip()]
                return []

            evidence["images"].append({
                "media_id": row.id,
                "name": row.original_filename,
                "category": category,
                "description": str(analysis.get("description") or "")[:1200],
                "visible_items": as_list(analysis.get("visible_items")),
                "certificate_title": analysis.get("certificate_title"),
                "issuing_organization": analysis.get("issuing_organization"),
                "validity_text": analysis.get("validity_text"),
                "certificate_text": as_list(analysis.get("certificate_text"))[:20],
                "uncertainties": as_list(analysis.get("uncertainties"))[:20],
                "analysis_status": row.classification_status,
                "source": "简历图片",
                "verification_status": "图像识别线索，需人工核验原件",
            })
            media_value = (
                analysis.get("certificate_title")
                or analysis.get("description")
                or row.original_filename
            )
            evidence["items"].append({
                "evidence_id": f"candidate-media-{row.id}",
                "schema_version": EVIDENCE_SCHEMA_VERSION,
                "evidence_type": "certificate_image" if is_certificate else "resume_image_description",
                "field": "certificate" if is_certificate else "portfolio_image",
                "label": "证书图片线索" if is_certificate else "简历图片描述",
                "value": str(media_value)[:1200],
                "source": {
                    "source_type": source_type or "candidate_media",
                    "media_id": row.id,
                    "file_name": row.original_filename,
                    "category": category,
                },
                "extraction": {
                    "method": "vision_language_model",
                    "status": row.classification_status,
                    "confidence": None,
                },
                "verification": {
                    "status": "not_independently_verified",
                    "note": "视觉模型仅提供图片内容线索，不证明证书真伪、归属或有效性。",
                },
                "details": {
                    "description": str(analysis.get("description") or "")[:1200],
                    "certificate_title": analysis.get("certificate_title"),
                    "issuing_organization": analysis.get("issuing_organization"),
                    "validity_text": analysis.get("validity_text"),
                    "certificate_text": as_list(analysis.get("certificate_text"))[:20],
                    "uncertainties": as_list(analysis.get("uncertainties"))[:20],
                },
            })
    except Exception as exc:
        print(f"[Evaluation] 读取简历佐证失败：{exc}")
    finally:
        db.close()
    return evidence


async def generate_session_evaluation(session_id: str) -> dict:
    """
    统一生成最终评价。

    原有 Agent 仍负责面试评价；
    InterviewEvaluator 负责整合 Agent 评价与视觉摘要。
    同一会话已有最终结果时，直接返回缓存，避免重复生成。
    """

    session = INTERVIEW_SESSIONS.get(session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="面试会话不存在"
        )

    # 避免重复调用模型；如果上次数据库保存失败，这里会再次尝试保存。
    cached_result = session.get("final_evaluation")

    if cached_result is not None:
        try:
            save_interview_evaluation(
                session_id=session_id,
                report=cached_result,
                evaluator_version=cached_result.get(
                    "evaluation_version",
                    InterviewEvaluator.EVALUATION_VERSION,
                ),
            )
        except Exception as exc:
            print(f"[DB] 重试保存最终评估失败：session_id={session_id}, error={exc}")
        return cached_result

    agent = session.get("agent")

    if agent is None:
        raise HTTPException(
            status_code=500,
            detail="当前面试会话没有关联 Agent"
        )

    evaluator = session.get("evaluator")

    if evaluator is None:
        evaluator = create_interview_evaluator(session_id)
        session["evaluator"] = evaluator

    # 保留原有 Agent 的评价生成逻辑
    resume_evidence = collect_resume_evidence(session)
    base_evaluation = await asyncio.to_thread(
        agent.generate_final_evaluation,
        resume_evidence,
    )

    # 统一整合面试评价与视觉评估摘要
    final_evaluation = evaluator.build_final_evaluation(
        agent=agent,
        base_evaluation=base_evaluation,
        session_id=session_id
    )

    #print("\n========== 评价数据排查 ==========")
    #print("Agent 原始评价：", base_evaluation)
    #print("最终评价数据：", final_evaluation)
    #print("==================================\n")
    
    
    session["final_evaluation"] = final_evaluation

    try:
        save_interview_evaluation(
            session_id=session_id,
            report=final_evaluation,
            evaluator_version=final_evaluation.get(
                "evaluation_version",
                InterviewEvaluator.EVALUATION_VERSION,
            ),
        )
    except Exception as exc:
        print(f"[DB] 保存最终评估失败：session_id={session_id}, error={exc}")

    return final_evaluation


def mark_interview_finished(session: dict) -> None:
    """统一设置面试结束状态，并同步更新数据库状态。"""

    session["phase"] = "finished"
    session["current_question"] = None
    session["voice_state"] = "finished"
    session["listening_enabled"] = False
    session["processing"] = False

    session_id = session.get("session_id")
    if session_id:
        try:
            mark_interview_status(session_id, "completed")
        except Exception as exc:
            print(f"[DB] 更新面试结束状态失败：session_id={session_id}, error={exc}")



# ============================================================
# 5. 首页
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse
)
async def home():

    html_file = TEMPLATE_DIR / "index.html"

    if not html_file.exists():

        return HTMLResponse(
            "<h1>找不到 templates/index.html</h1>",
            status_code=500
        )

    return HTMLResponse(
        html_file.read_text(
            encoding="utf-8"
        )
    )


class JobRequirementRequest(BaseModel):
    role_code: str
    employer_name: str | None = None
    job_name: str | None = None
    work_location: str | None = None
    recipient_age: str | None = None
    live_in: str | None = None
    salary_range: str | None = None
    required_certificates: str | list[str] | None = None
    core_responsibilities: str | list[str] | None = None
    ability_requirements: str | list[str] | None = None
    eligibility_requirements: str | list[str] | None = None
    additional_requirements: str | list[str] | None = None


@app.get("/api/job-requirements")
async def list_job_requirements():
    db = SessionLocal()
    try:
        templates = ensure_role_templates(db)
        rows = (
            db.query(JobRequirement)
            .order_by(JobRequirement.job_code, JobRequirement.version.desc())
            .all()
        )
        latest_postings = {}
        for row in rows:
            data = row.requirement_data if isinstance(row.requirement_data, dict) else {}
            if data.get("record_type") == "job_posting":
                latest_postings.setdefault(row.job_code, row)
        return {
            "templates": [serialize_job_requirement(row) for row in templates],
            "job_postings": [serialize_job_requirement(row) for row in latest_postings.values()],
        }
    finally:
        db.close()


@app.post("/api/job-requirements/parse-file")
async def parse_job_requirement_file(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf", ".docx", ".pptx"}:
        raise HTTPException(status_code=400, detail="需求文件仅支持 PDF、DOCX、PPTX")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传的需求文件为空")
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="需求文件不能超过 20 MB")
    temp_path = None
    try:
        with NamedTemporaryFile(prefix="job_requirement_", suffix=suffix, delete=False) as temp:
            temp.write(content)
            temp_path = Path(temp.name)
        extracted = extract_resume_text(str(temp_path)).strip()
        if not extracted:
            raise HTTPException(status_code=422, detail="未能从文件中提取文字，请检查文件或直接补充需求")
        return {"success": True, "filename": Path(file.filename or "需求文件").name, "text": extracted[:20000]}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"需求文件解析失败：{exc}")
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _job_requirement_payload(request: JobRequirementRequest) -> dict:
    return {
        key: getattr(request, key)
        for key in (
            "job_name", "work_location", "recipient_age", "live_in", "salary_range",
            "required_certificates", "core_responsibilities", "ability_requirements",
            "eligibility_requirements", "additional_requirements",
        )
    }


@app.post("/api/job-requirements")
async def create_job_requirement(request: JobRequirementRequest):
    db = SessionLocal()
    try:
        ensure_role_templates(db)
        row = create_job_posting_version(
            db,
            role_code=request.role_code,
            data=_job_requirement_payload(request),
            employer_name=request.employer_name,
        )
        return {"success": True, "job_requirement": serialize_job_requirement(row)}
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        db.close()


@app.put("/api/job-requirements/{job_requirement_id}")
async def update_job_requirement(job_requirement_id: int, request: JobRequirementRequest):
    db = SessionLocal()
    try:
        current = db.query(JobRequirement).filter(JobRequirement.id == job_requirement_id).first()
        if current is None:
            raise HTTPException(status_code=404, detail="岗位需求不存在")
        current_data = current.requirement_data if isinstance(current.requirement_data, dict) else {}
        if current_data.get("record_type") != "job_posting":
            raise HTTPException(status_code=400, detail="系统岗位模板不能直接覆盖，请先保存为招聘职位")
        employer_name = request.employer_name
        if employer_name is None and current.employer:
            employer_name = current.employer.name
        row = create_job_posting_version(
            db,
            role_code=request.role_code,
            data=_job_requirement_payload(request),
            job_code=current.job_code,
            employer_name=employer_name,
        )
        return {"success": True, "job_requirement": serialize_job_requirement(row)}
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        db.close()


# ============================================================
# 6. 上传简历
# ============================================================

def archive_resume_images(
    file_path: Path,
    candidate_id: int,
    resume_id: int,
    cleanup_source_after: bool = False,
) -> list[dict]:
    """后台提取并归档简历图片；图片文件/元数据先落盘，再逐张调用视觉模型。"""
    saved: list[dict] = []
    media_ids: list[int] = []
    db = SessionLocal()
    try:
        suffix = file_path.suffix.lower()
        if suffix in ALLOWED_IMAGE_EXTENSIONS:
            try:
                record = save_media_record(
                    db, candidate_id=candidate_id, resume_id=resume_id,
                    source_path=file_path, original_filename=file_path.name,
                    media_type="resume_image", source_type="resume_upload",
                    consent_confirmed=False, classify=False,
                )
                saved.append(record)
                media_ids.append(int(record["id"]))
            except Exception as exc:
                print(f"[CandidateMedia] 图片简历归档失败：{exc}")
        else:
            embedded = extract_embedded_images(str(file_path), max_images=300)
            print(f"[CandidateMedia] 本次提取到 {len(embedded)} 张去重后的内嵌图片")
            for index, item in enumerate(embedded, start=1):
                temp_path = None
                try:
                    original = str(item.get("filename") or f"embedded_{index}.png")
                    ext = Path(original).suffix.lower()
                    if ext not in ALLOWED_IMAGE_EXTENSIONS:
                        mime = str(item.get("content_type") or "image/png").lower()
                        ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/bmp": ".bmp", "image/tiff": ".tiff"}.get(mime, ".png")
                    with NamedTemporaryFile(prefix="resume_embedded_", suffix=ext, delete=False) as temp:
                        temp.write(item["data"])
                        temp_path = Path(temp.name)
                    record = save_media_record(
                        db, candidate_id=candidate_id, resume_id=resume_id,
                        source_path=temp_path, original_filename=original,
                        media_type="other", source_type="embedded_resume",
                        consent_confirmed=False, classify=False,
                    )
                    saved.append(record)
                    media_ids.append(int(record["id"]))
                except Exception as exc:
                    print(f"[CandidateMedia] 第 {index} 张内嵌图片归档失败：{exc}")
                finally:
                    if temp_path:
                        try:
                            temp_path.unlink(missing_ok=True)
                        except Exception:
                            pass
    finally:
        db.close()
        if cleanup_source_after:
            _remove_duplicate_upload(file_path)

    # VLM 调用在后台任务中执行，不阻塞简历文本解析和面试启动。
    for media_id in media_ids:
        classify_media_record(media_id)
    print(f"[CandidateMedia] 图片后台任务结束：candidate_id={candidate_id}, archived={len(saved)}")
    return saved


def _resume_has_archived_media(resume_id: int | None) -> bool:
    if resume_id is None:
        return False
    db = SessionLocal()
    try:
        return db.query(CandidateMedia.id).filter(CandidateMedia.resume_id == resume_id).first() is not None
    finally:
        db.close()


def _remove_duplicate_upload(path: Path) -> None:
    """Remove only the newly written duplicate inside the resume upload folder."""
    try:
        resolved = path.resolve()
        if resolved.parent == RESUME_DIR.resolve() and resolved.is_file():
            resolved.unlink()
    except OSError as exc:
        print(f"[Resume] 重复上传文件清理失败：{exc}")


def _reused_resume_upload_response(
    *,
    original_filename: str,
    save_path: Path,
    existing: dict,
    background_tasks: BackgroundTasks,
    archive_embedded_images: bool,
) -> dict:
    candidate_id = int(existing["candidate_id"])
    resume_id = int(existing["resume_id"])
    should_archive_images = archive_embedded_images and not _resume_has_archived_media(resume_id)
    if should_archive_images:
        background_tasks.add_task(
            archive_resume_images,
            save_path,
            candidate_id,
            resume_id,
            cleanup_source_after=True,
        )
    else:
        _remove_duplicate_upload(save_path)
    parsed_data = existing.get("parsed_data") or {}
    return {
        "success": True,
        "filename": original_filename,
        "message": (
            "检测到相同简历，已复用已有解析结果和数据库记录；图片材料正在补充归档"
            if should_archive_images
            else "检测到相同简历，已复用已有解析结果、候选人和简历记录"
        ),
        "text": existing.get("parsed_text") or "",
        "candidate_id": existing.get("candidate_id"),
        "resume_id": existing.get("resume_id"),
        "candidate_name": existing.get("candidate_name"),
        "qr_data": parsed_data.get("qr_data", {}),
        "parsed_data": parsed_data,
        "media_count": 0,
        "media_status": "queued" if should_archive_images else "reused_existing_media",
        "media_records": [],
        "reused_resume": True,
    }


@app.post("/upload-resume")
async def upload_resume(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    archive_embedded_images: bool = Form(default=True),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="没有选择文件")

    original_filename = Path(file.filename).name
    suffix = Path(original_filename).suffix.lower()

    ALLOWED_RESUME_EXTENSIONS = {
        ".pdf",
        ".docx",
        ".pptx",
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
    }

    if suffix not in ALLOWED_RESUME_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="不支持该文件格式，请上传 PDF、DOCX、PPTX 或常见图片格式。",
        )

    # 使用唯一文件名，避免覆盖其他候选人的文件
    stored_filename = f"{uuid.uuid4().hex}{suffix}"
    save_path = RESUME_DIR / stored_filename

    try:
        # 1. 保存上传文件
        with save_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print(f"[Resume] 收到文件：{original_filename}")
        print(f"[Resume] 保存路径：{save_path.resolve()}")

        # Exact byte matches can reuse the previous database row before OCR,
        # QR fetching, or the structured resume model is called again.
        source_file_hash = calculate_file_sha256(save_path)
        existing_resume = find_existing_resume(
            source_file_hash=source_file_hash,
        )
        if existing_resume is not None:
            return _reused_resume_upload_response(
                original_filename=original_filename,
                save_path=save_path,
                existing=existing_resume,
                background_tasks=background_tasks,
                archive_embedded_images=archive_embedded_images,
            )

        # 2. 提取普通文字，包括解析器已经支持的 OCR
        try:
            resume_text = extract_resume_text(str(save_path)) or ""
        except Exception as exc:
            print(f"[Resume] 普通文字提取失败：{exc}")
            resume_text = ""

        print(f"[Resume] 普通文字长度：{len(resume_text)}")

        # 3. 解码二维码，并尝试获取二维码网页内容
        try:
            qr_data = await parse_qr_resume(str(save_path))
        except Exception as exc:
            print(f"[Resume] 二维码解析异常：{exc}")
            qr_data = {
                "qr_found": False,
                "qr_count": 0,
                "results": [],
            }

        print(
            f"[Resume] 二维码检测结果："
            f"qr_found={qr_data.get('qr_found')}, "
            f"qr_count={qr_data.get('qr_count')}"
        )

        # 4. 合并公开网页中提取的文字
        web_text_parts = []

        for index, item in enumerate(
            qr_data.get("results", []), start=1
        ):
            qr_content = item.get("content", item.get("qr_content", ""))

            print(
                f"[Resume] 二维码 #{index}："
                f"page={item.get('page')}, content={qr_content}"
            )

            webpage = item.get("webpage") or {}

            if webpage.get("success") and webpage.get("text"):
                web_text_parts.append(
                    "[二维码网页简历]\n"
                    f"网页标题：{webpage.get('title', '')}\n"
                    f"网页链接：{webpage.get('url', '')}\n"
                    f"{webpage.get('text', '')}"
                )
                print(
                    f"[Resume] 网页文字获取成功，"
                    f"长度：{len(webpage['text'])}"
                )
            else:
                print(
                    f"[Resume] 网页文字获取失败："
                    f"{webpage.get('error', '没有网页文字或二维码不是网页链接')}"
                )

        if web_text_parts:
            resume_text = "\n\n".join(
                part
                for part in [resume_text.strip(), *web_text_parts]
                if part.strip()
            )

        print(f"[Resume] 合并后的文本长度：{len(resume_text)}")

        # Older database rows may not yet carry the file fingerprint. Compare
        # their stored text and original file bytes before structured parsing.
        existing_resume = find_existing_resume(
            source_file_hash=source_file_hash,
            parsed_text=resume_text,
        )
        if existing_resume is not None:
            return _reused_resume_upload_response(
                original_filename=original_filename,
                save_path=save_path,
                existing=existing_resume,
                background_tasks=background_tasks,
                archive_embedded_images=archive_embedded_images,
            )

        # 5. 没有可用文本时，明确返回失败原因
        # 保留原文件，方便检查；此时不创建候选人和简历数据库记录
        if not resume_text.strip():
            if qr_data.get("qr_found"):
                message = (
                    "已检测到二维码或二维码内容，但暂未获取到简历文字。"
                    "请检查二维码内容和网页访问结果。"
                )
            else:
                message = (
                    "文件已接收，但未提取到文字，也未识别到二维码。"
                    "请检查图片清晰度，并确认 OCR 和二维码解析功能正常。"
                )

            print("[Resume] 没有可入库文本，本次不执行 MySQL 保存。")

            return {
                "success": False,
                "filename": original_filename,
                "message": message,
                "text": "",
                "qr_data": qr_data,
            }

        # 6. 结构化解析，只执行一次
        parsed_data = parse_resume_structured(
            str(save_path),
            resume_text=resume_text,
        )

        if not isinstance(parsed_data, dict):
            parsed_data = {}

        parsed_data["qr_data"] = qr_data
        parsed_data["source_file_hash"] = source_file_hash

        # 7. 保存候选人和简历
        print("[Resume] 开始写入 MySQL...")

        db_result = save_candidate_and_resume(
            file_name=original_filename,
            file_path=str(save_path.resolve()),
            parsed_text=resume_text,
            parsed_data=parsed_data,
        )

        print(f"[Resume] MySQL 保存结果：{db_result}")

        if not isinstance(db_result, dict):
            raise RuntimeError("数据库保存函数未返回预期的字典结果")

        required_keys = (
            "candidate_id",
            "resume_id",
            "candidate_name",
        )
        missing_keys = [
            key for key in required_keys if key not in db_result
        ]

        if missing_keys:
            raise RuntimeError(
                f"数据库保存结果缺少字段：{missing_keys}"
            )

        # 图片提取、文件归档、VLM 分析放到后台；文本和结构化数据先返回，
        # 用户可立即开始面试。未传表单字段时默认开启图片归档。
        stored_parsed_data = db_result.get("parsed_data", parsed_data)
        reused_resume = bool(db_result.get("reused_resume"))
        should_archive_images = archive_embedded_images and (
            not reused_resume
            or not _resume_has_archived_media(int(db_result["resume_id"]))
        )
        if should_archive_images:
            background_tasks.add_task(
                archive_resume_images,
                save_path,
                int(db_result["candidate_id"]),
                int(db_result["resume_id"]),
                cleanup_source_after=reused_resume,
            )
        elif reused_resume:
            _remove_duplicate_upload(save_path)

        return {
            "success": True,
            "filename": original_filename,
            "message": (
                "检测到相同简历，已复用已有解析结果和数据库记录；图片材料正在补充归档"
                if reused_resume and should_archive_images
                else
                "检测到相同简历，已复用已有解析结果、候选人和简历记录"
                if reused_resume
                else "简历文本解析并保存成功；图片材料正在后台归档和分析"
                if archive_embedded_images
                else "简历上传、解析并保存成功"
            ),
            "text": resume_text,
            "candidate_id": db_result["candidate_id"],
            "resume_id": db_result["resume_id"],
            "candidate_name": db_result["candidate_name"],
            "qr_data": stored_parsed_data.get("qr_data", qr_data),
            "parsed_data": stored_parsed_data,
            "media_count": 0,
            "media_status": (
                "queued" if should_archive_images
                else "reused_existing_media" if reused_resume
                else "skipped_by_request"
            ),
            "media_records": [],
            "reused_resume": reused_resume,
        }

    except HTTPException:
        raise

    except Exception as exc:
        print(f"[RESUME] 上传、解析或数据库保存失败：{exc}")

        # 发生异常时暂时保留文件，方便排查。
        # 确认不需要保留后，再恢复原来的删除策略。
        raise HTTPException(
            status_code=500,
            detail=f"简历处理失败：{str(exc)}",
        )

    finally:
        await file.close()

# ============================================================
# 6.05 候选人作品图片独立上传与查询
# ============================================================
@app.post("/candidate-media/upload")
async def upload_candidate_media(
    background_tasks: BackgroundTasks,
    candidate_id: int = Form(...),
    resume_id: int | None = Form(default=None),
    media_type: str = Form(default="other"),
    consent_confirmed: bool = Form(default=False),
    file: UploadFile = File(...),
):
    """上传候选人作品照片。需明确确认有权上传并处理该图片。"""
    if not consent_confirmed:
        raise HTTPException(status_code=400, detail="请先确认已取得图片上传和处理所需的授权")
    if media_type not in MEDIA_TYPES:
        raise HTTPException(status_code=400, detail=f"media_type 必须为：{', '.join(sorted(MEDIA_TYPES))}")
    if not file.filename:
        raise HTTPException(status_code=400, detail="请选择图片")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="只支持 JPG、PNG、WEBP、BMP、TIF/TIFF 图片")

    temp_path = None
    db = SessionLocal()
    try:
        candidate = db.execute(sql_text("SELECT id FROM candidates WHERE id=:id"), {"id": candidate_id}).first()
        if not candidate:
            raise HTTPException(status_code=404, detail=f"候选人不存在：candidate_id={candidate_id}")
        if resume_id is not None:
            resume = db.query(Resume).filter(Resume.id == resume_id).first()
            if not resume:
                raise HTTPException(status_code=404, detail=f"简历不存在：resume_id={resume_id}")
            if resume.candidate_id != candidate_id:
                raise HTTPException(status_code=400, detail="resume_id 与 candidate_id 不匹配")

        content = await file.read(MAX_IMAGE_BYTES + 1)
        if not content:
            raise HTTPException(status_code=400, detail="上传的图片为空")
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"单张图片不能超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
        with NamedTemporaryFile(prefix="candidate_media_upload_", suffix=suffix, delete=False) as temp:
            temp.write(content)
            temp_path = Path(temp.name)
        try:
            from PIL import Image
            with Image.open(temp_path) as img:
                img.verify()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"文件不是有效图片：{exc}")

        record = save_media_record(
            db, candidate_id=candidate_id, resume_id=resume_id,
            source_path=temp_path, original_filename=file.filename,
            media_type=media_type, source_type="additional_upload",
            consent_confirmed=True, classify=False,
        )
        background_tasks.add_task(classify_media_record, int(record["id"]))
        return {"success": True, "message": "图片已保存；视觉分析已进入后台队列", "media": record}
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        print(f"[CandidateMedia] 图片上传失败：{exc}")
        raise HTTPException(status_code=500, detail=f"图片保存失败：{str(exc)}")
    finally:
        if temp_path:
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass
        await file.close()
        db.close()


@app.get("/candidates/{candidate_id}/media")
async def list_candidate_media(candidate_id: int, resume_id: int | None = None):
    """查询候选人的图片材料元数据；出于隐私考虑不直接暴露静态文件路径 URL。"""
    db = SessionLocal()
    try:
        candidate = db.execute(sql_text("SELECT id FROM candidates WHERE id=:id"), {"id": candidate_id}).first()
        if not candidate:
            raise HTTPException(status_code=404, detail="候选人不存在")
        query = db.query(CandidateMedia).filter(CandidateMedia.candidate_id == candidate_id)
        if resume_id is not None:
            query = query.filter(CandidateMedia.resume_id == resume_id)
        rows = query.order_by(CandidateMedia.id.desc()).all()
        return {"candidate_id": candidate_id, "count": len(rows), "items": [serialize_media(row) for row in rows]}
    finally:
        db.close()


# ============================================================
# 6.1 手动填写简历
# ============================================================
class ManualResumeRequest(BaseModel):
    name: str
    age: int | None = None
    gender: str | None = None
    phone: str | None = None
    email: str | None = None
    education: str | None = None
    experience_years: float | None = None
    service_roles: list[str] = []
    skills: list[str] = []
    certificates: list[str] = []
    work_experience: str | None = None
    self_introduction: str | None = None


@app.post("/manual-resume")
async def create_manual_resume(request: ManualResumeRequest):
    """接收手工填写的简历，结构化处理并保存候选人与简历记录。"""
    name = (request.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="请填写候选人姓名")

    fields = [
        ("姓名", name),
        ("年龄", request.age),
        ("性别", request.gender),
        ("电话", request.phone),
        ("邮箱", request.email),
        ("学历", request.education),
        ("工作年限", request.experience_years),
        ("应聘岗位", "、".join(request.service_roles or [])),
        ("专业技能", "、".join(request.skills or [])),
        ("资格证书", "、".join(request.certificates or [])),
        ("工作经历", request.work_experience),
        ("自我介绍", request.self_introduction),
    ]
    text_parts = []
    for label, value in fields:
        if value is None:
            continue
        value = str(value).strip()
        if value:
            text_parts.append(f"{label}：{value}")

    resume_text = "\n".join(text_parts)
    if not resume_text.strip():
        raise HTTPException(status_code=400, detail="请至少填写一项简历信息")

    existing_resume = find_existing_resume(parsed_text=resume_text)
    if existing_resume is not None:
        return {
            "success": True,
            "message": "检测到相同的手动简历，已复用已有解析结果和数据库记录",
            "text": existing_resume.get("parsed_text") or resume_text,
            "parsed_data": existing_resume.get("parsed_data") or {},
            "candidate_id": existing_resume.get("candidate_id"),
            "resume_id": existing_resume.get("resume_id"),
            "candidate_name": existing_resume.get("candidate_name"),
            "reused_resume": True,
        }

    try:
        parsed_data = parse_resume_text_structured(
            resume_text,
            source_name="manual_entry",
            source_type="manual",
        )
        if not isinstance(parsed_data, dict):
            parsed_data = {}

        # 表单中明确填写的值优先，避免自动解析误覆盖用户输入。
        parsed_data.update({
            "name": name,
            "age": request.age,
            "gender": request.gender,
            "phone": request.phone,
            "email": request.email,
            "education": request.education,
            "experience_years": request.experience_years,
            "service_roles": request.service_roles or [],
            "skills": request.skills or [],
            "certificates": request.certificates or [],
            "work_experience": request.work_experience,
            "self_introduction": request.self_introduction,
            "source": "manual",
        })

        db_result = save_candidate_and_resume(
            file_name=f"{name}_手动填写简历.txt",
            file_path="",
            parsed_text=resume_text,
            parsed_data=parsed_data,
        )
        if not isinstance(db_result, dict):
            raise RuntimeError("数据库保存函数未返回预期的字典结果")
        for key in ("candidate_id", "resume_id", "candidate_name"):
            if key not in db_result:
                raise RuntimeError(f"数据库保存结果缺少字段：{key}")

        return {
            "success": True,
            "message": "手动填写的简历已解析并保存",
            "text": resume_text,
            "parsed_data": db_result.get("parsed_data", parsed_data),
            "candidate_id": db_result["candidate_id"],
            "resume_id": db_result["resume_id"],
            "candidate_name": db_result["candidate_name"],
            "reused_resume": bool(db_result.get("reused_resume")),
        }
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[Resume] 手动简历保存失败：{exc}")
        raise HTTPException(status_code=500, detail=f"手动简历处理失败：{str(exc)}")


# ============================================================
# 6.2 输入网址解析网页简历
# ============================================================
class ResumeUrlRequest(BaseModel):
    url: str


@app.post("/parse-resume-url")
async def create_resume_from_url(request: ResumeUrlRequest):
    """解析用户提交的公开网页，结构化处理并保存候选人与简历记录。"""
    url = (request.url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="请输入简历网址")

    try:
        webpage = await parse_resume_url(url)
        if not isinstance(webpage, dict) or not webpage.get("success"):
            error = webpage.get("error", "网页解析失败") if isinstance(webpage, dict) else "网页解析失败"
            raise HTTPException(status_code=422, detail=error)

        resume_text = (webpage.get("text") or "").strip()
        if not resume_text:
            raise HTTPException(
                status_code=422,
                detail="网页已访问，但没有提取到简历文字。请确认网址可公开访问。",
            )

        existing_resume = find_existing_resume(parsed_text=resume_text)
        if existing_resume is not None:
            return {
                "success": True,
                "message": "检测到相同的网页简历内容，已复用已有解析结果和数据库记录",
                "url": webpage.get("url") or url,
                "title": webpage.get("title") or "",
                "text": existing_resume.get("parsed_text") or resume_text,
                "parsed_data": existing_resume.get("parsed_data") or {},
                "candidate_id": existing_resume.get("candidate_id"),
                "resume_id": existing_resume.get("resume_id"),
                "candidate_name": existing_resume.get("candidate_name"),
                "reused_resume": True,
            }

        parsed_data = parse_resume_text_structured(
            resume_text,
            source_name=webpage.get("title") or url,
            source_type="url",
        )
        if not isinstance(parsed_data, dict):
            parsed_data = {}
        parsed_data["source"] = "url"
        parsed_data["source_url"] = webpage.get("url") or url
        parsed_data["webpage_title"] = webpage.get("title") or ""

        safe_title = (webpage.get("title") or "网页简历").replace("/", "_").replace("\\", "_")[:80]
        db_result = save_candidate_and_resume(
            file_name=f"{safe_title}_{datetime.now().strftime('%Y%m%d%H%M%S')}.txt",
            file_path="",
            parsed_text=resume_text,
            parsed_data=parsed_data,
        )
        if not isinstance(db_result, dict):
            raise RuntimeError("数据库保存函数未返回预期的字典结果")
        for key in ("candidate_id", "resume_id", "candidate_name"):
            if key not in db_result:
                raise RuntimeError(f"数据库保存结果缺少字段：{key}")

        return {
            "success": True,
            "message": "网页简历解析并保存成功",
            "url": webpage.get("url") or url,
            "title": webpage.get("title") or "",
            "text": resume_text,
            "parsed_data": db_result.get("parsed_data", parsed_data),
            "candidate_id": db_result["candidate_id"],
            "resume_id": db_result["resume_id"],
            "candidate_name": db_result["candidate_name"],
            "reused_resume": bool(db_result.get("reused_resume")),
        }
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[Resume] 网页简历处理失败：{exc}")
        raise HTTPException(status_code=500, detail=f"网页简历处理失败：{str(exc)}")


# ============================================================
# 7. TTS辅助函数
# ============================================================

async def generate_tts_audio(
    text: str
):

    if not text:

        return {
            "audio": None,
            "audio_type": None,
            "error": "TTS文本为空"
        }

    try:

        tts = AliyunTTS()

        tts_result = await asyncio.to_thread(
            tts.synthesize_bytes,
            text
        )

        if not tts_result:

            return {
                "audio": None,
                "audio_type": None,
                "error": "TTS没有返回音频"
            }

        audio_bytes = tts_result.get(
            "audio"
        )

        content_type = tts_result.get(
            "content_type"
        )

        if not audio_bytes:

            return {
                "audio": None,
                "audio_type": content_type,
                "error": "TTS音频为空"
            }

        audio_base64 = (
            base64.b64encode(
                audio_bytes
            )
            .decode("ascii")
        )

        return {
            "audio": audio_base64,
            "audio_type": content_type or "audio/mpeg",
            "error": None
        }

    except Exception as e:

        print(
            "[TTS] 生成失败：",
            e
        )

        return {
            "audio": None,
            "audio_type": None,
            "error": str(e)
        }


# ============================================================
# 8. 开始面试
# ============================================================

class StartInterviewRequest(BaseModel):
    job_requirement: str | None = None
    resume_text: str

    candidate_id: int | None = None
    resume_id: int | None = None
    job_requirement_id: int | None = None

@app.post("/start-interview")
async def start_interview(
    request: StartInterviewRequest
):

    selected_job_requirement_id = request.job_requirement_id
    job_requirement = (request.job_requirement or "").strip()
    if selected_job_requirement_id is not None:
        requirement_db = SessionLocal()
        try:
            requirement_row = (
                requirement_db.query(JobRequirement)
                .filter(JobRequirement.id == selected_job_requirement_id)
                .first()
            )
            if requirement_row is None:
                raise HTTPException(status_code=404, detail="所选岗位需求不存在，请刷新页面后重试")
            job_requirement = (requirement_row.requirement_text or "").strip()
        finally:
            requirement_db.close()

    resume_text = (
        request.resume_text.strip()
    )

    if not job_requirement:

        raise HTTPException(
            status_code=400,
            detail="请先填写招聘需求"
        )

    if not resume_text:

        raise HTTPException(
            status_code=400,
            detail="请先上传并解析简历"
        )

    agent = None

    try:

        agent = HousekeepingAgent()

        # ====================================================
        # ① 识别岗位
        # ====================================================

        job_name = agent.identify_job(
            job_requirement
        )

        # ====================================================
        # ② 提取招聘要求
        # ====================================================

        agent.extract_employer_requirements(
            job_requirement
        )

        # ====================================================
        # ③ 分析简历
        # ====================================================

        # 优先读取上传时保存的结构化简历字段；旧前端没传 resume_id 时按全文匹配。
        structured_resume = {}
        resume_db = SessionLocal()
        try:
            resume_row = None
            if request.resume_id is not None:
                resume_row = resume_db.query(Resume).filter(Resume.id == request.resume_id).first()
            elif request.candidate_id is not None:
                resume_row = (resume_db.query(Resume)
                              .filter(Resume.candidate_id == request.candidate_id)
                              .order_by(Resume.id.desc()).first())
            else:
                resume_row = (resume_db.query(Resume)
                              .filter(Resume.parsed_text == resume_text)
                              .order_by(Resume.id.desc()).first())
            if resume_row is not None:
                candidate_data = getattr(resume_row, "parsed_data", None)
                if isinstance(candidate_data, dict):
                    structured_resume = candidate_data
        except Exception as exc:
            print(f"[Interview] 读取结构化简历失败，将只使用文本：{exc}")
        finally:
            resume_db.close()

        agent.analyze_candidate(
            employer_requirement=job_requirement,
            resume=resume_text,
            structured_resume=structured_resume,
        )

        # ====================================================
        # ④ 第一题
        # ====================================================

        question = None
        phase = None

        first_question = (
            agent.generate_first_question()
        )

        if (
            agent.current_requirement_index
            is not None
        ):

            question = first_question
            phase = "requirement"

        else:

            professional_question = (
                agent.generate_professional_question()
            )

            if professional_question:

                question = professional_question
                phase = "professional"

            
            else:

                session_id = str(uuid.uuid4())

                INTERVIEW_SESSIONS[session_id] = {
                    "session_id": session_id,
                    "agent": agent,
                    "phase": "finished",
                    "current_question": None,
                    "job_requirement": job_requirement,
                    "job_requirement_id": selected_job_requirement_id,
                    "resume_text": resume_text,
                    "job_name": job_name,
                    "round": 0,
                    "processing": False,
                    "voice_state": "finished",
                    "listening_enabled": False,
                    "asr": None,
                    "websocket": None,
                    "loop": None,

                    # 新增评估字段
                    "evaluator": create_interview_evaluator(session_id),
                    "final_evaluation": None
                }

                persist_interview_start(
                    session_id,
                    INTERVIEW_SESSIONS[session_id],
                    request,
                )

                final_evaluation = await generate_session_evaluation(
                    session_id
                )

                return {
                    "success": True,
                    "finished": True,
                    "session_id": session_id,
                    "job_name": job_name,
                    "question": "",
                    "evaluation": final_evaluation
                }


        # ====================================================
        # 第一题检查
        # ====================================================

        if not question:

            raise RuntimeError(
                "AI没有生成第一道面试问题"
            )

        question = str(
            question
        ).strip()

        print()
        print("=" * 60)
        print(
            "[INTERVIEW] 第一题：",
            question
        )
        print(
            "[INTERVIEW] 正在生成第一题语音..."
        )
        print("=" * 60)

        # ====================================================
        # 第一题 TTS
        # ====================================================

        tts_result = await generate_tts_audio(
            question
        )

        # ====================================================
        # 创建Session
        #
        # ★ 注意：
        # 这里不启动ASR。
        #
        # 第一题AI说完以后，
        # 前端发送audio_finished，
        # WebSocket才创建第一个ASR。
        # ====================================================

        session_id = str(
            uuid.uuid4()
        )

        INTERVIEW_SESSIONS[
            session_id
        ] = {

            "session_id": session_id,

            "agent": agent,
            
            # 新增：本场面试独立的评估器
            "evaluator": create_interview_evaluator(session_id),

            # 新增：最终评价缓存
            "final_evaluation": None,

            "phase": phase,

            "current_question":
                question,

            "job_requirement":
                job_requirement,

            "job_requirement_id":
                selected_job_requirement_id,

            "resume_text":
                resume_text,

            "job_name":
                job_name,

            "round": 0,

            "processing": False,

            "asr": None,

            "websocket": None,

            "loop": None,

            "voice_state":
                "ai_speaking",

            "listening_enabled":
                False,

            "initial_question_audio":
                tts_result["audio"],

            "initial_question_audio_type":
                tts_result["audio_type"],

            "initial_question_tts_error":
                tts_result["error"],

            "initial_question_sent":
                False
                
        }

        persist_interview_start(
            session_id,
            INTERVIEW_SESSIONS[session_id],
            request,
        )

        print(
            "[INTERVIEW] 第一题TTS生成完成"
        )

        print(
            "[INTERVIEW] session_id：",
            session_id
        )

        return {

            "success": True,

            "finished": False,

            "session_id":
                session_id,

            "job_name":
                job_name,

            "phase":
                phase,

            "question":
                question,

            "round":
                1,

            "max_rounds":
                MAX_INTERVIEW_ROUNDS,

            "audio":
                tts_result["audio"],

            "audio_type":
                tts_result["audio_type"],

            "tts_error":
                tts_result["error"],

            "listening":
                False,

            "voice_state":
                "ai_speaking"
        }

    except Exception as e:

        if agent is not None:

            try:
                agent.close()
            except Exception:
                pass

        raise HTTPException(
            status_code=500,
            detail=f"启动AI面试失败：{str(e)}"
        )


# ============================================================
# 9. 判断是不是明显的短/填充内容
# ============================================================

def is_short_or_filler_answer(
    text: str
) -> bool:

    if not text:
        return True

    cleaned = "".join(
        text.split()
    ).strip()

    if not cleaned:
        return True

    if cleaned in FILLER_WORDS:
        return True

    if len(cleaned) <= SHORT_ANSWER_LENGTH:
        return True

    return False


# ============================================================
# 10. 计算回答结束等待时间
# ============================================================

def get_answer_silence_seconds(
    answer: str
) -> float:

    if is_short_or_filler_answer(answer):

        return SHORT_ANSWER_SILENCE_SECONDS

    return NORMAL_SILENCE_SECONDS


# ============================================================
# 11. 去重拼接ASR结果
# ============================================================

def merge_asr_sentences(
    sentences
) -> str:

    result = []

    seen = set()

    for sentence in sentences:

        if not sentence:
            continue

        sentence = sentence.strip()

        if not sentence:
            continue

        normalized = "".join(
            sentence.split()
        )

        if not normalized:
            continue

        if normalized in seen:
            continue

        if result:

            previous = "".join(
                result[-1].split()
            )

            if normalized == previous:
                continue

        seen.add(normalized)

        result.append(
            sentence
        )

    return "".join(
        result
    ).strip()


# ============================================================
# 12. 原来的文字回答接口
# ============================================================

class AnswerInterviewRequest(BaseModel):

    session_id: str

    answer: str


async def process_answer(
    session_id: str,
    answer: str
):

    if session_id not in INTERVIEW_SESSIONS:

        raise HTTPException(
            status_code=404,
            detail="面试会话不存在"
        )

    session = INTERVIEW_SESSIONS[
        session_id
    ]

    agent = session["agent"]

    phase = session["phase"]

    current_question = (
        session["current_question"]
    )

    if phase == "finished":

        raise HTTPException(
            status_code=400,
            detail="本次面试已经结束"
        )

    if not current_question:

        raise HTTPException(
            status_code=400,
            detail="当前没有正在进行的问题"
        )

    answer = answer.strip()

    if not answer:

        raise HTTPException(
            status_code=400,
            detail="回答不能为空"
        )

    # ========================================================
    # 当前轮 +1
    # ========================================================

    session["round"] += 1

    current_round = session["round"]

    # 保存本轮题目和回答。使用当前轮次作为 question_order，重复调用会更新同一条记录。
    try:
        save_interview_answer(
            session_id=session_id,
            question_order=current_round,
            question_text=current_question,
            answer_text=answer,
            question_type=phase,
            answered_at=datetime.now(),
        )
    except Exception as exc:
        # 数据库写入错误记录日志，不中断已经运行的实时语音/Agent流程。
        print(
            f"[DB] 保存面试回答失败：session_id={session_id}, "
            f"question_order={current_round}, error={exc}"
        )

    print()
    print("=" * 60)
    print(
        f"[INTERVIEW] 第 {current_round} / "
        f"{MAX_INTERVIEW_ROUNDS} 轮"
    )
    print(
        "[INTERVIEW] 候选人：",
        answer
    )
    print("=" * 60)

    force_finish = (
        current_round
        >= MAX_INTERVIEW_ROUNDS
    )

    # ========================================================
    # 招聘要求阶段
    # ========================================================

    if phase == "requirement":

        analysis = await asyncio.to_thread(

            agent.analyze_answer,

            question=current_question,

            answer=answer
        )

        # ====================================================
        # 达到10轮
        # ====================================================

        if force_finish:

            final_evaluation = await generate_session_evaluation(
                session_id
            )

            mark_interview_finished(session)

            return {

                "success": True,

                "finished": True,

                "phase": "finished",

                "action": "finish",

                "question": "",

                "evaluation":
                    final_evaluation,

                "round":
                    current_round
            }

        # ====================================================
        # 生成下一题
        # ====================================================

        next_result = await asyncio.to_thread(

            agent.generate_next_question,

            analysis
        )

        if not isinstance(
            next_result,
            dict
        ):

            next_result = {
                "action": "end",
                "question": ""
            }

        action = next_result.get(
            "action",
            "end"
        )

        next_question = (
            next_result.get(
                "question",
                ""
            )
            or ""
        ).strip()

        # ====================================================
        # 追问
        # ====================================================

        if (
            action == "follow_up"
            and next_question
        ):

            session["phase"] = "requirement"

            session["current_question"] = (
                next_question
            )

            return {

                "success": True,

                "finished": False,

                "phase":
                    "requirement",

                "action":
                    "follow_up",

                "question":
                    next_question,

                "round":
                    current_round + 1
            }

        # ====================================================
        # 下一个招聘要求
        # ====================================================

        if (
            action == "next_requirement"
            and next_question
        ):

            session["phase"] = "requirement"

            session["current_question"] = (
                next_question
            )

            return {

                "success": True,

                "finished": False,

                "phase":
                    "requirement",

                "action":
                    "next_requirement",

                "question":
                    next_question,

                "round":
                    current_round + 1
            }

        # ====================================================
        # 专业能力
        # ====================================================

        if action == "professional":

            professional_question = (
                await asyncio.to_thread(
                    agent.generate_professional_question
                )
            )

            if professional_question:

                session["phase"] = "professional"

                session["current_question"] = (
                    professional_question
                )

                return {

                    "success": True,

                    "finished": False,

                    "phase":
                        "professional",

                    "action":
                        "professional",

                    "question":
                        professional_question,

                    "round":
                        current_round + 1
                }

        # ====================================================
        # 结束
        # ====================================================

        final_evaluation = await generate_session_evaluation(
            session_id
        )

        mark_interview_finished(session)
        
        return {

            "success": True,

            "finished": True,

            "phase": "finished",

            "action": "finish",

            "question": "",

            "evaluation":
                final_evaluation,

            "round":
                current_round
        }

    # ========================================================
    # 专业能力阶段
    # ========================================================

    if phase == "professional":

        professional_analysis = await asyncio.to_thread(

            agent.analyze_professional_answer,

            question=current_question,

            answer=answer
        )

        if force_finish:

            final_evaluation = await generate_session_evaluation(
                session_id
            )

            mark_interview_finished(session)

            return {

                "success": True,

                "finished": True,

                "phase": "finished",

                "action": "finish",

                "question": "",

                "professional_analysis":
                    professional_analysis,

                "evaluation":
                    final_evaluation,

                "round":
                    current_round
            }

        next_question = await asyncio.to_thread(
            agent.generate_professional_question
        )

        if next_question:

            session["phase"] = "professional"

            session["current_question"] = (
                next_question
            )

            return {

                "success": True,

                "finished": False,

                "phase":
                    "professional",

                "action":
                    "next_professional",

                "question":
                    next_question,

                "round":
                    current_round + 1
            }

        final_evaluation = await generate_session_evaluation(
            session_id
        )

        mark_interview_finished(session)
        
        return {

            "success": True,

            "finished": True,

            "phase": "finished",

            "action": "finish",

            "question": "",

            "professional_analysis":
                professional_analysis,

            "evaluation":
                final_evaluation,

            "round":
                current_round
        }

    raise HTTPException(
        status_code=400,
        detail=f"未知的面试阶段：{phase}"
    )


@app.post("/answer-interview")
async def answer_interview(
    request: AnswerInterviewRequest
):

    answer = request.answer.strip()

    if not answer:

        raise HTTPException(
            status_code=400,
            detail="请输入您的回答"
        )

    return await process_answer(
        request.session_id,
        answer
    )


# ============================================================
# 13. 实时语音 WebSocket
# ============================================================

@app.websocket(
    "/ws/interview/{session_id}"
)
async def interview_websocket(
    websocket: WebSocket,
    session_id: str
):

    await websocket.accept()

    print()
    print("=" * 60)
    print(
        "[WS] 浏览器实时语音连接：",
        session_id
    )
    print("=" * 60)

    # ========================================================
    # Session检查
    # ========================================================

    if session_id not in INTERVIEW_SESSIONS:

        await websocket.send_json({
            "type": "error",
            "message": "面试会话不存在"
        })

        await websocket.close()

        return

    session = INTERVIEW_SESSIONS[
        session_id
    ]

    session["websocket"] = websocket

    loop = asyncio.get_running_loop()

    session["loop"] = loop

    # ========================================================
    # 队列
    # ========================================================

    sentence_queue = asyncio.Queue()

    interim_queue = asyncio.Queue()

    speech_begin_queue = asyncio.Queue()

    asr_error_queue = asyncio.Queue()

    # 前端点击“结束回答”或180秒到时后，停止ASR并向该队列发送此标记。
    # 语音停顿本身不再自动提交答案。
    END_ANSWER_SENTINEL = "__END_ANSWER__"

    # ========================================================
    # 当前ASR
    #
    # ★ 关键：
    # 这个变量不是固定一个ASR。
    #
    # 每一轮回答前创建新的ASR，
    # 回答完成以后停止。
    # ========================================================

    current_asr = None

    # ========================================================
    # ASR回调
    # ========================================================

    def on_sentence_begin(message):

        print(
            "[WS] 用户开始说话"
        )

        loop.call_soon_threadsafe(
            speech_begin_queue.put_nowait,
            True
        )

    def on_sentence_end(text):

        print(
            "[WS] ASR最终片段：",
            text
        )

        loop.call_soon_threadsafe(
            sentence_queue.put_nowait,
            text
        )

    def on_result_changed(text):

        loop.call_soon_threadsafe(
            interim_queue.put_nowait,
            text
        )

    def on_asr_error(message):

        print(
            "[WS] ASR错误：",
            message
        )

        loop.call_soon_threadsafe(
            asr_error_queue.put_nowait,
            message
        )

    def on_asr_close():

        print(
            "[WS] 当前ASR WebSocket关闭"
        )

    # ========================================================
    # 创建新ASR
    # ========================================================

    async def start_new_asr():

        nonlocal current_asr

        # ----------------------------------------------------
        # 如果旧ASR还存在，先关闭
        # ----------------------------------------------------

        if current_asr is not None:

            try:

                if current_asr.is_alive():

                    print(
                        "[ASR] 发现旧ASR仍在运行，"
                        "先关闭旧Task"
                    )

                    await asyncio.to_thread(
                        current_asr.stop
                    )

            except Exception as e:

                print(
                    "[ASR] 关闭旧ASR失败：",
                    e
                )

        # ----------------------------------------------------
        # 创建全新的ASR实例
        # ----------------------------------------------------

        new_asr = AliyunRealtimeASR(

            on_sentence_begin=
                on_sentence_begin,

            on_sentence_end=
                on_sentence_end,

            on_result_changed=
                on_result_changed,

            on_error=
                on_asr_error,

            on_close=
                on_asr_close
        )

        print()
        print("=" * 60)
        print(
            "[WS] 正在创建本轮新的ASR Task"
        )
        print("=" * 60)

        try:

            await asyncio.to_thread(
                new_asr.start
            )

        except Exception as e:

            print(
                "[WS] 新ASR启动失败：",
                e
            )

            current_asr = None

            session["asr"] = None

            return False

        current_asr = new_asr

        session["asr"] = new_asr

        print(
            "[WS] 新ASR启动成功"
        )

        print(
            "[WS] ASR Task ID：",
            new_asr.get_task_id()
        )

        return True

    # ========================================================
    # 停止当前ASR
    # ========================================================

    async def stop_current_asr():

        nonlocal current_asr

        asr_to_stop = current_asr

        current_asr = None

        session["asr"] = None

        if asr_to_stop is None:

            return

        print(
            "[WS] 正在停止本轮ASR"
        )

        try:

            await asyncio.to_thread(
                asr_to_stop.stop
            )

        except Exception as e:

            print(
                "[WS] 停止本轮ASR失败：",
                e
            )

        print(
            "[WS] 本轮ASR已经停止"
        )

    # ========================================================
    # 清空旧ASR结果
    # ========================================================

    def clear_asr_queues():

        while not sentence_queue.empty():

            try:

                sentence_queue.get_nowait()

            except asyncio.QueueEmpty:

                break

        while not interim_queue.empty():

            try:

                interim_queue.get_nowait()

            except asyncio.QueueEmpty:

                break

        while not speech_begin_queue.empty():

            try:

                speech_begin_queue.get_nowait()

            except asyncio.QueueEmpty:

                break

    # ========================================================
    # ★★★ 不在WebSocket连接时启动ASR ★★★
    #
    # 现在：
    #
    # WebSocket连接
    #       ↓
    # AI播放问题
    #       ↓
    # audio_finished
    #       ↓
    # start_new_asr()
    #       ↓
    # listening
    #
    # 这就是新的生命周期。
    # ========================================================

    session["voice_state"] = "ai_speaking"

    session["listening_enabled"] = False
    session["answer_end_requested"] = False

    await websocket.send_json({

        "type":
            "ready",

        "message":
            "实时语音通道已经连接",

        "listening":
            False,

        "voice_state":
            "ai_speaking",

        "silence_seconds":
            NORMAL_SILENCE_SECONDS
    })

    print(
        "[WS] WebSocket连接成功"
    )

    print(
        "[WS] 当前AI正在播放第一题，"
        "暂不启动ASR"
    )

    # ========================================================
    # 发送第一题
    # ========================================================

    initial_question = (
        session.get(
            "current_question"
        )
        or ""
    )

    initial_audio = (
        session.get(
            "initial_question_audio"
        )
    )

    initial_audio_type = (
        session.get(
            "initial_question_audio_type"
        )
        or "audio/mpeg"
    )

    initial_tts_error = (
        session.get(
            "initial_question_tts_error"
        )
    )

    if initial_question:

        try:

            await websocket.send_json({

                "type":
                    "question",

                "question":
                    initial_question,

                "phase":
                    session.get(
                        "phase",
                        "requirement"
                    ),

                "round":
                    1,

                "audio":
                    initial_audio,

                "audio_type":
                    initial_audio_type,

                "tts_error":
                    initial_tts_error,

                "initial":
                    True,

                "listening":
                    False,

                "voice_state":
                    "ai_speaking"
            })

            session[
                "initial_question_sent"
            ] = True

            print(
                "[WS] 第一题已发送给浏览器"
            )

            if initial_audio:

                print(
                    "[WS] 第一题TTS音频已发送，"
                    "等待浏览器播放完成"
                )

            else:

                print(
                    "[WS] 第一题没有TTS音频：",
                    initial_tts_error
                )

        except Exception as e:

            print(
                "[WS] 发送第一题失败：",
                e
            )

            try:

                await websocket.send_json({

                    "type":
                        "error",

                    "message":
                        f"第一题发送失败：{str(e)}"
                })

            except Exception:
                pass

    # ========================================================
    # 实时结果发送
    # ========================================================

    async def interim_sender():

        while True:

            text = await interim_queue.get()

            if not text:
                continue

            if (
                session.get("phase")
                == "finished"
            ):
                continue

            if session.get(
                "processing",
                False
            ):
                continue

            if session.get(
                "voice_state"
            ) != "listening":

                continue

            try:

                await websocket.send_json({

                    "type":
                        "asr_interim",

                    "text":
                        text
                })

            except Exception:

                break

    # ========================================================
    # ASR错误监听
    # ========================================================

    async def asr_error_sender():

        while True:

            message = await asr_error_queue.get()

            try:

                await websocket.send_json({

                    "type":
                        "asr_status",

                    "status":
                        "error",

                    "message":
                        str(message)
                })

            except Exception:

                break

    # ========================================================
    # 核心：
    # 收集本轮最终识别片段；只有手动结束或180秒超时标记到达时才提交
    # ========================================================

    async def sentence_processor():

        while True:

            # 等待最终识别片段，或前端发来的结束标记
            first_text = await sentence_queue.get()

            if session.get("phase") == "finished":
                continue

            if session.get("processing", False):
                continue

            if session.get("voice_state") != "listening":
                continue

            pending_sentences = []

            if first_text != END_ANSWER_SENTINEL:
                first_text = (first_text or "").strip()
                if first_text:
                    pending_sentences.append(first_text)

            # 只有收到明确的结束标记才结束本轮回答。
            # ASR SentenceEnd 只表示一个语句片段结束，不代表候选人答完。
            while first_text != END_ANSWER_SENTINEL:

                next_text = await sentence_queue.get()

                if next_text == END_ANSWER_SENTINEL:
                    first_text = END_ANSWER_SENTINEL
                    break

                next_text = (next_text or "").strip()
                if not next_text:
                    continue

                print("[WS] 收到最终识别片段：", next_text)
                pending_sentences.append(next_text)

            answer = merge_asr_sentences(pending_sentences).strip()

            # 用户可能在没有说话时结束回答。避免空答案导致面试流程卡住。
            if not answer:
                answer = "候选人未提供可识别的语音回答。"

            if session.get("phase") == "finished":
                continue

            if session.get("processing", False):
                continue

            if session.get("voice_state") != "listening":
                continue

            # =================================================
            # 正式进入AI处理
            # =================================================

            session["processing"] = True

            session["voice_state"] = "processing"

            session["listening_enabled"] = False

            # =================================================
            # ★★★ 关键修改 ★★★
            #
            # 当前回答已经完成。
            #
            # 立即停止这一轮ASR。
            #
            # 下一轮绝不继续复用这个ASR。
            # =================================================

            await stop_current_asr()

            try:

                print()
                print("=" * 60)

                print(
                    "[WS] 候选人完整回答：",
                    answer
                )

                print(
                    "[WS] 当前轮次：",
                    session.get("round", 0) + 1,
                    "/",
                    MAX_INTERVIEW_ROUNDS
                )

                print(
                    "[WS] 本轮ASR已经停止，"
                    "准备交给Agent处理"
                )

                print("=" * 60)

                # =================================================
                # 告诉前端停止监听
                # =================================================

                try:

                    await websocket.send_json({

                        "type":
                            "listening",

                        "enabled":
                            False,

                        "listening":
                            False,

                        "voice_state":
                            "processing"
                    })

                    await websocket.send_json({

                        "type":
                            "user_text",

                        "text":
                            answer
                    })

                    await websocket.send_json({

                        "type":
                            "thinking",

                        "message":
                            "AI正在分析您的回答……"
                    })

                except Exception:
                    pass

                # =================================================
                # Agent处理
                # =================================================

                result = await process_answer(
                    session_id,
                    answer
                )

                # =================================================
                # 面试结束
                # =================================================

                if result.get(
                    "finished"
                ):

                    session["voice_state"] = "finished"

                    session["listening_enabled"] = False

                    try:

                        await websocket.send_json({

                            "type":
                                "finished",

                            "round":
                                result.get(
                                    "round"
                                ),

                            "evaluation":
                                result.get(
                                    "evaluation"
                                ),

                            "listening":
                                False,

                            "voice_state":
                                "finished"
                        })

                    except Exception:
                        pass

                    continue

                # =================================================
                # 下一题
                # =================================================

                question = (
                    result.get(
                        "question",
                        ""
                    )
                    or ""
                ).strip()

                phase = (
                    result.get(
                        "phase",
                        "requirement"
                    )
                )

                current_round = (
                    result.get(
                        "round",
                        session["round"] + 1
                    )
                )

                session[
                    "current_question"
                ] = question

                # =================================================
                # AI开始说下一题
                # =================================================

                session["voice_state"] = "ai_speaking"

                session["listening_enabled"] = False

                # =================================================
                # TTS
                # =================================================

                print()
                print(
                    "[WS] 正在生成下一题TTS：",
                    question
                )

                tts_result = await generate_tts_audio(
                    question
                )

                print(
                    "[WS] 下一题TTS生成完成"
                )

                # =================================================
                # 发送下一题
                #
                # ★ 这里绝对不启动ASR
                #
                # 必须等浏览器：
                #
                # audio_finished
                #
                # 然后才创建下一轮ASR。
                # =================================================

                await websocket.send_json({

                    "type":
                        "question",

                    "question":
                        question,

                    "phase":
                        phase,

                    "round":
                        current_round,

                    "audio":
                        tts_result["audio"],

                    "audio_type":
                        tts_result["audio_type"],

                    "tts_error":
                        tts_result["error"],

                    "initial":
                        False,

                    "listening":
                        False,

                    "voice_state":
                        "ai_speaking"
                })

                print(
                    "[WS] 下一题已发送，"
                    "等待浏览器播放完成"
                )

            except Exception as e:

                print(
                    "[WS] 面试处理异常：",
                    e
                )

                try:

                    await websocket.send_json({

                        "type":
                            "error",

                        "message":
                            str(e)
                    })

                except Exception:
                    pass

            finally:

                session["processing"] = False

    # ========================================================
    # 创建后台任务
    # ========================================================

    processor_task = asyncio.create_task(
        sentence_processor()
    )

    interim_task = asyncio.create_task(
        interim_sender()
    )

    asr_error_task = asyncio.create_task(
        asr_error_sender()
    )

    # ========================================================
    # 接收浏览器数据
    # ========================================================

    try:

        while True:

            data = await websocket.receive()

            # =================================================
            # 浏览器断开
            # =================================================

            if (
                data.get("type")
                == "websocket.disconnect"
            ):

                break

            # =================================================
            # PCM音频
            # =================================================

            audio = data.get(
                "bytes"
            )

            if audio:

                voice_state = session.get(
                    "voice_state"
                )

                # =================================================
                # ★ 只有 listening 才发送PCM
                # =================================================

                if voice_state == "listening":

                    active_asr = session.get(
                        "asr"
                    )

                    if active_asr is not None:

                        try:

                            if active_asr.is_alive():

                                active_asr.send_audio(
                                    audio
                                )

                        except Exception as e:

                            print(
                                "[ASR] 发送音频失败：",
                                e
                            )

            # =================================================
            # JSON消息
            # =================================================

            text_data = data.get(
                "text"
            )

            if not text_data:
                continue

            if text_data == "stop":

                break

            try:

                control = json.loads(
                    text_data
                )

            except Exception:

                control = None

            if not isinstance(
                control,
                dict
            ):

                continue

            message_type = (
                control.get(
                    "type"
                )
            )

            # =================================================
            # ★★★ AI语音播放完成 ★★★
            #
            # 这是整个生命周期最关键的位置。
            #
            # 浏览器：
            #
            # AI播放完成
            #      ↓
            # audio_finished
            #
            # 后端：
            #
            # 停止旧ASR
            #      ↓
            # 创建全新ASR
            #      ↓
            # ASR启动成功
            #      ↓
            # listening=true
            # =================================================

            if message_type == "end_answer":

                # 同一轮只允许结束一次，防止连点或超时与手动结束同时触发。
                if (
                    session.get("phase") != "finished"
                    and session.get("voice_state") == "listening"
                    and not session.get("answer_end_requested", False)
                ):

                    session["answer_end_requested"] = True
                    session["listening_enabled"] = False

                    print("[WS] 收到结束回答请求：", control.get("reason", "manual"))

                    try:
                        await websocket.send_json({
                            "type": "listening",
                            "enabled": False,
                            "listening": False,
                            "voice_state": "ending_answer"
                        })
                    except Exception:
                        pass

                    # 先停止当前 ASR，让 SDK 尽可能回传最后的 SentenceEnd。
                    await stop_current_asr()

                    # 让 stop() 期间排入事件循环的最终识别回调先入队，再放结束标记。
                    await asyncio.sleep(0.15)
                    sentence_queue.put_nowait(END_ANSWER_SENTINEL)

                continue

            if message_type in [
                "audio_finished",
                "ai_audio_done"
            ]:

                if (
                    session.get(
                        "phase"
                    )
                    != "finished"
                ):

                    print()
                    print("=" * 60)
                    print(
                        "[WS] 收到前端："
                        "AI语音播放完成"
                    )
                    print(
                        "[WS] 准备启动本轮全新的ASR"
                    )
                    print("=" * 60)

                    # --------------------------------------------
                    # 如果有旧ASR，先关闭
                    # --------------------------------------------

                    await stop_current_asr()

                    # --------------------------------------------
                    # 清理上一轮残留结果
                    # --------------------------------------------

                    clear_asr_queues()

                    # --------------------------------------------
                    # 状态先设置为准备监听
                    # --------------------------------------------

                    session[
                        "voice_state"
                    ] = "starting_asr"

                    session[
                        "listening_enabled"
                    ] = False

                    session["answer_end_requested"] = False

                    session[
                        "processing"
                    ] = False

                    # --------------------------------------------
                    # ★ 创建新的ASR Task
                    # --------------------------------------------

                    asr_started = (
                        await start_new_asr()
                    )

                    if not asr_started:

                        session[
                            "voice_state"
                        ] = "ai_speaking"

                        session[
                            "listening_enabled"
                        ] = False

                        try:

                            await websocket.send_json({

                                "type":
                                    "error",

                                "message":
                                    "实时语音识别启动失败，"
                                    "请检查阿里云ASR配置"
                            })

                        except Exception:
                            pass

                        continue

                    # --------------------------------------------
                    # ASR启动成功
                    # --------------------------------------------

                    session[
                        "voice_state"
                    ] = "listening"

                    session[
                        "listening_enabled"
                    ] = True

                    session[
                        "processing"
                    ] = False

                    await websocket.send_json({

                        "type":
                            "listening",

                        "enabled":
                            True,

                        "listening":
                            True,

                        "voice_state":
                            "listening",

                        "message":
                            "AI提问结束，现在可以回答了"
                    })

                    print(
                        "[WS] 新ASR启动完成"
                    )

                    print(
                        "[WS] AI讲话结束，"
                        "开始监听候选人"
                    )

            # =================================================
            # 浏览器主动开始监听
            #
            # 保留兼容。
            #
            # 但是这里也必须创建新的ASR，
            # 不能直接把旧ASR拿来继续用。
            # =================================================

            elif message_type == "start_listening":

                if (
                    session.get(
                        "phase"
                    )
                    != "finished"
                ):

                    if session.get(
                        "voice_state"
                    ) not in [
                        "ai_speaking",
                        "listening"
                    ]:

                        continue

                    # ------------------------------------------------
                    # 如果已经在监听，不重复创建ASR
                    # ------------------------------------------------

                    if (
                        session.get(
                            "voice_state"
                        )
                        == "listening"
                        and session.get(
                            "asr"
                        ) is not None
                        and session["asr"].is_alive()
                    ):

                        continue

                    print(
                        "[WS] 浏览器请求开始监听，"
                        "创建新的ASR"
                    )

                    clear_asr_queues()

                    session[
                        "voice_state"
                    ] = "starting_asr"

                    session[
                        "listening_enabled"
                    ] = False

                    session["answer_end_requested"] = False

                    asr_started = (
                        await start_new_asr()
                    )

                    if asr_started:

                        session[
                            "voice_state"
                        ] = "listening"

                        session[
                            "listening_enabled"
                        ] = True

                        await websocket.send_json({

                            "type":
                                "listening",

                            "enabled":
                                True,

                            "listening":
                                True,

                            "voice_state":
                                "listening"
                        })

                        print(
                            "[WS] 浏览器请求监听成功"
                        )

            # =================================================
            # 浏览器停止监听
            # =================================================

            elif message_type == "stop_listening":

                session[
                    "voice_state"
                ] = "processing"

                session[
                    "listening_enabled"
                ] = False

                await stop_current_asr()

                print(
                    "[WS] 浏览器请求停止监听"
                )

    except WebSocketDisconnect:

        print(
            "[WS] 浏览器断开连接"
        )

    except Exception as e:

        print(
            "[WS] WebSocket异常：",
            e
        )

    finally:

        # =====================================================
        # 停止后台任务
        # =====================================================

        processor_task.cancel()

        interim_task.cancel()

        asr_error_task.cancel()

        try:

            await processor_task

        except asyncio.CancelledError:
            pass

        except Exception:
            pass

        try:

            await interim_task

        except asyncio.CancelledError:
            pass

        except Exception:
            pass

        try:

            await asr_error_task

        except asyncio.CancelledError:
            pass

        except Exception:
            pass

        # =====================================================
        # ★ 彻底关闭当前ASR
        # =====================================================

        try:

            await stop_current_asr()

        except Exception:
            pass

        # =====================================================
        # 清理Session连接
        # =====================================================

        session["asr"] = None

        session["websocket"] = None

        session["loop"] = None

        session["listening_enabled"] = False

        print(
            "[WS] 实时语音面试结束"
        )



# ============================================================
# add 实时视频 websocket
# ============================================================

@app.websocket("/ws/vision/{session_id}")
async def websocket_vision(
    websocket: WebSocket,
    session_id: str
):
    """
    摄像头视觉 WebSocket。

    注意：

    这个 WebSocket 与实时语音面试完全独立。

    语音：
        /ws/interview/{session_id}

    视觉：
        /ws/vision/{session_id}
    """

    await websocket.accept()

    print(
        f"[VISION] 摄像头连接成功: "
        f"session={session_id}"
    )

    # -----------------------------------------
    # 当前是否正在处理一帧
    # -----------------------------------------
    #
    # 如果上一帧还没处理完，
    # 新来的帧直接丢弃。
    #
    # 防止轻薄本因为视频帧堆积越来越卡。
    #

    processing = False

    # 统计信息

    frame_count = 0

    processed_count = 0

    dropped_count = 0

    try:

        while True:

            data = await websocket.receive()

            # =====================================
            # 浏览器发送 JPEG 二进制
            # =====================================

            if "bytes" in data:

                image_bytes = data["bytes"]

                frame_count += 1

                # ---------------------------------
                # 如果上一帧还在处理
                # 直接丢掉当前帧
                # ---------------------------------

                if processing:

                    dropped_count += 1

                    continue

                processing = True

                try:

                    # -----------------------------
                    # 调用 VisionWorker
                    # -----------------------------

                    result = await vision_worker.process(
                        image_bytes
                    )

                    processed_count += 1
                    
                    
                    # 新增：将视觉结果交给当前面试会话的评估器
                    # 原有的前端推送逻辑不变

                    session = INTERVIEW_SESSIONS.get(session_id)

                    if session is not None:
                        evaluator = session.get("evaluator")

                        if evaluator is not None:
                            evaluator.add_vision_message({
                                "type": "vision_result",
                                "frame_count": frame_count,
                                "processed_count": processed_count,
                                "dropped_count": dropped_count,
                                **result
                            })


                    # -----------------------------
                    # 把检测结果返回浏览器
                    # -----------------------------

                    await websocket.send_json({

                        "type": "vision_result",

                        "frame_count":
                            frame_count,

                        "processed_count":
                            processed_count,

                        "dropped_count":
                            dropped_count,

                        **result,
                    })

                except Exception as e:

                    print(
                        f"[VISION] 检测失败: {e}"
                    )

                    try:

                        await websocket.send_json({

                            "type":
                                "vision_error",

                            "message":
                                str(e),
                        })

                    except Exception:

                        pass

                finally:

                    processing = False

            # =====================================
            # 浏览器发送文本控制消息
            # =====================================

            elif "text" in data:

                message = data["text"]

                if message == "stop":

                    print(
                        f"[VISION] 收到停止信号: "
                        f"{session_id}"
                    )

                    break

    except WebSocketDisconnect:

        print(
            f"[VISION] 摄像头连接断开: "
            f"{session_id}"
        )

    except Exception as e:

        print(
            f"[VISION] WebSocket 异常: "
            f"{session_id}, {e}"
        )

    finally:

        print(
            f"[VISION] 摄像头连接结束: "
            f"{session_id} | "
            f"总帧数={frame_count} | "
            f"处理={processed_count} | "
            f"丢弃={dropped_count}"
        )

# ============================================================
# 14. 手动结束
# ============================================================

class FinishInterviewRequest(BaseModel):

    session_id: str


@app.post("/finish-interview")
async def finish_interview(
    request: FinishInterviewRequest
):

    session_id = request.session_id

    if session_id not in INTERVIEW_SESSIONS:

        raise HTTPException(
            status_code=404,
            detail="面试会话不存在"
        )

    session = INTERVIEW_SESSIONS[
        session_id
    ]

    agent = session["agent"]

    try:

        # ----------------------------------------------------
        # 手动结束前关闭当前ASR
        # ----------------------------------------------------

        asr = session.get(
            "asr"
        )

        if asr:

            try:

                await asyncio.to_thread(
                    asr.stop
                )

            except Exception:
                pass

            session["asr"] = None

        # ----------------------------------------------------
        # 生成评价
        # ----------------------------------------------------

        
        final_evaluation = await generate_session_evaluation(
            session_id
        )

        mark_interview_finished(session)


        return {

            "success": True,

            "finished": True,

            "evaluation":
                final_evaluation
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"生成面试评价失败：{str(e)}"
        )


# ============================================================
# 新增：查询面试最终评价
# ============================================================

@app.get("/interview-result/{session_id}")
async def get_interview_result(session_id: str):

    session = INTERVIEW_SESSIONS.get(session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="面试会话不存在，或已被清理"
        )

    # 面试尚未结束，不提前生成最终评价
    if session.get("phase") != "finished":
        return {
            "success": True,
            "finished": False,
            "message": "面试尚未结束，暂时没有最终评估结果"
        }

    evaluation = session.get("final_evaluation")

    if evaluation is None:
        evaluation = await generate_session_evaluation(session_id)

    return {
        "success": True,
        "finished": True,
        "session_id": session_id,
        "job_name": session.get("job_name"),
        "evaluation": evaluation
    }




# ============================================================
# 15. 清理
# ============================================================

class ClearInterviewRequest(BaseModel):

    session_id: str


@app.post("/clear-interview")
async def clear_interview(
    request: ClearInterviewRequest
):

    session_id = request.session_id

    session = INTERVIEW_SESSIONS.pop(
        session_id,
        None
    )

    if session:

        asr = session.get(
            "asr"
        )

        if asr:

            try:

                await asyncio.to_thread(
                    asr.stop
                )

            except Exception:
                pass

        agent = session.get(
            "agent"
        )

        if agent:

            try:

                agent.close()

            except Exception:
                pass

    return {

        "success": True,

        "message":
            "面试会话已清理"
    }
