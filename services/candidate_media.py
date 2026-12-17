"""候选人作品图片归档、分类与数据库关联服务。

环境变量（可选，用于多模态分类）：
  VISION_API_BASE_URL=https://api.example.com/v1
  VISION_API_KEY=...
  VISION_MODEL=vision-model-name

若未配置模型，图片仍会保存，classification_status 标记为 pending_config。
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.mysql import JSON as MYSQL_JSON
from sqlalchemy.orm import Session

from database.connection import Base, SessionLocal

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEDIA_ROOT = PROJECT_ROOT / "data" / "candidate_media"
MEDIA_ROOT.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_EMBEDDED_IMAGES_PER_RESUME = 300

MEDIA_TYPES = {
    "resume_image", "meal_photo", "infant_care", "certificate",
    "work_sample", "other"
}


class CandidateMedia(Base):
    """候选人图片元数据；图片二进制文件保存在文件系统，不写入 MySQL。"""
    __tablename__ = "candidate_media"

    id = Column(Integer, primary_key=True, autoincrement=True)
    candidate_id = Column(Integer, ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True)
    resume_id = Column(Integer, ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True, index=True)
    original_filename = Column(String(255), nullable=False)
    stored_filename = Column(String(255), nullable=False)
    file_path = Column(String(1000), nullable=False)
    mime_type = Column(String(100), nullable=False)
    media_type = Column(String(40), nullable=False, default="other")
    source_type = Column(String(40), nullable=False, default="additional_upload")
    consent_confirmed = Column(Integer, nullable=False, default=0)
    classification_status = Column(String(40), nullable=False, default="pending")
    analysis_result = Column(MYSQL_JSON, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)


def _guess_mime(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _extract_json_from_model_content(content: str) -> dict[str, Any]:
    content = (content or "").strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I)
    try:
        value = json.loads(content)
        return value if isinstance(value, dict) else {"description": content}
    except Exception:
        return {"description": content, "parse_warning": "模型未返回合法 JSON"}


def classify_image_with_vlm(image_path: Path) -> tuple[Optional[dict[str, Any]], str]:
    """调用 OpenAI-compatible 视觉语言模型；没有配置时不阻断图片归档。"""
    api_key = os.getenv("VISION_API_KEY", "").strip()
    base_url = os.getenv("VISION_API_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("VISION_MODEL", "").strip()
    if not (api_key and base_url and model):
        return None, "pending_config"

    mime = _guess_mime(image_path)
    if not mime.startswith("image/"):
        return {"category": "other", "description": "文件不是可识别的图片格式"}, "completed"
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = """你是家政候选人作品图片归档助手。只描述图像中可观察到的内容，不推断人物身份、年龄、健康状况、亲子关系或候选人真实能力。请返回 JSON：
{
  "category": "meal_photo|infant_care|certificate|resume_image|work_sample|other",
  "description": "简短客观描述",
  "visible_items": ["可见物体或场景线索"],
  "certificate_title": "清晰可读时填写证书名称，否则为 null",
  "issuing_organization": "清晰可读时填写发证机构，否则为 null",
  "validity_text": "清晰可读时填写有效期文字，否则为 null",
  "certificate_text": ["仅抄录清晰可读且与证书名称、发证机构或有效期有关的文字"],
  "uncertainties": ["无法仅凭图片确定的内容"],
  "contains_child_or_person": true,
  "privacy_review_recommended": true
}
分类参考：餐食/菜品归 meal_photo；婴儿护理场景归 infant_care；证书或证件归 certificate；简历截图归 resume_image；其他工作成果归 work_sample。遇到证书时，只抄录清晰可读的证书名称、发证机构和有效期；不可读时填 null，不要猜测。不要抄录身份证号、住址等无关个人信息。图片不能证明证书真实、有效或属于候选人，也不能证明候选人亲自制作或操作、食品安全或护理操作正确。不要输出招聘评分。"""
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
        ]}],
    }
    try:
        with httpx.Client(timeout=45.0) as client:
            response = client.post(endpoint, headers={"Authorization": f"Bearer {api_key}"}, json=payload)
            response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        result = _extract_json_from_model_content(str(content))
        category = result.get("category")
        if category not in MEDIA_TYPES:
            result["category"] = "other"
        result["model"] = model
        return result, "completed"
    except Exception as exc:
        # 模型失败不应导致候选人上传图片失败。
        return {"error": str(exc)[:500], "category": "other"}, "failed"


def save_media_record(
    db: Session,
    *,
    candidate_id: int,
    resume_id: Optional[int],
    source_path: Path,
    original_filename: str,
    media_type: str = "other",
    source_type: str = "additional_upload",
    consent_confirmed: bool = False,
    classify: bool = False,
) -> dict[str, Any]:
    """快速归档图片并写入元数据。默认不在上传请求中同步调用视觉模型。

    classify=True 仅用于兼容旧调用；新流程应保存后将 media_id 交给
    classify_media_record，在后台完成视觉分析。
    """
    source_path = Path(source_path)
    suffix = source_path.suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"不支持的图片格式：{suffix}")
    if not source_path.is_file():
        raise FileNotFoundError(f"图片文件不存在：{source_path}")
    if source_path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError(f"单张图片不能超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MB")

    candidate_dir = MEDIA_ROOT / str(candidate_id)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{uuid.uuid4().hex}{suffix}"
    destination = candidate_dir / stored_filename
    destination.write_bytes(source_path.read_bytes())

    analysis_result = None
    status = "pending" if classify else "pending"
    if classify:
        # 兼容旧接口，但新接口不应使用该同步路径。
        analysis_result, status = classify_image_with_vlm(destination)
        if analysis_result and analysis_result.get("category") in MEDIA_TYPES:
            if media_type in ("other", "resume_image"):
                media_type = analysis_result["category"]

    row = CandidateMedia(
        candidate_id=candidate_id,
        resume_id=resume_id,
        original_filename=Path(original_filename).name[:255] or stored_filename,
        stored_filename=stored_filename,
        file_path=str(destination.resolve()),
        mime_type=_guess_mime(destination),
        media_type=media_type if media_type in MEDIA_TYPES else "other",
        source_type=source_type[:40],
        consent_confirmed=1 if consent_confirmed else 0,
        classification_status=status,
        analysis_result=analysis_result,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return serialize_media(row)


def classify_media_record(media_id: int) -> dict[str, Any] | None:
    """后台分析单张已归档图片，并更新 candidate_media 的状态和 JSON 结果。"""
    db = SessionLocal()
    try:
        row = db.query(CandidateMedia).filter(CandidateMedia.id == media_id).first()
        if row is None:
            print(f"[CandidateMedia] 找不到待分析记录：id={media_id}")
            return None
        if row.classification_status == "completed":
            return serialize_media(row)
        row.classification_status = "processing"
        db.commit()
        image_path = Path(row.file_path)
        if not image_path.is_file():
            row.classification_status = "failed"
            row.analysis_result = {"category": "other", "error": "图片文件不存在，无法分析"}
            db.commit()
            return serialize_media(row)

        result, status = classify_image_with_vlm(image_path)
        row.analysis_result = result
        row.classification_status = status
        if result and result.get("category") in MEDIA_TYPES and row.media_type in ("other", "resume_image"):
            row.media_type = result["category"]
        db.commit()
        db.refresh(row)
        print(f"[CandidateMedia] 视觉分析完成：id={media_id}, status={status}")
        return serialize_media(row)
    except Exception as exc:
        db.rollback()
        try:
            row = db.query(CandidateMedia).filter(CandidateMedia.id == media_id).first()
            if row is not None:
                row.classification_status = "failed"
                row.analysis_result = {"category": "other", "error": str(exc)[:500]}
                db.commit()
        except Exception:
            db.rollback()
        print(f"[CandidateMedia] 后台视觉分析失败 id={media_id}: {exc}")
        return None
    finally:
        db.close()


def serialize_media(row: CandidateMedia) -> dict[str, Any]:
    return {
        "id": row.id,
        "candidate_id": row.candidate_id,
        "resume_id": row.resume_id,
        "original_filename": row.original_filename,
        "file_path": row.file_path,
        "mime_type": row.mime_type,
        "media_type": row.media_type,
        "source_type": row.source_type,
        "consent_confirmed": bool(row.consent_confirmed),
        "classification_status": row.classification_status,
        "analysis_result": row.analysis_result,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
