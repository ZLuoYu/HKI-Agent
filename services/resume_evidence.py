"""Build a provenance-preserving evidence record from parsed resume data.

Resume fields are claims extracted from a candidate supplied source. They are
not treated as independently verified facts.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any


EVIDENCE_SCHEMA_VERSION = "1.0"

_FIELD_DEFINITIONS = (
    ("name", "identity_claim", "姓名", True),
    ("age", "identity_claim", "年龄", True),
    ("gender", "identity_claim", "性别", True),
    ("phone", "contact_claim", "联系电话", True),
    ("email", "contact_claim", "电子邮箱", True),
    ("address", "location_claim", "家庭住址", True),
    ("hometown", "location_claim", "籍贯", True),
    ("work_years", "experience_claim", "工作年限", False),
    ("education", "education_claim", "学历", False),
    ("expected_salary", "price_claim", "薪资或价格", False),
    ("service_roles", "role_claim", "求职岗位", False),
    ("work_experience", "experience_claim", "工作经历", False),
    ("skills", "skill_claim", "技能", False),
    ("certificates", "certificate_claim", "证书", False),
    ("external_links", "link_claim", "外部链接", False),
)


def _values(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if item is not None and str(item).strip()]
    if isinstance(value, dict):
        return [str(value).strip()]
    return [str(value).strip()]


def _source_locator(text: str, value: str) -> dict[str, Any]:
    """Return a conservative line/page locator without copying personal lines."""
    if not text or not value:
        return {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        if value.casefold() in line.casefold():
            locator: dict[str, Any] = {"line": line_number}
            markers = re.findall(r"\[第\s*(\d+)\s*(页|张图)\]", "\n".join(text.splitlines()[:line_number]))
            if markers:
                number, unit = markers[-1]
                locator["page" if unit == "页" else "image"] = int(number)
            return locator
    return {}


def build_resume_evidence_items(
    parsed_data: dict[str, Any] | None,
    *,
    parsed_text: str = "",
    file_name: str = "",
) -> list[dict[str, Any]]:
    """Normalize parsed resume fields into auditable, unverified claims."""
    parsed_data = parsed_data if isinstance(parsed_data, dict) else {}
    source_raw = parsed_data.get("source")
    source_meta = source_raw if isinstance(source_raw, dict) else {}
    source_type = (
        source_meta.get("extraction_method")
        or (source_raw if isinstance(source_raw, str) else None)
        or parsed_data.get("source_type")
        or "resume_parser"
    )
    source_name = (
        source_meta.get("file_name")
        or parsed_data.get("file_name")
        or file_name
        or "unknown"
    )
    source_url = parsed_data.get("source_url") or parsed_data.get("url")

    items: list[dict[str, Any]] = []
    for field, evidence_type, label, sensitive in _FIELD_DEFINITIONS:
        for index, value in enumerate(_values(parsed_data.get(field))):
            digest_source = f"{source_name}|{field}|{index}|{value}"
            evidence_id = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:24]
            item: dict[str, Any] = {
                "evidence_id": evidence_id,
                "schema_version": EVIDENCE_SCHEMA_VERSION,
                "evidence_type": evidence_type,
                "field": field,
                "label": label,
                "value": value,
                "source": {
                    "source_type": source_type,
                    "file_name": source_name,
                    "url": source_url,
                    "locator": _source_locator(parsed_text, value),
                },
                "extraction": {
                    "method": source_meta.get("extraction_method") or source_type,
                    "confidence": None,
                },
                "verification": {
                    "status": "not_independently_verified",
                    "note": "来自候选人提供的简历或手工填写；需按岗位要求另行核验。",
                },
            }
            # Avoid duplicating addresses, contact details, or identity details
            # into excerpts. The source file and parsed field remain traceable.
            if not sensitive:
                item["source_excerpt"] = value[:240]
            items.append(item)
    return items

