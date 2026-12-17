
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from pypdf import PdfReader
from docx import Document


# 支持的简历文件扩展名（统一使用小写并包含前导点）
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
}
DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".pptx"}
SUPPORTED_EXTENSIONS = DOCUMENT_EXTENSIONS | IMAGE_EXTENSIONS

from io import BytesIO

import numpy as np
from PIL import Image

_OCR_ENGINE = None


def _get_ocr_engine():
    """延迟初始化 OCR 引擎，避免每次识别都重新加载模型。"""
    global _OCR_ENGINE

    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError(
                "缺少 RapidOCR，请运行："
                "python -m pip install rapidocr-onnxruntime"
            ) from exc

        _OCR_ENGINE = RapidOCR()

    return _OCR_ENGINE


def _optional_ocr(image) -> str:
    """优先使用 RapidOCR；不可用时尝试 pytesseract，失败则返回空字符串。"""
    if isinstance(image, Image.Image):
        pil_image = image.convert("RGB")
        image_array = np.asarray(pil_image)
    else:
        image_array = np.asarray(image)
        pil_image = Image.fromarray(image_array)

    try:
        engine = _get_ocr_engine()
        result, _ = engine(image_array)
        if result:
            lines = [
                str(item[1]).strip()
                for item in result
                if len(item) >= 2 and item[1]
            ]
            text = "\n".join(line for line in lines if line)
            if text.strip():
                return text.strip()
    except Exception as exc:
        print(f"[ResumeParser] RapidOCR 不可用，尝试备用 OCR：{exc}")

    try:
        import pytesseract
        try:
            return (pytesseract.image_to_string(
                pil_image, lang="chi_sim+eng"
            ) or "").strip()
        except Exception:
            return (pytesseract.image_to_string(
                pil_image, lang="eng"
            ) or "").strip()
    except Exception:
        return ""


def _ocr_dependency_message() -> str:
    return (
        "当前环境无法完成图片文字识别。"
        "如需 OCR，请安装 Pillow、pytesseract，"
        "并配置本机 Tesseract OCR 引擎及相应语言包。"
    )


# ============================================================
# 文本清洗与 URL 提取
# ============================================================

def _clean_text(value: Any) -> str:
    """统一换行和空白，不删除有意义的中文内容。"""
    if value is None:
        return ""

    text = str(value)
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _unique_strings(values: List[str]) -> List[str]:
    """去重并保持原始顺序。"""
    result = []
    seen = set()

    for value in values:
        value = _clean_text(value)

        if not value:
            continue

        key = value.lower()

        if key not in seen:
            seen.add(key)
            result.append(value)

    return result


def _extract_urls(text: str) -> List[str]:
    """
    提取文本中明确出现的 HTTP/HTTPS 链接。

    不主动访问链接，也不声称链接内容已验证。
    """
    if not text:
        return []

    pattern = re.compile(
        r"https?://[^\s<>\"'，。；;）)】\]]+",
        re.IGNORECASE,
    )

    urls = []

    for match in pattern.findall(text):
        url = match.rstrip(".,!?，。；;：:")
        parsed = urlparse(url)

        if parsed.scheme in {"http", "https"} and parsed.netloc:
            urls.append(url)

    return _unique_strings(urls)


# ============================================================
# PDF 解析
# ============================================================

def extract_from_pdf(file_path: str) -> str:
    """
    提取 PDF 文字层，并对页面图像进行 OCR。
    文字层和 OCR 结果会合并，尽量减少重复内容。
    """
    import fitz  # PyMuPDF

    document = fitz.open(file_path)
    all_pages = []

    try:
        for page_index, page in enumerate(document):
            native_text = (page.get_text("text") or "").strip()
            ocr_text = ""

            # 有内嵌图片，或者原生文字很少时，尝试 OCR 整页。
            has_images = bool(page.get_images(full=True))

            if has_images or len(native_text) < 80:
                try:
                    # 2 倍缩放，提高较小文字的识别效果。
                    pix = page.get_pixmap(
                        matrix=fitz.Matrix(2, 2),
                        alpha=False,
                    )

                    image_array = np.frombuffer(
                        pix.samples,
                        dtype=np.uint8,
                    ).reshape(pix.height, pix.width, pix.n)

                    ocr_text = _optional_ocr(image_array)

                except Exception as exc:
                    # OCR 失败不丢弃已经提取到的 PDF 原生文字。
                    print(
                        f"[ResumeParser] PDF 第 {page_index + 1} 页 "
                        f"OCR 失败：{exc}"
                    )

            # 优先保留原生文本，再补充 OCR 中未出现的行。
            native_lines = [
                line.strip()
                for line in native_text.splitlines()
                if line.strip()
            ]

            normalized_native = {
                re.sub(r"\s+", "", line).lower()
                for line in native_lines
            }

            merged_lines = list(native_lines)

            for line in ocr_text.splitlines():
                line = line.strip()

                if not line:
                    continue

                normalized = re.sub(r"\s+", "", line).lower()

                if normalized in normalized_native:
                    continue

                # 避免将已包含在原生文字行中的 OCR 内容重复添加。
                if any(
                    normalized in existing
                    for existing in normalized_native
                    if len(normalized) >= 8
                ):
                    continue

                merged_lines.append(line)

            page_text = "\n".join(merged_lines).strip()

            if page_text:
                all_pages.append(
                    f"[第 {page_index + 1} 页]\n{page_text}"
                )

    finally:
        document.close()

    return "\n\n".join(all_pages).strip()


# ============================================================
# DOCX 解析
# ============================================================

def _extract_docx_hyperlinks(document) -> List[str]:
    """读取 DOCX 正文中的超链接关系。"""
    urls = []

    try:
        for relationship in document.part.rels.values():
            if (
                getattr(relationship, "reltype", "").endswith("/hyperlink")
                and getattr(relationship, "target_ref", None)
            ):
                target = relationship.target_ref

                if target.startswith(("http://", "https://")):
                    urls.append(target)
    except Exception:
        pass

    return _unique_strings(urls)


def extract_from_docx(file_path: str) -> str:
    """提取 DOCX 正文、表格，以及图片 OCR 可识别的文字。"""
    document = Document(file_path)
    text_parts = []

    # 正文段落
    for paragraph in document.paragraphs:
        paragraph_text = _clean_text(paragraph.text)

        if paragraph_text:
            text_parts.append(paragraph_text)

    # 表格
    for table in document.tables:
        for row in table.rows:
            cells = [
                _clean_text(cell.text).replace("\n", " ")
                for cell in row.cells
            ]

            row_text = " | ".join(value for value in cells if value)

            if row_text:
                text_parts.append(row_text)

    # 尝试识别 DOCX 内嵌图片中的文字。
    # 证书照片、作品图片等仍应另行保留原始文件进行人工检查。
    try:
        from PIL import Image
        from io import BytesIO

        for relationship in document.part.rels.values():
            if not getattr(relationship, "reltype", "").endswith("/image"):
                continue

            image_part = relationship.target_part
            image = Image.open(BytesIO(image_part.blob))
            image_text = _optional_ocr(image)

            if image_text:
                text_parts.append(
                    "[DOCX内嵌图片OCR]\n" + image_text
                )
    except ImportError:
        pass
    except Exception:
        # 某一张图片无法处理时，不中断正文解析。
        pass

    # 超链接目标也写入文本，便于后续统一提取。
    for url in _extract_docx_hyperlinks(document):
        text_parts.append("[DOCX超链接] " + url)

    return _clean_text("\n".join(text_parts))


# ============================================================
# PPTX 解析
# ============================================================

def extract_from_pptx(file_path: str) -> str:
    """提取 PPTX 每页的文字、超链接和可识别的图片文字。"""
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise RuntimeError(
            "解析 PPTX 需要安装 python-pptx：pip install python-pptx"
        ) from exc

    presentation = Presentation(file_path)
    text_parts = []

    for slide_number, slide in enumerate(presentation.slides, start=1):
        slide_parts = [f"[第{slide_number}页]"]

        for shape in slide.shapes:
            # 文本框和表格
            if getattr(shape, "has_text_frame", False):
                shape_text = _clean_text(shape.text)

                if shape_text:
                    slide_parts.append(shape_text)

            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    values = [
                        _clean_text(cell.text)
                        for cell in row.cells
                    ]
                    row_text = " | ".join(v for v in values if v)

                    if row_text:
                        slide_parts.append(row_text)

            # 图片 OCR
            if getattr(shape, "shape_type", None) == 13:
                try:
                    from PIL import Image
                    from io import BytesIO

                    image = Image.open(
                        BytesIO(shape.image.blob)
                    )
                    image_text = _optional_ocr(image)

                    if image_text:
                        slide_parts.append(
                            "[PPTX图片OCR] " + image_text
                        )
                except ImportError:
                    pass
                except Exception:
                    pass

            # PowerPoint 形状上可直接取得的超链接
            try:
                if getattr(shape, "has_text_frame", False):
                    for paragraph in shape.text_frame.paragraphs:
                        for run in paragraph.runs:
                            address = (
                                run.hyperlink.address
                                if run.hyperlink
                                else None
                            )

                            if address and address.startswith(
                                ("http://", "https://")
                            ):
                                slide_parts.append(
                                    "[PPTX超链接] " + address
                                )
            except Exception:
                pass

        text_parts.append("\n".join(slide_parts))

    return _clean_text("\n\n".join(text_parts))


# ============================================================
# 图片解析
# ============================================================

def extract_from_image(file_path: str) -> str:
    """读取独立图片，并尝试识别其中的文字。"""
    try:
        with Image.open(file_path) as image:
            image.load()
            return _optional_ocr(image).strip()

    except Exception as exc:
        raise RuntimeError(
            f"图片读取或 OCR 处理失败：{exc}"
        ) from exc

# ============================================================
# 统一文本提取入口
# ============================================================

def extract_resume_text(file_path: str) -> str:
    """
    根据扩展名选择解析器。

    保留原函数名，兼容现有 app.py 的调用方式。
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"简历文件不存在：{path}")

    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"暂不支持 {suffix or '无扩展名'} 格式。支持格式：{supported}"
        )

    if suffix == ".pdf":
        return extract_from_pdf(str(path))

    if suffix == ".docx":
        return extract_from_docx(str(path))

    if suffix == ".pptx":
        return extract_from_pptx(str(path))

    if suffix in IMAGE_EXTENSIONS:
        return extract_from_image(str(path))

    raise ValueError(f"暂不支持的文件格式：{suffix}")


# ============================================================
# 结构化字段提取辅助函数
# ============================================================

def _first_match(patterns: List[str], text: str) -> Optional[str]:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)

        if match:
            value = _clean_text(match.group(1))

            if value:
                return value

    return None


def _extract_name(text: str, lines: List[str]) -> Optional[str]:
    """提取姓名。优先使用明确标签，其次识别家政平台常见的“姓名+状态”首行。"""
    name = _first_match(
        [
            r"(?:候选人姓名|姓名|应聘人|求职者)\s*[:：]\s*([\u4e00-\u9fff·]{2,8})",
            r"(?:候选人姓名|姓名|应聘人|求职者)\s+([\u4e00-\u9fff·]{2,8})",
        ], text)
    if name:
        name = re.split(r"(?:电话|手机|年龄|性别|邮箱|地址|应聘岗位)", name)[0].strip()
        if 2 <= len(name) <= 8:
            return name

    skip_exact = {
        "个人简历", "工作简历", "求职简历", "简历详情", "上户中", "待上户",
        "已下户", "服务中", "空闲中", "正在服务", "可上户", "已接单",
        "基本信息", "个人信息", "身份已核实", "身份证已核实", "安全保障",
        "专业技能", "待岗", "在岗", "空闲", "已认证",
    }
    # 平台详情页通常首行类似“邱园贞待岗”，先去掉状态词，再判断姓名。
    status_suffixes = ("待岗", "在岗", "待上户", "上户中", "服务中", "空闲中", "已下户", "可上户", "已接单")
    for raw_line in lines[:8]:
        candidate = raw_line.strip(" ：:\\t ")
        for suffix in status_suffixes:
            if candidate.endswith(suffix) and len(candidate) > len(suffix):
                candidate = candidate[:-len(suffix)].strip()
                break
        candidate = re.sub(r"^(?:姓名|候选人姓名|应聘人|求职者)\s*[:：]?\s*", "", candidate)
        if not candidate or candidate in skip_exact:
            continue
        if re.search(r"\d|岁|经验|电话|手机|邮箱|学历|籍贯|民族|属相|星座", candidate):
            continue
        if re.fullmatch(r"[\u4e00-\u9fff·]{2,4}", candidate):
            return candidate
    return None


def _extract_section(text: str, headings: List[str]) -> Optional[str]:
    """提取指定标题后的内容，并在下一个常见字段标题处停止。"""
    heading_pattern = "|".join(re.escape(heading) for heading in headings)
    boundaries = (
        r"个人信息|基本信息|教育经历|教育背景|工作经历|工作经验|从业经历|"
        r"项目经历|专业技能|技能特长|个人技能|擅长技能|资格证书|证书|"
        r"薪资要求|期望薪资|自我评价|自我介绍|求职意向|应聘岗位|意向岗位|"
        r"联系方式|所在门店|安全保障|基本资料|学\s*历|民\s*族|属\s*相|"
        r"星\s*座|性\s*别|婚姻状况|语\s*言|编\s*号|住家情况|现住区域"
    )
    pattern = (
        rf"(?:{heading_pattern})\s*[:：]?\s*"
        rf"([\s\S]{{1,1000}}?)"
        rf"(?=\n\s*(?:{boundaries})\s*[:：]?\s*(?:\n|$)|$)"
    )
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if match:
        result = _clean_text(match.group(1))
        return result or None
    return None


def _extract_labeled_value(text: str, labels: List[str]) -> Optional[str]:
    """提取标签值，兼容“标签：值”“标签换行值”和“值换行标签”三类布局。"""
    label_pattern = "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
    # 标签在前：学历：初中 / 学历\n初中
    match = re.search(rf"(?:{label_pattern})\s*[:：]?\s*\n?\s*([^\n:：]{1,100})", text, flags=re.IGNORECASE)
    if match:
        value = _clean_text(match.group(1)).strip(" ：:")
        if value and not re.fullmatch(rf"(?:{label_pattern})", value):
            value = re.split(r"(?:个人信息|基本信息|专业技能|工作经历|工作经验|自我介绍|民族|籍贯|学历|性别|婚姻状况|现住区域|所在门店)", value)[0].strip()
            if value:
                return value
    # 标签在后：河南 焦作\n籍贯；初中\n学历。只在单独标签行上匹配，避免误取正文。
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    label_set = {re.sub(r"\s+", "", x) for x in labels}
    for i, line in enumerate(lines):
        compact = re.sub(r"\s+", "", line).strip("：:")
        if compact in label_set and i > 0:
            # 支持“性别\n:\n女”这类 OCR/网页格式，跳过单独的冒号行。
            previous_index = i - 1
            while previous_index >= 0 and lines[previous_index].strip() in {":", "："}:
                previous_index -= 1
            value = lines[previous_index].strip(" ：:") if previous_index >= 0 else ""
            # 值必须是简短的单行字段，过滤标题和明显的正文句子
            if 1 <= len(value) <= 100 and not re.search(r"[。；;！？!?]", value):
                if not re.search(r"^(个人信息|基本信息|工作经历|工作经验|专业技能|自我介绍|资格证书|婚姻状况)$", value):
                    return value
    return None


def _extract_hometown(text: str) -> Optional[str]:
    value = _extract_labeled_value(text, ["籍贯", "出生地", "家乡"])
    if value:
        value = re.sub(r"\s+", "", value)
        if len(value) <= 30:
            return value
    return None


def _extract_work_years(text: str) -> Optional[float]:
    patterns = [
        r"(?<![\d])([0-9]{1,2})\s*年\s*(?:工作)?经验",
        r"工作经验\s*[:：]?\s*([0-9]{1,2})\s*年",
        r"从业经验\s*[:：]?\s*([0-9]{1,2})\s*年",
        r"(?:工作|从业|家政)\s*([0-9]{1,2})\s*年(?:以上)?",
        r"([一二三四五六七八九十两]{1,3})\s*年(?:工作)?经验",
        r"([一二三四五六七八九十两]{1,3})\s*年月嫂",
    ]
    cn = {"一":1,"二":2,"两":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,"十":10,"十一":11,"十二":12}
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            token = m.group(1)
            value = int(token) if token.isdigit() else cn.get(token)
            if value is not None and 0 <= value <= 60:
                return float(value) if isinstance(value, float) else value
    return None


def _extract_gender(text: str) -> Optional[str]:
    # 支持“性别：女”“性别\n女”以及“性别\n:\n女”。
    match = re.search(r"性\s*别\s*[:：]?\s*(?:\n\s*[:：]\s*)?([男女])", text)
    if match:
        return match.group(1)
    value = _extract_labeled_value(text, ["性别"])
    if value:
        if "女" in value:
            return "女"
        if "男" in value:
            return "男"
    return None


def _extract_salary(text: str) -> Optional[str]:
    patterns = [
        r"(?:期望薪资|薪资要求|期望工资|工资要求|价格要求)"
        r"\s*[:：]?\s*([^\n]{1,80})",

        r"(?:薪资|工资)\s*[:：]\s*([^\n]{1,80})",
    ]

    value = _first_match(patterns, text)

    if value:
        return value[:80]

    return None


def _extract_age(text: str) -> Optional[int]:
    patterns = [
        r"(?:年龄)\s*[:：]?\s*(\d{1,2})\s*岁?",
        r"(?<!\d)(\d{2})\s*岁(?!\d)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)

        if match:
            age = int(match.group(1))

            if 16 <= age <= 100:
                return age

    return None


def _extract_address(text: str) -> Optional[str]:
    """address 专指现居/联系地址；籍贯单独存 hometown，避免相互覆盖。"""
    value = _first_match([
        r"(?:家庭住址|居住地址|现居住地|联系地址|现住区域|现住地|联系地址|地址)\s*[:：]\s*([^\n]{2,100})",
    ], text)
    if not value:
        value = _extract_labeled_value(text, ["现住区域", "现住地", "现居住地", "居住地址"])
    if not value:
        return None
    value = re.split(r"(?:电话|手机|邮箱|年龄|性别|应聘岗位)\s*[:：]", value)[0].strip(" ,，;；")
    value = re.sub(r"\s+", "", value)
    return value[:100] or None


def _extract_phone(text: str) -> Optional[str]:
    match = re.search(
        r"(?<!\d)(1[3-9]\d{9})(?!\d)",
        text,
    )

    return match.group(1) if match else None


def _extract_email(text: str) -> Optional[str]:
    match = re.search(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        text,
    )

    return match.group(0) if match else None


def _extract_list_section(
    section: Optional[str],
    max_items: int = 30,
) -> List[str]:
    """将证书或技能文本按常见分隔符拆分。"""
    if not section:
        return []

    parts = re.split(r"[\n；;、,，|｜]+", section)
    result = []

    for part in parts:
        item = _clean_text(part).strip("•●▪-—* \t")

        if len(item) >= 2:
            result.append(item[:200])

        if len(result) >= max_items:
            break

    return _unique_strings(result)


# ============================================================
# 简历结构化解析
# ============================================================

def _build_structured_data(
    text: str,
    file_name: str,
    file_type: str,
    extraction_method: str,
    image_files: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """对已提取的文本统一做结构化解析，供文件、网址和手工录入共用。"""
    text = _clean_text(text or "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    name = _extract_name(text, lines)
    phone = _extract_phone(text)
    email = _extract_email(text)
    age = _extract_age(text)
    address = _extract_address(text)
    hometown = _extract_hometown(text)
    gender = _extract_gender(text)
    work_years = _extract_work_years(text)

    education = _extract_labeled_value(text, ["最高学历", "学历", "教育程度"])
    # 反向标签布局可能误取民族值，下面只接受已知学历值。
    if education:
        education_clean = re.sub(r"\s+", "", education)
        known_education = {"文盲", "小学", "初中", "高中", "中专", "中技", "技校", "职高", "大专", "专科", "本科", "硕士", "研究生", "博士"}
        if education_clean not in known_education:
            education = None
        else:
            education = education_clean
    if not education:
        education = _extract_section(text, ["教育经历", "教育背景"])

    work_experience = _extract_section(
        text, ["工作经历", "工作经验", "从业经历", "家政工作经历", "服务经历"]
    )
    if not work_experience:
        intro = _extract_section(text, ["自我介绍", "自我评价", "个人简介"])
        if intro:
            experience_lines = [
                line.strip(" •●-—")
                for line in intro.splitlines()
                if re.search(r"带|照顾|护理|上户|下户|工作|服务|做过|负责", line)
            ]
            if experience_lines:
                work_experience = "\n".join(_unique_strings(experience_lines))

    certificate_section = _extract_section(
        text, ["资格证书", "持有证书", "职业资格", "证书"]
    )
    # 家政平台经常只在工作经历中提到证书，没有独立证书栏。
    certificate_mentions = []
    for cert in ["母婴护理师证", "母婴护理证", "催乳证", "催乳师证", "育儿证", "育婴师证", "健康证", "养老护理员证", "保育员证"]:
        if cert in text:
            certificate_mentions.append(cert)
    certificate_items = _extract_list_section(certificate_section)
    certificate_items = _unique_strings(certificate_items + certificate_mentions)

    skills_section = _extract_section(
        text, ["专业技能", "技能特长", "个人技能", "擅长技能"]
    )
    # 标题和值分行、并且标题后面还有其他字段时，_extract_section 可能无法覆盖全部技能；
    # 仅从明确的专业技能行中补充，不将整篇正文直接拆成技能。
    skills = _extract_list_section(skills_section)
    for line in lines:
        compact_line = line.strip()
        if compact_line.startswith(("专业技能:", "专业技能：", "技能特长:", "技能特长：")):
            skills.extend(_extract_list_section(compact_line.split("：", 1)[-1].split(":", 1)[-1]))
    excluded_skill_prefixes = (
        "所在门店", "安全保障", "信用未见异常", "身份实名", "保险在保",
        "身份证已核实",
    )
    skills = [
        skill for skill in skills
        if not skill.startswith(excluded_skill_prefixes)
        and not re.fullmatch(r".*(?:区|市).+店", skill)
    ]

    salary = _extract_salary(text)
    role_section = _extract_section(
        text, ["求职意向", "应聘岗位", "意向岗位", "期望岗位", "服务类型", "类型"]
    )
    service_roles = []
    if role_section:
        role_candidates = re.split(r"[\n、，,；;|｜]+", role_section)
        service_roles = _unique_strings(
            [item.strip(" •●-—：:")[:100] for item in role_candidates]
        )[:20]

    known_roles = [
        "育婴师", "育儿嫂", "月嫂", "催乳师", "保姆", "家政服务员",
        "老人护理员", "养老护理员", "钟点工", "保洁员", "家庭厨师",
    ]
    for role in known_roles:
        if role in text and role not in service_roles:
            service_roles.append(role)
    service_roles = _unique_strings(service_roles)

    urls = _extract_urls(text)
    image_files = image_files or []

    review_items = []
    if not text:
        review_items.append("未提取到文字，请检查文件、网址或手工录入内容。")
    if not name:
        review_items.append("未能可靠识别姓名，请人工确认。")
    if not phone:
        review_items.append("未提取到手机号。")
    if not work_experience:
        review_items.append("未能识别明确的工作经历描述，请人工补充或确认。")
    if age is not None:
        age_mentions = {int(x) for x in re.findall(r"(?<!\d)(1[6-9]|[2-9]\d|100)\s*岁", text)}
        if len(age_mentions) > 1:
            review_items.append("简历中出现多个年龄值：" + "、".join(f"{x}岁" for x in sorted(age_mentions)) + "，需要人工确认。")
    if certificate_items:
        review_items.append("证书信息来自简历文字，尚未核验发证机构及证书真伪。")
    if urls:
        review_items.append("已提取外部链接；除非通过网址解析功能成功读取，否则不代表链接内容已核验。")

    return {
        "name": name,
        "phone": phone,
        "email": email,
        "file_name": file_name,
        "file_type": file_type,
        "text_length": len(text),
        "age": age,
        "gender": gender,
        "hometown": hometown,
        "address": address,
        "work_years": work_years,
        "service_roles": service_roles,
        "work_experience": work_experience,
        "education": education,
        "expected_salary": salary,
        "certificates": certificate_items,
        "certificate_text": certificate_section or ("、".join(certificate_mentions) if certificate_mentions else None),
        "skills": skills,
        "skills_text": skills_section,
        "external_links": urls,
        "portfolio_images": image_files,
        "source": {
            "file_name": file_name,
            "file_type": file_type,
            "extraction_method": extraction_method,
        },
        "verification": {
            "status": "needs_review",
            "is_identity_verified": False,
            "is_certificate_verified": False,
            "is_link_content_verified": False,
            "review_items": review_items,
        },
        "raw_text": text,
    }


def parse_resume_text_structured(
    resume_text: str,
    source_name: str = "manual_entry",
    source_type: str = "manual",
) -> Dict[str, Any]:
    """解析手工填写或网址提取的文本，无需创建临时文件。"""
    text = _clean_text(resume_text)
    source_type = (source_type or "manual").strip().lower()
    if source_type not in {"manual", "url", "qr_web", "ocr", "document"}:
        source_type = "manual"
    return _build_structured_data(
        text=text,
        file_name=source_name,
        file_type=source_type,
        extraction_method=source_type,
        image_files=[],
    )


def parse_resume_structured(
    file_path: str,
    resume_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    把简历文本转换为可存入 Resume.parsed_data 的字典。
    保留原函数名和调用方式，兼容现有 app.py。
    """
    path = Path(file_path)
    if resume_text is None:
        resume_text = extract_resume_text(str(path))

    suffix = path.suffix.lower()
    combined_text = resume_text or ""
    if "[二维码网页简历]" in combined_text or "[QR_WEB]" in combined_text:
        extraction_method = "ocr+qr_web" if suffix in IMAGE_EXTENSIONS else "document+qr_web"
    elif suffix in IMAGE_EXTENSIONS:
        extraction_method = "ocr"
    else:
        extraction_method = "document_text_extraction"

    return _build_structured_data(
        text=combined_text,
        file_name=path.name,
        file_type=suffix.lstrip("."),
        extraction_method=extraction_method,
        image_files=[path.name] if suffix in IMAGE_EXTENSIONS else [],
    )



# ============================================================
# 简历内嵌图片提取（作品照片、证书照片等归档）
# ============================================================
def extract_embedded_images(
    file_path: str,
    max_images: int = 300,
) -> List[Dict[str, Any]]:
    """从 PDF/DOCX/PPTX 中提取内嵌图片原始字节。

    返回：
        [{"filename": str, "data": bytes, "content_type": str}, ...]

    注意：本函数只负责提取原始图片，不判断图片内容，也不负责保存到数据库。
    图片分类、候选人关联及文件落盘应由 app.py/服务层完成。
    为保护服务端资源，每份简历最多提取 max_images 张（默认 300）。
    对字节完全相同的图片做 SHA-256 去重；不按尺寸或外观激进过滤，
    避免误删证书、餐食、护理场景和好评截图。
    """
    import hashlib
    import zipfile

    path = Path(file_path)
    if not path.is_file() or max_images <= 0:
        return []

    suffix = path.suffix.lower()
    found: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()

    def add_image(
        name: str,
        data: bytes,
        content_type: Optional[str] = None,
    ) -> None:
        """验证真实图片格式；JPEG2000 等不兼容格式统一转为 PNG。"""
        if len(found) >= max_images or not data:
            return
        # 先用原始字节去重，重复图片不占用候选人媒体记录。
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen_hashes:
            print(f"[ResumeParser] 跳过重复内嵌图片：{Path(name).name}")
            return

        original_name = Path(name).name or f"embedded_{len(found) + 1}"

        # 真实格式与标准扩展名的对应关系
        format_extensions = {
            "JPEG": ".jpg",
            "PNG": ".png",
            "WEBP": ".webp",
            "BMP": ".bmp",
            "TIFF": ".tiff",
        }

        format_mimes = {
            "JPEG": "image/jpeg",
            "PNG": "image/png",
            "WEBP": "image/webp",
            "BMP": "image/bmp",
            "TIFF": "image/tiff",
        }

        try:
            with Image.open(BytesIO(data)) as image:
                actual_format = (image.format or "").upper()
                image.load()

                # JPEG2000、GIF 及其他不在归档白名单内的格式，
                # 统一转成 PNG，避免扩展名与真实编码不一致。
                if actual_format not in format_extensions:
                    has_alpha = (
                        "A" in image.getbands()
                        or "transparency" in image.info
                    )
                    converted = image.convert(
                        "RGBA" if has_alpha else "RGB"
                    )

                    output = BytesIO()
                    converted.save(output, format="PNG")
                    data = output.getvalue()
                    converted.close()

                    actual_format = "PNG"
                    output_extension = ".png"
                else:
                    output_extension = format_extensions[actual_format]

        except Exception as exc:
            print(
                f"[ResumeParser] 跳过无法解码的图片 "
                f"{original_name}：{exc}"
            )
            return

        # 以实际编码格式为准修正扩展名，不能直接相信原文件名。
        stem = Path(original_name).stem or f"embedded_{len(found) + 1}"
        filename = f"{stem}{output_extension}"

        # 转码后再次去重，避免不同原始编码的同图重复保存。
        normalized_digest = hashlib.sha256(data).hexdigest()
        if normalized_digest in seen_hashes:
            print(f"[ResumeParser] 跳过转码后重复图片：{filename}")
            return
        seen_hashes.add(digest)
        seen_hashes.add(normalized_digest)
        found.append({
            "filename": filename,
            "data": data,
            "content_type": format_mimes[actual_format],
        })

        print(
            f"[ResumeParser] 图片格式校正：{original_name} "
            f"-> {filename}，格式={actual_format}，"
            f"大小={len(data)} bytes"
        )


    try:
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            for page_number, page in enumerate(reader.pages, start=1):
                if len(found) >= max_images:
                    break
                try:
                    images = page.images
                except Exception as exc:
                    print(f"[ResumeParser] 读取 PDF 第 {page_number} 页图片列表失败：{exc}")
                    continue

                for index, image in enumerate(images, start=1):
                    if len(found) >= max_images:
                        break
                    try:
                        data = image.data
                        name = getattr(image, "name", None) or f"page{page_number}_image{index}.png"
                        add_image(name, data)
                    except Exception as exc:
                        print(f"[ResumeParser] PDF 内嵌图片提取失败：{exc}")

        elif suffix in {".docx", ".pptx"}:
            media_prefix = "word/media/" if suffix == ".docx" else "ppt/media/"
            with zipfile.ZipFile(path) as archive:
                for member in archive.namelist():
                    if not member.startswith(media_prefix) or member.endswith("/"):
                        continue
                    if len(found) >= max_images:
                        break
                    try:
                        add_image(Path(member).name, archive.read(member))
                    except Exception as exc:
                        print(f"[ResumeParser] Office 内嵌图片提取失败：{exc}")

    except Exception as exc:
        # 图片提取失败不能导致整份简历文本解析失败。
        print(f"[ResumeParser] 内嵌图片提取失败：{exc}")

    return found
