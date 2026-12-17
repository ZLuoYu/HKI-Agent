
from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from urllib.parse import urljoin, urlparse

import cv2
import numpy as np
import requests
from bs4 import BeautifulSoup

import traceback

MAX_PAGE_BYTES = 3 * 1024 * 1024
MAX_REDIRECTS = 4
TIMEOUT_SECONDS = 8

HEADERS = {
    "User-Agent": "HomeCareResumeReader/1.0",
    "Accept": "text/html,application/xhtml+xml",
}


def _is_public_http_url(url: str) -> bool:
    """
    只允许访问公网 HTTP/HTTPS 地址。
    阻止访问 localhost、内网地址和云元数据地址。
    """
    try:
        parsed = urlparse(url)

        if parsed.scheme not in {"http", "https"}:
            return False

        if not parsed.hostname or parsed.username or parsed.password:
            return False

        host = parsed.hostname.rstrip(".").lower()

        if host == "localhost" or host.endswith(".localhost"):
            return False

        # 不允许直接访问非公网 IP。
        try:
            ip = ipaddress.ip_address(host)
            return ip.is_global
        except ValueError:
            pass

        # 域名解析后的所有 IP 都必须是公网地址。
        results = socket.getaddrinfo(
            host,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )

        if not results:
            return False

        for result in results:
            address = ipaddress.ip_address(result[4][0])

            if not address.is_global:
                return False

        return True

    except (ValueError, OSError):
        return False


def _decode_qr(image: np.ndarray) -> list[str]:
    """从一张 OpenCV 图像中尽量读取二维码。"""
    detector = cv2.QRCodeDetector()
    urls = []

    try:
        ok, decoded_info, points, _ = detector.detectAndDecodeMulti(image)

        if ok:
            urls.extend(
                item.strip()
                for item in decoded_info
                if item and item.strip()
            )
    except (cv2.error, ValueError):
        pass

    # 单二维码场景的后备方案。
    if not urls:
        try:
            value, _, _ = detector.detectAndDecode(image)

            if value and value.strip():
                urls.append(value.strip())
        except cv2.error:
            pass

    return urls


def extract_qr_contents(file_path: str) -> list[dict]:
    """
    扫描图片或 PDF 页面中的二维码。

    返回：
        [{"page": 1, "content": "https://..."}, ...]

    content 也可能是非 URL 内容，因此不能假设所有二维码
    都指向可以抓取的网页。
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    results = []

    def add_results(contents: list[str], page_number: int):
        for content in contents:
            content = content.strip()

            if content and not any(
                item["content"] == content
                for item in results
            ):
                results.append({
                    "page": page_number,
                    "content": content,
                })

    if suffix == ".pdf":
        import pymupdf

        with pymupdf.open(str(path)) as document:
            for index, page in enumerate(document):
                pixmap = page.get_pixmap(dpi=180, alpha=False)

                image = np.frombuffer(
                    pixmap.samples,
                    dtype=np.uint8,
                ).reshape(
                    pixmap.height,
                    pixmap.width,
                    pixmap.n,
                )

                if pixmap.n == 4:
                    image = cv2.cvtColor(
                        image,
                        cv2.COLOR_RGBA2BGR,
                    )
                elif pixmap.n == 3:
                    image = cv2.cvtColor(
                        image,
                        cv2.COLOR_RGB2BGR,
                    )

                add_results(_decode_qr(image), index + 1)

    elif suffix in {
        ".jpg", ".jpeg", ".png", ".bmp",
        ".tif", ".tiff", ".webp",
    }:
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError("无法读取图片文件")

        add_results(_decode_qr(image), 1)

    return results


def fetch_public_page_text(url: str) -> dict:
    """
    读取公开 HTML 网页中的文字。

    安全限制：
    - 只允许公网 HTTP/HTTPS 地址；
    - 禁止自动跟随重定向，每次跳转都重新检查；
    - 只处理 HTML，不下载网页中的图片或附件；
    - 限制响应体大小和请求时长。

    不支持需要登录、需要执行 JavaScript 或受访问权限
    限制的页面。网络安全仍应在部署环境进一步加固。
    """
    current_url = url

    for _ in range(MAX_REDIRECTS + 1):
        if not _is_public_http_url(current_url):
            return {
                "url": current_url,
                "success": False,
                "text": "",
                "error": "链接不是允许访问的公网 HTTP/HTTPS 地址",
            }

        try:
            with requests.get(
                current_url,
                headers=HEADERS,
                timeout=TIMEOUT_SECONDS,
                allow_redirects=False,
                stream=True,
            ) as response:

                if response.is_redirect or response.is_permanent_redirect:
                    location = response.headers.get("Location")

                    if not location:
                        return {
                            "url": current_url,
                            "success": False,
                            "text": "",
                            "error": "网页重定向缺少目标地址",
                        }

                    current_url = urljoin(current_url, location)
                    continue
                
                response.raise_for_status()

                content_type = response.headers.get(
                    "Content-Type", ""
                ).lower()

                if (
                    "text/html" not in content_type
                    and "application/xhtml+xml" not in content_type
                ):
                    return {
                        "url": current_url,
                        "success": False,
                        "text": "",
                        "error": "链接内容不是 HTML 网页",
                    }

                chunks = []
                total_bytes = 0

                for chunk in response.iter_content(65536):
                    if not chunk:
                        continue

                    total_bytes += len(chunk)

                    if total_bytes > MAX_PAGE_BYTES:
                        return {
                            "url": current_url,
                            "success": False,
                            "text": "",
                            "error": "网页内容超过大小限制",
                        }

                    chunks.append(chunk)

                raw = b"".join(chunks)
                
                # 直接将原始网页字节交给 BeautifulSoup，
                # 让它结合 HTML 中的 charset 声明判断编码。
                soup = BeautifulSoup(raw, "html.parser")

                for tag in soup([
                    "script", "style", "noscript",
                    "svg", "iframe",
                ]):
                    tag.decompose()

                title = soup.title.get_text(" ", strip=True) if soup.title else ""

                # 先检查页面是否包含可见文字
                for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
                    tag.decompose()

                text = soup.get_text(separator="\n", strip=True)

                print(f"[QR-Web] 网页标题：{title}")
                print(f"[QR-Web] 提取文字长度：{len(text)}")
                print(f"[QR-Web] 提取文字预览：{text[:500]}")

                return {
                    "url": current_url,
                    "success": bool(text),
                    "title": title,
                    "text": text[:100000],
                    "error": None if text else "HTML 中没有可提取的可见文字，可能需要执行 JavaScript",
                }

        except requests.RequestException as exc:
            return {
                "url": current_url,
                "success": False,
                "text": "",
                "error": f"网页访问失败：{exc}",
            }

    return {
        "url": current_url,
        "success": False,
        "text": "",
        "error": "网页重定向次数超过限制",
    }


async def fetch_page_text_with_browser(url: str) -> dict:
    """使用 Playwright 异步 API 获取 JavaScript 渲染后的网页文字。"""

    if not _is_public_http_url(url):
        return {
            "url": url,
            "success": False,
            "title": "",
            "text": "",
            "error": "目标网址不是允许访问的公网地址",
        }

    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)

            try:
                context = await browser.new_context(
                    locale="zh-CN",
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/131.0.0.0 Safari/537.36"
                    ),
                )

                page = await context.new_page()
                page.set_default_timeout(15000)

                # 限制浏览器只请求经过公网地址校验的 HTTP/HTTPS 资源。
                async def guard_request(route):
                    request_url = route.request.url
                    scheme = urlparse(request_url).scheme.lower()

                    # 允许浏览器内部页面及内嵌资源
                    if scheme in {"data", "blob", "about"}:
                        await route.continue_()
                        return

                    if _is_public_http_url(request_url):
                        await route.continue_()
                    else:
                        await route.abort()

                await page.route("**/*", guard_request)

                response = await page.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=30000,
                )

                status = response.status if response else None
                final_url = page.url

                if not _is_public_http_url(final_url):
                    return {
                        "url": final_url,
                        "success": False,
                        "title": "",
                        "text": "",
                        "error": "页面跳转到了不允许访问的地址",
                    }

                print(f"[QR-Browser] HTTP 状态码：{status}")
                print(f"[QR-Browser] 最终地址：{final_url}")

                # 等待前端 JavaScript 加载页面数据
                await page.wait_for_timeout(4000)

                title = await page.title()

                try:
                    text = await page.locator("body").inner_text(
                        timeout=10000
                    )
                    text = text.strip()
                except Exception as exc:
                    error_detail = traceback.format_exc()

                    print(
                        f"[QR-Browser] 异常类型：{type(exc).__name__}",
                        flush=True,
                    )
                    print(
                        f"[QR-Browser] 异常信息：{repr(exc)}",
                        flush=True,
                    )
                    print(
                        f"[QR-Browser] 完整堆栈：\n{error_detail}",
                        flush=True,
                    )

                    return {
                        "url": url,
                        "success": False,
                        "title": "",
                        "text": "",
                        "error": (
                            f"{type(exc).__name__}: {str(exc) or repr(exc)}"
                        ),
                    }

                print(f"[QR-Browser] 网页标题：{title}")
                print(f"[QR-Browser] 渲染文字长度：{len(text)}")
                print(f"[QR-Browser] 文字预览：{text[:500]}")

                if status is not None and status >= 400:
                    return {
                        "url": final_url,
                        "success": False,
                        "title": title,
                        "text": "",
                        "error": f"网页返回 HTTP {status}",
                    }

                return {
                    "url": final_url,
                    "success": bool(text),
                    "title": title,
                    "text": text[:100000],
                    "error": (
                        None
                        if text
                        else "浏览器渲染后仍没有可读取的文字"
                    ),
                }

            finally:
                await browser.close()

    except Exception as exc:
        print(f"[QR-Browser] 网页渲染失败：{exc}")

        return {
            "url": url,
            "success": False,
            "title": "",
            "text": "",
            "error": f"浏览器渲染失败：{exc}",
        }
        
        
async def parse_qr_resume(file_path: str) -> dict:
    """识别文件中的二维码，并尝试获取二维码网页文字。"""

    qr_items = extract_qr_contents(file_path)
    results = []

    for item in qr_items:
        content = item["content"].strip()
        parsed = urlparse(content)

        if (
            parsed.scheme in {"http", "https"}
            and parsed.netloc
        ):
            # 第一阶段：尝试静态网页解析
            webpage = fetch_public_page_text(content)

            # 第二阶段：静态网页无正文时，使用异步浏览器
            if (
                not webpage.get("success")
                or not webpage.get("text", "").strip()
            ):
                print(
                    "[QR-Web] 静态网页没有正文，"
                    "尝试 Playwright 异步渲染"
                )

                webpage = await fetch_page_text_with_browser(
                    content
                )
        else:
            webpage = {
                "url": None,
                "success": False,
                "title": "",
                "text": "",
                "error": "二维码内容不是 HTTP/HTTPS 网页链接",
            }

        results.append({
            "page": item["page"],
            "qr_content": content,
            "webpage": webpage,
        })

    return {
        "qr_found": bool(qr_items),
        "qr_count": len(qr_items),
        "results": results,
    }


async def parse_resume_url(url: str) -> dict:
    """
    解析用户手工输入的网址。
    先尝试静态 HTML，再尝试 Playwright 渲染。
    返回统一结构：success、url、title、text、error。
    """
    url = (url or "").strip()
    # 兼容用户粘贴 Markdown 链接：[标题](https://example.com)
    markdown_match = re.fullmatch(r"\[.*?\]\((https?://[^)]+)\)", url)
    if markdown_match:
        url = markdown_match.group(1).strip()

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return {
            "success": False,
            "url": url,
            "title": "",
            "text": "",
            "error": "请输入有效的 HTTP/HTTPS 网页链接。",
        }

    if not _is_public_http_url(url):
        return {
            "success": False,
            "url": url,
            "title": "",
            "text": "",
            "error": "出于安全原因，只能解析可访问的公网 HTTP/HTTPS 网页。",
        }

    result = fetch_public_page_text(url)
    if result.get("success") and result.get("text", "").strip():
        return result

    # JS 页面需要浏览器渲染；保持异步 API，适配 FastAPI async 路由。
    browser_result = await fetch_page_text_with_browser(url)
    if browser_result.get("success") and browser_result.get("text", "").strip():
        return browser_result

    # 保留更有用的错误信息，并优先返回浏览器结果中的标题/最终 URL。
    return {
        "success": False,
        "url": browser_result.get("url") or result.get("url") or url,
        "title": browser_result.get("title") or result.get("title") or "",
        "text": browser_result.get("text") or result.get("text") or "",
        "error": browser_result.get("error") or result.get("error") or "网页中没有提取到可用文字。",
    }
