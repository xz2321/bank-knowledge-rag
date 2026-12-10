"""Upload -> MinerU/vision processing -> review Markdown -> ingest workflow."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import uuid
from datetime import datetime
from urllib.parse import quote
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from html import escape

from build_knowledge_base import make_markdown, route_pdf_pages
from build_local_index import extract_embedded_images
from config import get_logger, load_env

ROOT = Path(__file__).resolve().parents[1]
load_env()
logger = get_logger("review_app")
WORK = ROOT / "knowledge_base_output" / "review_workspace"
EXPORT_DIR = ROOT / "exports"
MARKDOWN_DIR = ROOT / "knowledge_base_output" / "markdown"
INDEX = ROOT / "knowledge_base_output" / "local_index.json"
MAX_PDF_BYTES = int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024
MAX_MD_BYTES = 20 * 1024 * 1024
_PROCESS_LOCK = threading.Lock()
_JOB_STATES_LOCK = threading.Lock()
_JOB_STATES: dict[str, dict] = {}
app = FastAPI(title="知识库文档审核工作台")


def safe_name(name: str) -> str:
    return Path(name or "uploaded.pdf").name.replace(".pdf.pdf", ".pdf")


async def _read_upload_limited(file: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        piece = await file.read(1024 * 1024)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise HTTPException(413, f"文件超过大小限制（最大 {max_bytes // (1024 * 1024)} MB）")
        chunks.append(piece)
    return b"".join(chunks)


def _validate_pdf_bytes(data: bytes) -> None:
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "文件不是有效的 PDF")


def _set_job_state(job_id: str, **fields) -> None:
    with _JOB_STATES_LOCK:
        state = _JOB_STATES.setdefault(job_id, {})
        state.update(fields)


def _get_job_state(job_id: str) -> dict | None:
    with _JOB_STATES_LOCK:
        state = _JOB_STATES.get(job_id)
        return dict(state) if state is not None else None


def _run_pdf_pipeline(
    job_id: str,
    source: Path,
    raw: Path,
    output: Path,
    filename: str,
    progress_cb=None,
) -> dict[str, str | int | bool]:
    with _PROCESS_LOCK:
        if progress_cb:
            progress_cb("routing", "正在按页路由 PyMuPDF / MinerU 解析…")
        parsed, route_stats = route_pdf_pages(source, raw, os.getenv("MINERU_TIER", "basic"))
        if progress_cb:
            progress_cb("extracting_images", "正在提取内嵌图片…")
        output.mkdir(parents=True, exist_ok=True)
        assets = output / "assets"
        # MinerU 4 may embed figures as data URIs in Markdown rather than
        # creating an images directory. Extract them before cleanup.
        extract_embedded_images(parsed, assets)
        if progress_cb:
            progress_cb("generating_markdown", "正在生成 Markdown 并识别图片内容…")
        target = output / f"{Path(filename).stem}.md"
        # 在 make_markdown 内部先执行图片理解，再清理占位符并生成精确 .pages.json 偏移映射。
        make_markdown(source, parsed, target, assets, describe_images=True)
        return {
            "job_id": job_id,
            "filename": target.name,
            "download": f"/download/{job_id}/{quote(target.name)}?v={target.stat().st_mtime_ns}",
            "view": f"/view/{job_id}/{quote(target.name)}?v={target.stat().st_mtime_ns}",
            "generated_at": datetime.fromtimestamp(target.stat().st_mtime).isoformat(timespec="seconds"),
            "size_bytes": target.stat().st_size,
            "images_extracted": len(list(assets.glob("*"))),
            "vision_enabled": bool(os.getenv("OPENAI_API_KEY")),
            **route_stats,
        }


def _resolve_job_markdown(job_id: str, filename: str) -> Path:
    """校验 job_id 格式和文件路径边界，防止路径穿越。"""
    if not re.fullmatch(r"[0-9a-f]{8,32}", job_id):
        raise HTTPException(400, "任务号不合法")
    job_root = (WORK / job_id).resolve()
    if job_root.parent != WORK.resolve():
        raise HTTPException(400, "任务号不合法")
    md_dir = (job_root / "markdown").resolve()
    target = (md_dir / Path(filename).name).resolve()
    if target.parent != md_dir or not target.is_file():
        raise HTTPException(404, "审核文件不存在")
    return target


def rebuild_index() -> tuple[bool, str, int | None]:
    """重建本地索引，返回 (是否成功, 错误信息, 分块数)。"""
    python = ROOT / ".lc" / "Scripts" / "python.exe"
    script = ROOT / "knowledge_assistant" / "build_local_index.py"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [str(python), str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    chunks = None
    match = re.search(r"(\d+)\s*个(?:分块|子块)", result.stdout or "")
    if match:
        chunks = int(match.group(1))
    return result.returncode == 0, (result.stderr or result.stdout or "")[-1500:], chunks


def sync_vectors() -> tuple[bool, str]:
    """知识库增删后同步向量库。

    本地 Qdrant 同一时间只能被一个进程打开，而 8090 问答服务持有它，
    所以这里让 8090 自己重建（POST /reindex），8091 不直接碰存储目录。
    """
    if os.getenv("USE_QDRANT", "0") != "1":
        return True, "未启用向量检索"
    import requests

    url = os.getenv("QA_BASE_URL", "http://127.0.0.1:8090").rstrip("/") + "/reindex"
    try:
        response = requests.post(url, timeout=900)
        response.raise_for_status()
        payload = response.json()
        points = payload.get("points", 0)
        if payload.get("mode") == "incremental":
            added = payload.get("added", 0)
            removed = payload.get("removed", 0)
            return True, f"向量库已增量同步（共 {points} 点，新增 {added} / 删除 {removed}）"
        return True, f"向量库已重建（共 {points} 点）"
    except Exception as exc:
        logger.warning("向量库同步失败：%s", exc)
        return False, f"向量库未同步：{exc}（重启 8090 会按新索引重建，或手动 POST /reindex）"


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return (Path(__file__).with_name("review.html")).read_text(encoding="utf-8")


async def _prepare_pdf_job(file: UploadFile) -> tuple[Path, Path, Path, Path, str]:
    filename = safe_name(file.filename or "uploaded.pdf")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "只支持 PDF 文件")
    data = await _read_upload_limited(file, MAX_PDF_BYTES)
    _validate_pdf_bytes(data)
    job = WORK / uuid.uuid4().hex[:12]
    raw = job / "mineru_raw"
    source = job / filename
    output = job / "markdown"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(data)
    return job, raw, source, output, filename


@app.post("/process")
async def process_pdf(file: UploadFile = File(...)) -> dict[str, str | int | bool]:
    # 注意：FastAPI 会按返回注解校验响应体，``generated_at``/``size_bytes`` 这类
    # 数值字段不能再声明成 str，否则处理成功后仍会抛 ResponseValidationError（500）。
    job, raw, source, output, filename = await _prepare_pdf_job(file)
    try:
        return _run_pdf_pipeline(job.name, source, raw, output, filename)
    except Exception as exc:
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(500, f"处理失败：{exc}") from exc


@app.post("/process/async")
async def process_pdf_async(file: UploadFile = File(...)) -> dict[str, str]:
    """接收 PDF 并排入单 worker 串行处理队列，避免并发解析占满显存或前端超时。"""
    job, raw, source, output, filename = await _prepare_pdf_job(file)
    _set_job_state(job.name, status="queued", stage="queued", message="已进入处理队列，等待执行…", result=None, error="")

    def worker():
        try:
            result = _run_pdf_pipeline(
                job.name,
                source,
                raw,
                output,
                filename,
                progress_cb=lambda stage, msg: _set_job_state(job.name, status="processing", stage=stage, message=msg),
            )
            _set_job_state(job.name, status="done", stage="done", message="处理完成", result=result, error="")
        except Exception as exc:
            shutil.rmtree(job, ignore_errors=True)
            _set_job_state(job.name, status="failed", stage="failed", message=f"处理失败：{exc}", result=None, error=str(exc))

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job.name, "status": "queued", "message": "已进入处理队列…"}


@app.get("/jobs/{job_id}/status")
def job_status(job_id: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{8,32}", job_id):
        raise HTTPException(400, "任务号不合法")
    state = _get_job_state(job_id)
    if state is not None:
        return {"job_id": job_id, **state}
    job_md_dir = (WORK / job_id / "markdown").resolve()
    if job_md_dir.is_dir():
        mds = sorted(job_md_dir.glob("*.md"))
        if mds:
            target = mds[0]
            assets = job_md_dir / "assets"
            return {
                "job_id": job_id,
                "status": "done",
                "stage": "done",
                "message": "处理完成",
                "result": {
                    "job_id": job_id,
                    "filename": target.name,
                    "download": f"/download/{job_id}/{quote(target.name)}?v={target.stat().st_mtime_ns}",
                    "view": f"/view/{job_id}/{quote(target.name)}?v={target.stat().st_mtime_ns}",
                    "generated_at": datetime.fromtimestamp(target.stat().st_mtime).isoformat(timespec="seconds"),
                    "size_bytes": target.stat().st_size,
                    "images_extracted": len(list(assets.glob("*"))) if assets.is_dir() else 0,
                    "vision_enabled": bool(os.getenv("OPENAI_API_KEY")),
                },
                "error": "",
            }
    raise HTTPException(404, "任务不存在")


@app.get("/download/{job_id}/{filename}")
def download(job_id: str, filename: str) -> Response:
    path = _resolve_job_markdown(job_id, filename)
    # 同时给出 ASCII 文件名（filename）和中文文件名（filename*）：
    # 只给中文名时，个别浏览器的下载会被静默丢弃。
    chinese_name = f"{path.stem}_{job_id}.md"
    ascii_name = f"{job_id}.md"
    disposition = (
        f'attachment; filename="{ascii_name}"; '
        f"filename*=utf-8''{quote(chinese_name)}"
    )
    return Response(
        content=path.read_bytes(),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": disposition,
            "Content-Length": str(path.stat().st_size),
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.post("/export/{job_id}/{filename}")
def export_file(job_id: str, filename: str) -> dict[str, str]:
    """把结果直接复制到本机 exports 目录，绕开浏览器的下载行为。"""
    path = _resolve_job_markdown(job_id, filename)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    target = EXPORT_DIR / f"{path.stem}_{job_id}.md"
    shutil.copy2(path, target)
    return {"path": str(target)}


@app.post("/kb/export/{filename}")
def export_kb_doc(filename: str) -> dict[str, str]:
    """把知识库里的 Markdown 复制到本机 exports 目录。"""
    name = Path(filename).name
    path = (MARKDOWN_DIR / name).resolve()
    if path.parent != MARKDOWN_DIR.resolve() or not path.is_file():
        raise HTTPException(404, "知识库文档不存在")
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    target = EXPORT_DIR / path.name
    shutil.copy2(path, target)
    return {"path": str(target)}


@app.post("/kb/delete/{filename}")
def delete_kb_doc(filename: str) -> dict[str, str | int]:
    """从知识库删除一个 Markdown 并重建索引。"""
    name = Path(filename).name
    if not name.lower().endswith(".md"):
        raise HTTPException(400, "只支持 .md 文件")
    target = (MARKDOWN_DIR / name).resolve()
    if target.parent != MARKDOWN_DIR.resolve() or not target.exists():
        raise HTTPException(404, "知识库文档不存在")
    target.unlink()
    target.with_suffix(".pages.json").unlink(missing_ok=True)
    ok, detail, chunks = rebuild_index()
    if not ok:
        raise HTTPException(500, f"文档已删除，但索引重建失败：{detail}")
    vectors_ok, vectors_detail = sync_vectors()
    return {
        "deleted": name,
        "chunks": chunks or 0,
        "vectors_ok": vectors_ok,
        "vectors": vectors_detail,
    }


SAVE_SCRIPT = """
<script>
async function exportTo(url, box) {
  if (box) box.textContent = '正在保存…';
  try {
    const response = await fetch(url, {method: 'POST'});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || ('HTTP ' + response.status));
    if (box) box.textContent = '已保存到：' + data.path;
  } catch (error) {
    if (box) box.textContent = '保存失败：' + error.message;
  }
}
function armDelete(button, box, message) {
  document.querySelectorAll('button.btn.danger[data-armed]').forEach(function (other) {
    if (other !== button) {
      delete other.dataset.armed;
      other.textContent = '删除';
    }
  });
  button.dataset.armed = '1';
  button.textContent = '确认删除';
  if (box) box.textContent = message;
  setTimeout(function () {
    if (button.isConnected) {
      delete button.dataset.armed;
      button.textContent = '删除';
    }
  }, 6000);
}
async function requestDelete(url, button, box, label) {
  if (box) box.textContent = '正在删除…';
  try {
    const response = await fetch(url, {method: 'POST'});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || ('HTTP ' + response.status));
    const row = button.closest('tr');
    if (row) row.remove();
    let text = '已删除 ' + label;
    if (data.exports_removed) text += '（含 ' + data.exports_removed + ' 个导出副本）';
    if (data.chunks) text += '，索引已重建：' + data.chunks + ' 个分块';
    if (data.vectors) text += '；' + data.vectors;
    if (box) box.textContent = text;
  } catch (error) {
    if (box) box.textContent = '删除失败：' + error.message;
  }
}
function removeJob(jobId, button, box) {
  if (!button.dataset.armed) {
    armDelete(button, box, '再点一次「确认删除」即可删除任务 ' + jobId + '（Markdown、图片、导出副本一起删除）');
    return;
  }
  requestDelete('/delete/' + encodeURIComponent(jobId), button, box, '任务 ' + jobId);
}
function removeKbDoc(name, button, box) {
  if (!button.dataset.armed) {
    armDelete(button, box, '再点一次「确认删除」即可从知识库移除该文档（会重建索引）');
    return;
  }
  // name 已经是 URL 编码过的路径段，不能再编码一次。
  requestDelete('/kb/delete/' + name, button, box, '知识库文档');
}
</script>
"""


@app.get("/view/{job_id}/{filename}", response_class=HTMLResponse)
def view(job_id: str, filename: str) -> HTMLResponse:
    path = _resolve_job_markdown(job_id, filename)
    content = escape(path.read_text(encoding="utf-8", errors="replace"))
    generated = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    download_url = f"/download/{quote(job_id)}/{quote(path.name)}"
    export_url = f"/export/{quote(job_id)}/{quote(path.name)}"
    html = f'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(path.name)}</title>
<style>body{{margin:0;background:#f6f7f9;color:#202124;font-family:system-ui,"Microsoft YaHei",sans-serif}}header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #e1e4e8;padding:14px 5vw;line-height:1.6}}main{{max-width:1100px;margin:20px auto;padding:0 20px}}pre{{background:#fff;border:1px solid #e1e4e8;border-radius:8px;padding:24px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.65;box-shadow:0 1px 2px #0000000d}}.btn{{display:inline-block;margin-top:10px;padding:8px 16px;background:#1769e0;color:#fff;border:0;border-radius:5px;text-decoration:none;font-size:14px;cursor:pointer}}.btn.ghost{{background:#fff;color:#1769e0;border:1px solid #1769e0;margin-left:8px}}.status{{margin-top:8px;font-size:13px;color:#0b6b2f}}</style>
<header><strong>{escape(path.name)}</strong><br><small>任务号：{escape(job_id)}　生成时间：{generated}　文件大小：{path.stat().st_size:,} 字节</small><br>
<button class="btn" onclick="exportTo('{export_url}', document.getElementById('st'))">下载 Markdown</button>
<a class="btn ghost" href="{download_url}" download>浏览器直链</a>
<a class="btn ghost" href="/jobs">全部任务</a>
<div id="st" class="status"></div></header>
<main><pre>{content}</pre></main>%SCRIPT%</html>'''
    return HTMLResponse(html.replace("%SCRIPT%", SAVE_SCRIPT), headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"})


@app.get("/jobs", response_class=HTMLResponse)
def jobs() -> HTMLResponse:
    rows: list[str] = []
    entries = sorted(
        (item for item in WORK.glob("*") if (item / "markdown").is_dir()),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for job in entries:
        for markdown in sorted((job / "markdown").glob("*.md")):
            stamp = markdown.stat().st_mtime
            when = datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")
            download_url = f"/download/{quote(job.name)}/{quote(markdown.name)}"
            export_url = f"/export/{quote(job.name)}/{quote(markdown.name)}"
            view_url = f"/view/{quote(job.name)}/{quote(markdown.name)}"
            rows.append(
                "<tr>"
                f"<td>{escape(markdown.stem)}</td>"
                f"<td>{when}</td>"
                f"<td>{markdown.stat().st_size:,}</td>"
                f"<td>{escape(job.name)}</td>"
                f'<td><button class="btn" onclick="exportTo(\'{export_url}\', document.getElementById(\'st\'))">下载</button>'
                f'<a class="btn ghost" href="{download_url}" download>直链</a>'
                f'<a class="btn ghost" href="{view_url}">查看</a>'
                f'<button class="btn danger" onclick="removeJob(\'{escape(job.name)}\', this, document.getElementById(\'st\'))">删除</button></td>'
                "</tr>"
            )
    body = "".join(rows) or '<tr><td colspan="5">还没有处理记录，回到工作台上传 PDF 即可。</td></tr>'
    kb_rows: list[str] = []
    for markdown in sorted(MARKDOWN_DIR.glob("*.md")):
        kb_rows.append(
            "<tr>"
            f"<td>{escape(markdown.stem)}</td>"
            f"<td>{datetime.fromtimestamp(markdown.stat().st_mtime):%Y-%m-%d %H:%M}</td>"
            f"<td>{markdown.stat().st_size:,}</td>"
            f'<td><button class="btn" onclick="exportTo(\'/kb/export/{quote(markdown.name)}\', document.getElementById(\'st\'))">下载</button>'
            f'<button class="btn danger" onclick="removeKbDoc(\'{quote(markdown.name)}\', this, document.getElementById(\'st\'))">删除</button></td>'
            "</tr>"
        )
    kb_body = "".join(kb_rows) or '<tr><td colspan="4">知识库还是空的</td></tr>'
    html = f'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>历史任务 - 知识库文档审核工作台</title>
<style>body{{margin:0;background:#f6f7f9;color:#202124;font-family:system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1000px;margin:32px auto;padding:0 20px}}h1{{font-size:22px}}h2{{font-size:17px;margin-top:34px}}table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e1e4e8;border-radius:8px;overflow:hidden}}th,td{{padding:10px 12px;border-bottom:1px solid #eef0f2;text-align:left;font-size:14px}}th{{background:#fafbfc;font-weight:600}}a.btn,button.btn{{display:inline-block;padding:5px 12px;background:#1769e0;color:#fff;border:0;border-radius:4px;text-decoration:none;font-size:13px;cursor:pointer}}a.btn.ghost,button.btn.ghost{{background:#fff;color:#1769e0;border:1px solid #1769e0;margin-left:6px}}button.btn.danger{{background:#d1322f;margin-left:6px}}.status{{margin:12px 0;font-size:13px;color:#0b6b2f}}</style>
<main><h1>历史处理任务</h1><p><a class="btn ghost" href="/">返回工作台</a></p>
<div id="st" class="status"></div>
<table><thead><tr><th>文件</th><th>生成时间</th><th>大小（字节）</th><th>任务号</th><th>操作</th></tr></thead><tbody>{body}</tbody></table>
<h2>知识库文档（已入库，删除后自动重建索引）</h2>
<table><thead><tr><th>文件</th><th>修改时间</th><th>大小（字节）</th><th>操作</th></tr></thead><tbody>{kb_body}</tbody></table></main>%SCRIPT%</html>'''
    return HTMLResponse(html.replace("%SCRIPT%", SAVE_SCRIPT), headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0", "Pragma": "no-cache"})


@app.post("/ingest")
async def ingest_markdown(file: UploadFile = File(...)) -> dict[str, str | int]:
    filename = Path(file.filename or "reviewed.md").name
    if not filename.lower().endswith(".md"):
        raise HTTPException(400, "这里只接受人工审核后的 .md 文件")
    content = await _read_upload_limited(file, MAX_MD_BYTES)
    try:
        content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(400, "Markdown 文件必须为 UTF-8 编码") from exc
    MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)
    target = MARKDOWN_DIR / filename
    target.write_bytes(content)
    # 人工修订后的文本偏移已变化，清理旧 sidecar 以免页码错位。
    target.with_suffix(".pages.json").unlink(missing_ok=True)
    ok, detail, chunks = rebuild_index()
    if not ok:
        raise HTTPException(500, f"索引更新失败：{detail}")
    vectors_ok, vectors_detail = sync_vectors()
    message = f"审核 Markdown 已入库，索引已重建（{chunks or 0} 个分块）；{vectors_detail}"
    return {
        "message": message,
        "file": filename,
        "index": str(INDEX),
        "vectors_ok": vectors_ok,
    }


@app.post("/ingest-job/{job_id}/{filename}")
def ingest_processed_markdown(job_id: str, filename: str) -> dict[str, str | int | bool]:
    """直接把本次解析生成的 Markdown 入库，无需先下载再上传。"""
    source = _resolve_job_markdown(job_id, filename)
    MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)
    target = MARKDOWN_DIR / source.name
    shutil.copy2(source, target)
    source_pages = source.with_suffix(".pages.json")
    target_pages = target.with_suffix(".pages.json")
    if source_pages.is_file():
        shutil.copy2(source_pages, target_pages)
    else:
        target_pages.unlink(missing_ok=True)
    ok, detail, chunks = rebuild_index()
    if not ok:
        raise HTTPException(500, f"文档已复制到知识库目录，但索引更新失败：{detail}")
    vectors_ok, vectors_detail = sync_vectors()
    return {
        "message": f"解析结果已直接入库，索引已重建（{chunks or 0} 个分块）；{vectors_detail}",
        "file": target.name,
        "vectors_ok": vectors_ok,
    }


@app.post("/delete/{job_id}")
def delete_job(job_id: str) -> dict[str, str | int]:
    """删除一个审核任务：任务目录（Markdown + 图片）和对应的导出副本。"""
    if not re.fullmatch(r"[0-9a-f]{8,32}", job_id):
        raise HTTPException(400, "任务号不合法")
    job = (WORK / job_id).resolve()
    if job.parent != WORK.resolve() or not job.is_dir():
        raise HTTPException(404, "任务不存在")
    removed_exports = 0
    if EXPORT_DIR.exists():
        for path in EXPORT_DIR.glob(f"*_{job_id}.md"):
            path.unlink(missing_ok=True)
            removed_exports += 1
    shutil.rmtree(job)
    with _JOB_STATES_LOCK:
        _JOB_STATES.pop(job_id, None)
    return {"deleted": job_id, "exports_removed": removed_exports}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("review_app:app", host="127.0.0.1", port=int(os.getenv("REVIEW_PORT", "8091")), reload=False)
