from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .models import (
    CrohmeM4ExportRequest,
    CreateProjectRequest,
    ExportRequest,
    ExpressionBox,
    ExpressionCreateRequest,
    ExpressionPatchRequest,
    LatexPatchRequest,
    MergeRequest,
    NormalizeAllRequest,
    Project,
    RecognizeRequest,
    ReorderRequest,
    ScanRequest,
    SplitRequest,
    now_iso,
)
from .latex_tools import clean_latex, validate_latex_basic
from .normalization import normalize_page_expression
from .recognition import fetch_model_health, recognize_image_direct, run_recognition
from .services import export_crohme_m4_dataset, export_project, refresh_expression, scan_page, static_to_path, union_bbox
from .storage import (
    DATA_DIR,
    clamp_bbox,
    delete_project,
    ensure_dirs,
    find_expression,
    find_page,
    get_project,
    list_projects,
    next_id,
    remove_expression_files,
    remove_page,
    replace_page,
    save_file_as_page,
    save_project,
    save_upload,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_DIR = REPO_ROOT / "DataDemo"

DEMO_CATALOG: dict[str, dict] = {
    "anh03.jpg": {
        "title": "Tích phân + phân số",
        "desc": "∫ x² dx = x³/3 + C — giấy trắng sắc nét",
        "recommended": True,
        "badge": "Khuyên dùng",
    },
    "anh04.jpg": {
        "title": "Hằng đẳng thức (giấy)",
        "desc": "(a+b)² = a²+2ab+b² — chụp thực tế",
        "recommended": True,
        "badge": "Khuyên dùng",
    },
    "anh04_crohme_h128_black.png": {
        "title": "Chuẩn CROHME gốc",
        "desc": "Nền đen nét trắng — đối chứng parity",
        "recommended": True,
        "badge": "Chuẩn CROHME",
    },
    "anh02.jpg": {
        "title": "Ảnh có bóng đổ đậm",
        "desc": "a³+b³ = (a+b)(a²−ab+b²) — thử khử bóng",
        "recommended": False,
        "badge": "Khử bóng",
    },
    "anh05.jpg": {
        "title": "Xuyên thấu mặt sau",
        "desc": "2 dòng công thức — so sánh M3 vs M4 rõ nét",
        "recommended": True,
        "badge": "So sánh M3/M4",
    },
    "anh01.jpg": {
        "title": "Trang 3 dòng phức tạp",
        "desc": "Nhị thức Newton + 2 tích phân",
        "recommended": False,
        "badge": "Nhiều dòng",
    },
    "anh06.jpg": {
        "title": "Tích phân 2 cận phân số",
        "desc": "Mẫu khó — minh họa giới hạn độ phân giải",
        "recommended": False,
        "badge": "Ca khó",
    },
}

ensure_dirs()
app = FastAPI(title="CNN-GNN-HMER Demo API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=DATA_DIR), name="static")


@app.get("/api/health")
def health():
    return {"ok": True, "message": "CNN-GNN-HMER Demo API sẵn sàng"}


@app.get("/api/model/health")
def model_health():
    return fetch_model_health()


@app.get("/api/demo-samples")
def list_demo_samples():
    if not DEMO_DIR.exists():
        return {"samples": []}
    order = list(DEMO_CATALOG.keys())
    files = [p for p in DEMO_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    files.sort(key=lambda p: (order.index(p.name) if p.name in order else 999, p.name))
    samples = []
    for p in files:
        meta = DEMO_CATALOG.get(p.name, {})
        samples.append(
            {
                "filename": p.name,
                "title": meta.get("title", p.stem),
                "desc": meta.get("desc", "Ảnh mẫu thực tế"),
                "recommended": bool(meta.get("recommended", False)),
                "badge": meta.get("badge", ""),
                "sizeKb": round(p.stat().st_size / 1024, 1),
            }
        )
    return {"samples": samples}


@app.post("/api/projects/{project_id}/pages/load-demo/{filename}")
def load_demo_page(project_id: str, filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ")
    src = (DEMO_DIR / filename).resolve()
    if not src.exists() or src.parent != DEMO_DIR.resolve():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy ảnh mẫu {filename}")
    project = get_project(project_id)
    page = save_file_as_page(project, src, filename)
    project.pages.append(page)
    save_project(project)
    return {"page": page}


@app.post("/api/projects")
def create_project(req: CreateProjectRequest):
    project = Project(id=f"project_{uuid4().hex[:8]}", name=req.name)
    return save_project(project)


@app.get("/api/projects")
def get_projects():
    projects = list_projects()
    if not projects:
        projects.append(save_project(Project(id="project_default", name="CNN-GNN-HMER Defense Demo")))
    return projects


@app.get("/api/projects/{project_id}")
def read_project(project_id: str):
    return get_project(project_id)


@app.patch("/api/projects/{project_id}")
def update_project(project_id: str, req: CreateProjectRequest):
    project = get_project(project_id)
    project.name = req.name
    return save_project(project)


@app.delete("/api/projects/{project_id}")
def remove_project(project_id: str):
    delete_project(project_id)
    return {"ok": True}


@app.post("/api/projects/{project_id}/pages/upload")
async def upload_pages(project_id: str, files: list[UploadFile] = File(...)):
    project = get_project(project_id)
    pages = []
    for upload in files:
        page = await save_upload(project, upload)
        project.pages.append(page)
        pages.append(page)
    save_project(project)
    return {"pages": pages}


@app.get("/api/projects/{project_id}/pages")
def project_pages(project_id: str):
    return get_project(project_id).pages


@app.get("/api/pages/{page_id}")
def read_page(page_id: str):
    _, page = find_page(page_id)
    return page


@app.delete("/api/pages/{page_id}")
def delete_page(page_id: str):
    project, _ = find_page(page_id)
    remove_page(project, page_id)
    return {"ok": True}


@app.post("/api/pages/{page_id}/scan")
def scan(page_id: str, _: ScanRequest = ScanRequest()):
    project, page = find_page(page_id)
    page.status = "scanning"
    replace_page(project, page)
    page = scan_page(page)
    replace_page(project, page)
    return {"pageId": page.id, "status": page.status, "layers": page.layers, "expressions": page.expressions}


@app.delete("/api/pages/{page_id}/expressions")
def clear_page_expressions(page_id: str):
    project, page = find_page(page_id)
    for expr in page.expressions:
        remove_expression_files(expr)
    page.expressions = []
    page.status = "unscanned"
    page.updatedAt = now_iso()
    replace_page(project, page)
    return {"ok": True, "pageId": page.id}


@app.post("/api/pages/{page_id}/expressions")
def create_expression(page_id: str, req: ExpressionCreateRequest):
    project, page = find_page(page_id)
    expr_id = next_id(f"{page.id}_expr", [e.id for e in page.expressions])
    expr = ExpressionBox(
        id=expr_id,
        pageId=page.id,
        bbox=clamp_bbox(req.bbox, page.width, page.height),
        order=len(page.expressions) + 1,
        status=req.status,
        candidateType="single_expression",
        createdBy="manual",
        history=[{"at": now_iso(), "action": "create_manual", "by": "user"}],
    )
    expr = refresh_expression(page, expr)
    page.expressions.append(expr)
    page.status = "need_review"
    replace_page(project, page)
    return expr


@app.patch("/api/expressions/{expression_id}")
def patch_expression(expression_id: str, req: ExpressionPatchRequest):
    project, page, expr = find_expression(expression_id)
    bbox_changed = req.bbox is not None
    if bbox_changed:
        expr.bbox = clamp_bbox(req.bbox, page.width, page.height)
        if expr.candidateType in ("noise", "fragment", "uncertain"):
            expr.candidateType = "single_expression"
        expr.history.append({"at": now_iso(), "action": "update_bbox", "by": "user", "payload": expr.bbox.model_dump()})
    if req.status is not None:
        expr.status = req.status
        expr.history.append({"at": now_iso(), "action": f"set_status_{req.status}", "by": "user"})
    expr.updatedAt = now_iso()
    expr = refresh_expression(page, expr)
    if bbox_changed:
        # Luôn tạo lại normalized_crohme.png theo bbox mới để nhận dạng & preview đồng bộ 100%.
        expr = normalize_page_expression(page, expr).expression
        if req.status is not None:
            expr.status = req.status
    for index, item in enumerate(page.expressions):
        if item.id == expression_id:
            page.expressions[index] = expr
    replace_page(project, page)
    return expr


def _save_expression(project: Project, page, updated: ExpressionBox) -> ExpressionBox:
    for index, item in enumerate(page.expressions):
        if item.id == updated.id:
            page.expressions[index] = updated
            break
    replace_page(project, page)
    return updated


@app.delete("/api/expressions/{expression_id}")
def delete_expression(expression_id: str):
    project, page, _ = find_expression(expression_id)
    removed = [e for e in page.expressions if e.id == expression_id]
    for expr in removed:
        remove_expression_files(expr)
    page.expressions = [e for e in page.expressions if e.id != expression_id]
    for idx, expr in enumerate(sorted(page.expressions, key=lambda e: e.order), start=1):
        expr.order = idx
    replace_page(project, page)
    return {"ok": True}


@app.post("/api/expressions/{expression_id}/accept")
def accept_expression(expression_id: str):
    return patch_expression(expression_id, ExpressionPatchRequest(status="accepted"))


@app.post("/api/expressions/{expression_id}/reject")
def reject_expression(expression_id: str):
    return patch_expression(expression_id, ExpressionPatchRequest(status="rejected"))


@app.post("/api/expressions/merge")
def merge_expressions(req: MergeRequest):
    project, page = find_page(req.pageId)
    selected = [e for e in page.expressions if e.id in req.expressionIds]
    if len(selected) < 2:
        raise HTTPException(status_code=400, detail="Cần chọn ít nhất 2 bbox để gộp")
    merged_id = next_id(f"{page.id}_expr", [e.id for e in page.expressions])
    merged = ExpressionBox(
        id=merged_id,
        pageId=page.id,
        bbox=union_bbox([e.bbox for e in selected]),
        order=min(e.order for e in selected),
        status="edited",
        candidateType="single_expression",
        createdBy="manual",
        history=[{"at": now_iso(), "action": "merge", "by": "user", "payload": {"from": req.expressionIds}}],
    )
    merged = refresh_expression(page, merged)
    page.expressions = [e for e in page.expressions if e.id not in req.expressionIds] + [merged]
    page.expressions.sort(key=lambda e: (e.order, e.bbox.y, e.bbox.x))
    for idx, expr in enumerate(page.expressions, start=1):
        expr.order = idx
    replace_page(project, page)
    return {"mergedExpression": merged, "removedExpressionIds": req.expressionIds}


@app.post("/api/expressions/{expression_id}/split")
def split_expression(expression_id: str, req: SplitRequest):
    project, page, expr = find_expression(expression_id)
    pos = min(0.9, max(0.1, req.position))
    b = expr.bbox
    if req.mode == "horizontal":
        first = b.model_copy(update={"height": b.height * pos})
        second = b.model_copy(update={"y": b.y + b.height * pos, "height": b.height * (1 - pos)})
    else:
        first = b.model_copy(update={"width": b.width * pos})
        second = b.model_copy(update={"x": b.x + b.width * pos, "width": b.width * (1 - pos)})
    created = []
    base_order = expr.order
    for idx, bbox in enumerate([first, second], start=1):
        new_expr = ExpressionBox(
            id=next_id(f"{page.id}_expr", [e.id for e in page.expressions] + [e.id for e in created]),
            pageId=page.id,
            bbox=clamp_bbox(bbox, page.width, page.height),
            order=base_order + idx - 1,
            status="edited",
            candidateType="single_expression",
            createdBy="manual",
            history=[{"at": now_iso(), "action": f"split_{req.mode}", "by": "user", "payload": {"from": expression_id}}],
        )
        created.append(refresh_expression(page, new_expr))
    page.expressions = [e for e in page.expressions if e.id != expression_id] + created
    page.expressions.sort(key=lambda e: (e.order, e.bbox.y, e.bbox.x))
    for idx, item in enumerate(page.expressions, start=1):
        item.order = idx
    replace_page(project, page)
    return {"createdExpressions": created, "removedExpressionId": expression_id}


@app.post("/api/pages/{page_id}/expressions/reorder")
def reorder(page_id: str, req: ReorderRequest):
    project, page = find_page(page_id)
    index = {expr_id: idx + 1 for idx, expr_id in enumerate(req.orderedExpressionIds)}
    for expr in page.expressions:
        expr.order = index.get(expr.id, expr.order)
    page.expressions.sort(key=lambda e: e.order)
    replace_page(project, page)
    return page.expressions


@app.post("/api/projects/{project_id}/export")
def export(project_id: str, req: ExportRequest):
    project = get_project(project_id)
    return {"downloadUrl": export_project(project, req.includeStatuses, req.includeCrops)}


@app.post("/api/expressions/{expression_id}/normalize")
def normalize_expression(expression_id: str):
    project, page, expr = find_expression(expression_id)
    result = normalize_page_expression(page, expr)
    _save_expression(project, page, result.expression)
    return {
        "expression": result.expression,
        "normalized_url": result.expression.normalizedUrl,
        "quality": result.expression.quality,
        "warnings": result.expression.warnings,
    }


@app.post("/api/pages/{page_id}/normalize-all")
def normalize_all(page_id: str, req: NormalizeAllRequest = NormalizeAllRequest()):
    project, page = find_page(page_id)
    normalized = []
    for index, expr in enumerate(page.expressions):
        if req.skip_noise and expr.candidateType in ("noise", "fragment"):
            continue
        if expr.status not in req.only_status:
            continue
        result = normalize_page_expression(page, expr)
        page.expressions[index] = result.expression
        normalized.append(result.expression)
    replace_page(project, page)
    return {"pageId": page.id, "normalized": normalized}


@app.post("/api/expressions/{expression_id}/recognize")
def recognize_expression(expression_id: str, req: RecognizeRequest | None = None):
    project, page, expr = find_expression(expression_id)
    model_key = (req.model if req else "m4").strip().lower()
    # Luôn chuẩn hóa lại từ bbox hiện tại để tuyệt đối không nhận dạng nhầm ảnh crop cũ.
    expr = normalize_page_expression(page, expr).expression
    _save_expression(project, page, expr)
    if expr.quality.emptyAfterNormalize:
        raise HTTPException(status_code=400, detail="Ảnh chuẩn CROHME rỗng. Hãy chỉnh bbox rồi thử lại.")
    expr = run_recognition(expr, model_key=model_key)
    _save_expression(project, page, expr)
    return {"expression": expr}


@app.post("/api/expressions/{expression_id}/compare")
def compare_expression_models(expression_id: str):
    """So sánh trực tiếp M4 (GAT 1L-4H) và M3 (PE sau GAT) trên cùng một ảnh crop đã chuẩn hóa."""
    project, page, expr = find_expression(expression_id)
    # Luôn chuẩn hóa lại từ bbox hiện tại để so sánh đúng vùng vừa kéo/scale.
    expr = normalize_page_expression(page, expr).expression
    _save_expression(project, page, expr)
    if expr.quality.emptyAfterNormalize:
        raise HTTPException(status_code=400, detail="Ảnh chuẩn CROHME rỗng. Hãy chỉnh bbox rồi thử lại.")
    image_path = static_to_path(expr.normalizedUrl)
    m4_res = recognize_image_direct(image_path, model_key="m4")
    m3_res = recognize_image_direct(image_path, model_key="m3")
    return {
        "expressionId": expr.id,
        "normalizedUrl": expr.normalizedUrl,
        "results": [m4_res, m3_res],
    }


@app.post("/api/pages/{page_id}/recognize-accepted")
def recognize_accepted(page_id: str, req: RecognizeRequest | None = None):
    project, page = find_page(page_id)
    model_key = (req.model if req else "m4").strip().lower()
    recognized = []
    for index, expr in enumerate(page.expressions):
        if expr.status in ("rejected", "noise") or expr.candidateType in ("noise", "fragment"):
            continue
        expr = normalize_page_expression(page, expr).expression
        if expr.quality.emptyAfterNormalize:
            page.expressions[index] = expr
            continue
        expr = run_recognition(expr, model_key=model_key)
        page.expressions[index] = expr
        if expr.latexStatus in ("ok", "syntax_error", "model_error"):
            recognized.append(expr)
    replace_page(project, page)
    return {"pageId": page.id, "recognized": recognized}


@app.patch("/api/expressions/{expression_id}/latex")
def update_latex(expression_id: str, req: LatexPatchRequest):
    project, page, expr = find_expression(expression_id)
    cleaned = clean_latex(req.latex_clean)
    validation = validate_latex_basic(cleaned)
    expr.latexClean = cleaned
    if expr.latexRaw is None:
        expr.latexRaw = cleaned
    expr.latexStatus = "manual" if req.manual_override else ("ok" if validation.ok else "syntax_error")
    expr.recognitionHistory.append(
        {
            "run_id": f"manual_{now_iso()}",
            "model_name": "manual",
            "input_image_path": expr.normalizedUrl,
            "latex_raw": expr.latexRaw,
            "latex_clean": cleaned,
            "status": expr.latexStatus,
            "error": validation.error,
            "created_at": now_iso(),
        }
    )
    expr.updatedAt = now_iso()
    return _save_expression(project, page, expr)


@app.post("/api/export/crohme-m4")
def export_crohme_m4(req: CrohmeM4ExportRequest):
    project = get_project(req.projectId) if req.projectId else list_projects()[0]
    return {"downloadUrl": export_crohme_m4_dataset(project, req.mode)}
