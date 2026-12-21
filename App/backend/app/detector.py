from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import BBox, ExpressionQuality
from .storage import clamp_bbox


@dataclass
class ExpressionCandidate:
    bbox: BBox
    quality: ExpressionQuality
    candidate_type: str
    status: str
    warnings: list[str]


def is_already_crohme_dark_bg(gray: np.ndarray) -> bool:
    """Nhận diện ảnh đã ở chuẩn CROHME (nền đen, nét trắng) để tránh xử lý khử nền thừa."""
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return float(np.mean(border)) < 40.0 and float(np.mean(gray < 30)) > 0.65


def preprocess_paper_to_binary_bow(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Khử bóng đổ/nền không đều trên giấy trắng mà KHÔNG dùng CLAHE để tránh khuếch đại chữ mặt sau."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if is_already_crohme_dark_bg(gray):
        binary_inv = np.where(gray > 20, 255, 0).astype(np.uint8)
        cleaned = 255 - gray
        return gray, cleaned, binary_inv

    h, w = gray.shape[:2]
    sigma = max(25, min(h, w) // 20)
    background = cv2.GaussianBlur(gray, (0, 0), sigma)
    corrected = cv2.divide(gray, background, scale=255)
    cleaned = cv2.GaussianBlur(corrected, (3, 3), 0)

    # Adaptive threshold với C=22 giúp loại bỏ chữ mờ xuyên thấu và nhiễu nền giấy.
    binary_bow = cv2.adaptiveThreshold(
        cleaned,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        41,
        22,
    )
    # Kết hợp ngưỡng Otsu trên ảnh đã khử nền để loại sạch bóng đổ rộng và mực in mờ.
    _, otsu = cv2.threshold(cleaned, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_otsu = otsu == 0
    if np.count_nonzero(ink_otsu) > 0:
        p_ink = float(np.percentile(cleaned[ink_otsu], 75))
        thresh_val = min(215.0, max(165.0, p_ink + 35.0))
        binary_bow = np.where((binary_bow == 0) & (cleaned < thresh_val), 0, 255).astype(np.uint8)

    if np.mean(binary_bow == 0) > 0.5:
        binary_bow = 255 - binary_bow
    binary_inv = 255 - binary_bow
    return gray, cleaned, binary_inv


def preprocess_page_for_detection(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return preprocess_paper_to_binary_bow(image_bgr)


def _filter_clean_components(binary_inv: np.ndarray) -> tuple[np.ndarray, list[BBox]]:
    height, width = binary_inv.shape[:2]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary_inv, 8)
    clean_inv = np.zeros_like(binary_inv)
    boxes: list[BBox] = []
    min_area = max(25, int(height * width * 0.000012))

    for idx in range(1, len(stats)):
        x, y, w, h, area = stats[idx]
        if area < min_area or (w < 4 and h < 4):
            continue
        if area > width * height * 0.14:
            continue
        aspect = w / max(1, h)
        if aspect > 22 and h < 30:
            continue
        if aspect < 0.045 and w < 30:
            continue
        # Loại bỏ nét viền giấy / mép bàn chạm sát biên ảnh
        touches = x <= 3 or y <= 3 or x + w >= width - 3 or y + h >= height - 3
        if touches and (w > width * 0.22 or h > height * 0.22 or area < 160 or aspect > 6 or aspect < 0.15):
            continue
        clean_inv[labels == idx] = 255
        boxes.append(BBox(x=float(x), y=float(y), width=float(w), height=float(h)))
    return clean_inv, boxes


def connected_component_boxes(binary_inv: np.ndarray) -> list[BBox]:
    _, boxes = _filter_clean_components(binary_inv)
    return boxes


def detect_expression_candidates(
    page_id: str, image_bgr: np.ndarray
) -> tuple[list[ExpressionCandidate], np.ndarray, np.ndarray, list[BBox]]:
    gray, cleaned, binary_inv = preprocess_paper_to_binary_bow(image_bgr)
    if is_already_crohme_dark_bg(gray):
        h, w = gray.shape[:2]
        nz = cv2.findNonZero(binary_inv)
        if nz is not None:
            sx, sy, sw, sh = cv2.boundingRect(nz)
            pad = 8
            box = clamp_bbox(BBox(x=sx - pad, y=sy - pad, width=sw + pad * 2, height=sh + pad * 2), w, h)
        else:
            box = BBox(x=0.0, y=0.0, width=float(w), height=float(h))
        cand = _classify_candidate(box, binary_inv, [box], is_crohme_single=True)
        return [cand], cleaned, binary_inv, [box]

    clean_inv, comp_boxes = _filter_clean_components(binary_inv)
    expr_boxes = _group_formula_lines(clean_inv, comp_boxes)
    candidates = [_classify_candidate(box, clean_inv, comp_boxes) for box in expr_boxes]
    return candidates, cleaned, clean_inv, comp_boxes


def _group_formula_lines(clean_inv: np.ndarray, comp_boxes: list[BBox]) -> list[BBox]:
    """Gom các thành phần liên thông thành từng dòng/biểu thức bằng morphological dilation theo trục ngang."""
    if not comp_boxes:
        return []
    h_img, w_img = clean_inv.shape[:2]

    # Độ giãn ngang vừa đủ để nối qua khoảng trắng dấu '=', '+', '-' nhưng hạn chế dính sang biểu thức xa.
    median_h = float(np.median([b.height for b in comp_boxes]))
    kx = max(55, min(140, int(max(w_img * 0.065, median_h * 1.9))))
    ky = max(5, min(11, int(h_img * 0.008)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    dilated = cv2.dilate(clean_inv, kernel, iterations=1)

    _, _, dstats, _ = cv2.connectedComponentsWithStats(dilated, 8)
    line_boxes: list[list[int]] = []
    for x, y, w, h, _ in dstats[1:]:
        if w < 24 or h < 18:
            continue
        ink = int(np.count_nonzero(clean_inv[y : y + h, x : x + w]))
        if ink < 180:
            continue
        line_boxes.append([int(x), int(y), int(w), int(h)])

    if not line_boxes:
        return []

    # Gộp các cụm xếp chồng thuộc cùng một biểu thức (cận tích phân, tử/mẫu phân số, cận tổng)
    # mà KHÔNG gộp nhầm 2 dòng công thức riêng biệt.
    line_boxes.sort(key=lambda b: (b[1], b[0]))
    merged: list[list[int]] = []
    for b in line_boxes:
        bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
        placed = False
        for m in merged:
            mx1, my1, mx2, my2 = m[0], m[1], m[0] + m[2], m[1] + m[3]
            ov_x = max(0, min(bx2, mx2) - max(bx1, mx1))
            ov_y = min(by2, my2) - max(by1, my1)
            min_w = max(1, min(b[2], m[2]))
            min_h = max(1, min(b[3], m[3]))
            gap_y = max(by1 - my2, my1 - by2)

            same_line_y = ov_y > 0.35 * min_h and ov_x > 0
            # Chỉ gộp dọc khi 1 phần là mảnh nhỏ/cận (rộng nhỏ hơn nhiều) nằm ngay trên/dưới thân chính.
            is_stacked_part = (
                (ov_x / min_w > 0.5)
                and (gap_y <= 34)
                and (min_w < max(260, int(w_img * 0.16)) or min_h < 85)
                and not (b[2] > w_img * 0.32 and m[2] > w_img * 0.32)
            )
            if same_line_y or is_stacked_part:
                nx1, ny1 = min(bx1, mx1), min(by1, my1)
                nx2, ny2 = max(bx2, mx2), max(by2, my2)
                m[0], m[1], m[2], m[3] = nx1, ny1, nx2 - nx1, ny2 - ny1
                placed = True
                break
        if not placed:
            merged.append(b)

    # Cắt sát lại vào pixel mực thật + padding nhỏ thoáng.
    final_boxes: list[BBox] = []
    for x, y, w, h in merged:
        sub = clean_inv[y : y + h, x : x + w]
        nz = cv2.findNonZero(sub)
        if nz is None:
            continue
        sx, sy, sw, sh = cv2.boundingRect(nz)
        pad = 12
        final_boxes.append(
            clamp_bbox(
                BBox(x=float(x + sx - pad), y=float(y + sy - pad), width=float(sw + pad * 2), height=float(sh + pad * 2)),
                w_img,
                h_img,
            )
        )

    final_boxes.sort(key=lambda b: (round((b.y + b.height / 2) / 60.0), b.x))
    return final_boxes


def _classify_candidate(
    box: BBox,
    binary_inv: np.ndarray,
    comp_boxes: list[BBox],
    is_crohme_single: bool = False,
) -> ExpressionCandidate:
    h_img, w_img = binary_inv.shape[:2]
    x, y, w, h = map(int, [box.x, box.y, box.width, box.height])
    crop = binary_inv[y : y + h, x : x + w]
    foreground_ratio = float(np.count_nonzero(crop)) / max(1, crop.size)
    aspect = box.width / max(1.0, box.height)
    touch = (
        not is_crohme_single
        and (box.x <= 3 or box.y <= 3 or box.x + box.width >= w_img - 3 or box.y + box.height >= h_img - 3)
    )
    component_count = sum(_inside(c, box) for c in comp_boxes)
    warnings: list[str] = []

    if box.width * box.height < 0.0001 * w_img * h_img or box.width < 12 or box.height < 12:
        warnings.append("TOO_SMALL")
    if foreground_ratio < 0.005:
        warnings.extend(["LOW_FOREGROUND_RATIO", "POSSIBLE_NOISE"])
    if foreground_ratio > 0.35:
        warnings.append("HIGH_FOREGROUND_RATIO")
    if touch:
        warnings.append("TOUCH_BORDER")
    if aspect > 35 and box.height < 25:
        warnings.append("POSSIBLE_RULE_LINE")
    if not is_crohme_single and _is_multiline(crop, box):
        warnings.append("MULTILINE_BLOCK_SUGGEST_SPLIT_H")

    candidate_type = "single_expression"
    status = "auto_detected"
    if "POSSIBLE_RULE_LINE" in warnings or "POSSIBLE_NOISE" in warnings:
        candidate_type = "noise"
        status = "noise"
    elif not is_crohme_single and component_count <= 1 and (box.width < 48 or box.height < 36):
        candidate_type = "fragment"
        status = "fragment"
        warnings.append("FRAGMENT")
    elif "MULTILINE_BLOCK_SUGGEST_SPLIT_H" in warnings:
        candidate_type = "multiline_block"
        status = "need_review"
    elif warnings and not is_crohme_single:
        candidate_type = "uncertain"
        status = "need_review"

    quality = ExpressionQuality(
        foregroundRatio=round(foreground_ratio, 4),
        aspectRatio=round(aspect, 3),
        touchBorder=touch,
        maybeMultipleExpressions=candidate_type == "multiline_block",
        maybeNoise=candidate_type == "noise",
        tooSmall="TOO_SMALL" in warnings,
        tooLarge=box.width * box.height > w_img * h_img * 0.5,
        componentCount=component_count,
        isMultiline=candidate_type == "multiline_block",
        isFragment=candidate_type == "fragment",
        warnings=sorted(set(warnings)),
    )
    return ExpressionCandidate(box, quality, candidate_type, status, quality.warnings)


def _is_multiline(crop: np.ndarray, box: BBox) -> bool:
    """Phát hiện block thật sự chứa >=2 dòng rời nhau (tránh nhầm phân số/tích phân đơn)."""
    if box.height < 210 or crop.shape[0] < 180 or crop.shape[1] < 160:
        return False
    projection = np.count_nonzero(crop, axis=1).astype(np.float32)
    peak = float(projection.max(initial=0))
    if peak <= 0:
        return False
    projection = cv2.GaussianBlur(projection.reshape(-1, 1), (1, 11), 0).ravel()
    # Chỉ tách khi tồn tại dải trắng thật rộng (>= 12px) giữa 2 dải mực dày.
    active = projection > max(3.0, peak * 0.08)
    runs: list[tuple[int, int]] = []
    start = None
    for idx, value in enumerate(active):
        if value and start is None:
            start = idx
        if not value and start is not None:
            if idx - start >= 24:
                runs.append((start, idx))
            start = None
    if start is not None and len(active) - start >= 24:
        runs.append((start, len(active)))
    if len(runs) < 2:
        return False
    # Kiểm tra khoảng cách trống giữa 2 run chính và xác nhận không chỉ là phần tử nhỏ trên/dưới
    wide_runs = [r for r in runs if (r[1] - r[0]) >= 30]
    if len(wide_runs) < 2:
        return False
    gap = wide_runs[1][0] - wide_runs[0][1]
    return gap >= 16


def _inside(inner: BBox, outer: BBox) -> bool:
    cx = inner.x + inner.width / 2
    cy = inner.y + inner.height / 2
    return outer.x <= cx <= outer.x + outer.width and outer.y <= cy <= outer.y + outer.height
