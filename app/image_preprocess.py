"""Optional photo preprocessing: Hough deskew and soft Gaussian illumination normalization."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def preprocess_score_image(src_path: Path, dst_path: Path) -> dict:
    """Deskew and normalize uneven lighting on a photographed sheet music page."""
    img = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {src_path}")

    # 1. Estimate skew angle via Hough lines on horizontal edges
    edges = cv2.Canny(img, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 1800.0,
        threshold=120,
        minLineLength=max(80, img.shape[1] // 8),
        maxLineGap=20,
    )
    angles: list[float] = []
    if lines is not None:
        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = line
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) > abs(dy) * 3:
                ang = float(np.degrees(np.arctan2(dy, dx)))
                if abs(ang) <= 15.0:
                    angles.append(ang)

    skew_deg = float(np.median(angles)) if len(angles) >= 3 else 0.0
    if abs(skew_deg) >= 0.15:
        h, w = img.shape
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), skew_deg, 1.0)
        img = cv2.warpAffine(
            img,
            mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )

    # 2. Soft Gaussian background division (preserves grayscale anti-aliasing)
    blur_k = max(31, (min(img.shape[:2]) // 20) | 1)
    bg = cv2.GaussianBlur(img.astype(np.float32), (blur_k, blur_k), 0)
    bg = np.clip(bg, 1.0, 255.0)
    norm = np.clip((img.astype(np.float32) / bg) * 245.0, 0, 255).astype(np.uint8)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_path), norm)
    return {"skew_deg": round(skew_deg, 2), "output_path": str(dst_path)}
