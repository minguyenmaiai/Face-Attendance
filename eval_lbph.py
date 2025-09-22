#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_lbph_full.py
Chạy đầy đủ quy trình đánh giá LBPH trong 1 lệnh:
1) (Nếu không truyền --threshold) Auto-threshold trên VAL để đạt FAR ≈ target (mặc định 1%)
2) Cố định ngưỡng và đánh giá trên TEST
3) Xuất báo cáo JSON + CSV (log từng ảnh)
Cấu trúc dữ liệu (data-root):
  <data-root>/
    val/
      known/<ID số>/*.jpg
      unknown/*.jpg
    test/
      known/<ID số>/*.jpg
      unknown/*.jpg
Chỉ số xuất:
- Accuracy (trộn known + unknown)
- FAR (False Accept Rate, lỗi loại 1, trên unknown)
- FRR (False Reject Rate, lỗi loại 2, trên known)
- Top-1 (đúng ID trên known)
- MIR (Misidentification Rate, gán nhầm ID trên known)
"""
from __future__ import annotations
import os, csv, json, argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ---------- Utils ----------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
def list_images_flat(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
def list_images_labeled(root: Path) -> List[Tuple[int, Path]]:
    """Đọc root/<label_id>/*.jpg (label_id bắt buộc là số)."""
    items: List[Tuple[int, Path]] = []
    if not root.exists():
        return items
    for d in sorted([x for x in root.iterdir() if x.is_dir()]):
        try:
            lid = int(d.name)
        except ValueError:
            raise ValueError(f"Folder '{d.name}' không phải ID số. Đặt known theo ID số (vd 10001).")
        for img in list_images_flat(d):
            items.append((lid, img))
    return items
def save_json(path: Path, obj):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
def save_csv(rows: List[Dict], path: Path):
    if not rows:
        return
    ensure_dir(path.parent)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
# ---------- LBPH wrapper ----------
class LBPHWrapper:
    def __init__(self, model_path: str, cascade: Optional[str] = None):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Không thấy LBPH model: {model_path}")
        self.rec = cv2.face.LBPHFaceRecognizer_create()
        self.rec.read(model_path)
        if cascade is None:
            cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.det = cv2.CascadeClassifier(cascade)
    def _detect_biggest_face(self, gray: np.ndarray) -> Optional[np.ndarray]:
        faces = self.det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
        if len(faces) == 0:
            return None
        x,y,w,h = sorted(faces, key=lambda b:b[2]*b[3], reverse=True)[0]
        return gray[y:y+h, x:x+w]
    def predict_distance(self, img_path: Path) -> Tuple[int, float]:
        """
        Trả về (label_pred, distance).
        - Nếu không thấy mặt → distance = +inf để bị Reject.
        - LBPH: distance THẤP hơn → giống hơn.
        """
        img = cv2.imread(str(img_path))
        if img is None:
            return -1, float("inf")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        roi = self._detect_biggest_face(gray)
        if roi is None:
            return -1, float("inf")
        roi = cv2.resize(roi, (200,200))
        label, dist = self.rec.predict(roi)
        return int(label), float(dist)
# ---------- Đánh giá theo ngưỡng ----------
def evaluate_split(
    model: LBPHWrapper,
    known_items: List[Tuple[int, Path]],
    unknown_imgs: List[Path],
    threshold: float,
    tag: str
) -> Tuple[List[Dict], Dict[str, float]]:
    """
    Trả về:
      records: log từng ảnh (để CSV)
      metrics: chỉ số + đếm chi tiết
    """
    records: List[Dict] = []
    # Known
    K = len(known_items)
    tp_known = 0
    false_reject = 0
    misidentify = 0
    for gt, img in known_items:
        pred, dist = model.predict_distance(img)
        accept = dist <= threshold
        if accept and pred == gt:
            tp_known += 1
            flag = "CORRECT_KNOWN"
        elif not accept:
            false_reject += 1
            flag = "FALSE_REJECT"   # Lỗi loại 2
        else:
            misidentify += 1
            flag = "MISIDENTIFY"    # gán nhầm ID (tính riêng MIR)
        records.append({
            "split": tag, "is_known": 1, "img": str(img),
            "gt_label": gt, "pred_label": pred if accept else "Unknown",
            "distance": dist, "accept": int(accept), "flag": flag
        })
    # Unknown
    U = len(unknown_imgs)
    false_accept = 0
    true_negative = 0
    for img in unknown_imgs:
        pred, dist = model.predict_distance(img)
        accept = dist <= threshold
        if accept:
            false_accept += 1       # Lỗi loại 1
            flag = "FALSE_ACCEPT"
        else:
            true_negative += 1
            flag = "TRUE_NEGATIVE"
        records.append({
            "split": tag, "is_known": 0, "img": str(img),
            "gt_label": "", "pred_label": pred if accept else "Unknown",
            "distance": dist, "accept": int(accept), "flag": flag
        })
    # Metrics
    top1 = tp_known / K if K else 0.0
    far  = false_accept / U if U else 0.0
    frr  = false_reject / K if K else 0.0
    mir  = misidentify / K if K else 0.0
    acc  = (tp_known + true_negative) / (K + U) if (K+U) else 0.0
    metrics = {
        "threshold": threshold,
        "num_known": K,
        "num_unknown": U,
        "tp_known": tp_known,
        "false_reject_known": false_reject,
        "misidentify_known": misidentify,
        "true_negative_unknown": true_negative,
        "false_accept_unknown": false_accept,
        "top1": round(top1, 6),
        "far": round(far, 6),
        "frr": round(frr, 6),
        "mir": round(mir, 6),
        "accuracy": round(acc, 6),
    }
    return records, metrics
# ---------- Auto-threshold trên VAL ----------
def choose_threshold_from_val(
    model: LBPHWrapper,
    val_known: List[Tuple[int, Path]],
    val_unknown: List[Path],
    target_far: float
) -> Tuple[float, Dict[str, float]]:
    """
    Chọn T theo phân vị target_far của phân phối distance_unknown trên VAL.
    Sau đó, ước lượng metrics trên VAL tại đúng T để báo kèm.
    """
    d_unknown = []
    for img in val_unknown:
        _, dist = model.predict_distance(img)
        d_unknown.append(dist)
    if len(d_unknown) == 0:
        return 60.0, {"note": "Không có ảnh val/unknown, dùng threshold=60.0 mặc định."}
    d_unknown = np.array(d_unknown, dtype=float)
    q = min(max(float(target_far), 0.0), 1.0)
    T = float(np.nanquantile(d_unknown, q, method="nearest"))
    if not np.isfinite(T):
        T = 60.0
    # Đánh giá tham khảo trên VAL
    rec_val, met_val = evaluate_split(model, val_known, val_unknown, threshold=T, tag="val")
    return T, {"val_metrics_at_chosen_T": met_val}
# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description="Full LBPH eval: auto-threshold on VAL -> evaluate TEST.")
    ap.add_argument("--data-root", required=True, help="Thư mục gốc có val/ và test/")
    ap.add_argument("--lbph-model", required=True, help="Đường dẫn model LBPH .yml")
    ap.add_argument("--target-far", type=float, default=0.01, help="FAR mục tiêu để chọn ngưỡng (mặc định 0.01 = 1%)")
    ap.add_argument("--threshold", type=float, default=None, help="Nếu set thì bỏ qua auto-threshold và dùng ngưỡng này")
    ap.add_argument("--out", default="out_lbph_full", help="Thư mục lưu báo cáo")
    args = ap.parse_args()
    root = Path(args.data_root)
    val_known_dir = root / "val" / "known"
    val_unknown_dir = root / "val" / "unknown"
    test_known_dir = root / "test" / "known"
    test_unknown_dir = root / "test" / "unknown"
    # Nạp dữ liệu TEST (bắt buộc phải có)
    test_known = list_images_labeled(test_known_dir)
    test_unknown = list_images_flat(test_unknown_dir)
    if len(test_known) == 0 and len(test_unknown) == 0:
        raise RuntimeError("Không tìm thấy dữ liệu TEST (test/known, test/unknown).")
    model = LBPHWrapper(args.lbph_model)
    meta = {}
    T = args.threshold
    # Auto threshold nếu không set thủ công
    if T is None:
        val_known = list_images_labeled(val_known_dir)
        val_unknown = list_images_flat(val_unknown_dir)
        if len(val_known) == 0 or len(val_unknown) == 0:
            raise RuntimeError("Auto-threshold cần val/known và val/unknown (không rỗng). "
                               "Hoặc truyền --threshold để bỏ qua bước chọn ngưỡng.")
        T, info = choose_threshold_from_val(model, val_known, val_unknown, target_far=args.target_far)
        meta["auto_threshold"] = {"target_far": args.target_far, "chosen_threshold": T, **info}
    # Đánh giá TEST với ngưỡng T
    rec_test, met_test = evaluate_split(model, test_known, test_unknown, threshold=T, tag="test")
    # Lưu báo cáo
    outdir = Path(args.out); ensure_dir(outdir)
    save_csv(rec_test, outdir / "samples_test.csv")
    save_json(outdir / "metrics.json", {"threshold": T, "test": met_test, **meta})
    with open(outdir / "chosen_threshold.txt", "w", encoding="utf-8") as f:
        f.write(str(T))
    # In tóm tắt
    print("\n=== LBPH Evaluation (TEST) ===")
    print(f"Threshold: {T:.4f}")
    for k in [
        "num_known","num_unknown","tp_known","false_reject_known","misidentify_known",
        "true_negative_unknown","false_accept_unknown","top1","far","frr","mir","accuracy"
    ]:
        print(f"{k:>22}: {met_test[k]}")
    print(f"\nBáo cáo đã lưu tại: {outdir}\n - metrics.json\n - samples_test.csv\n - chosen_threshold.txt")
if __name__ == "__main__":
    main()

