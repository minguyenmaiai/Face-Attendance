# lfw_prepare_lbph.py
# Chuẩn bị dữ liệu từ LFW cho LBPH: chia train/val/test (known) + sinh unknown, tiền xử lý 200x200.
import os, json, random
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
import tensorflow_datasets as tfds
# ================== CẤU HÌNH ==================
OUTPUT_ROOT = Path("lfw_lbph_data")   # thư mục output gốc
PEOPLE_MAX  = 30                      # tối đa số người (known)
# Số ảnh mỗi người cho từng tập:
PER_TRAIN   = 15
PER_VAL     = 5
PER_TEST    = 10                      # => tổng cần = 30 ảnh/người (phù hợp LFW)
VAL_UNKNOWN_TARGET  = 120             # số ảnh unknown cho val (để chọn ngưỡng)
TEST_UNKNOWN_TARGET = 300             # số ảnh unknown cho test
RANDOM_SEED = 42
# Tiền xử lý: chọn 1 trong 2 MODE: "center" (khuyên dùng cho LFW) hoặc "haar"
PREPROCESS_MODE = "center"            # "center" | "haar"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
HAAR_SCALE_FACTOR = 1.05
HAAR_MIN_NEIGHBORS = 3
HAAR_MIN_FACE = (40, 40)              # nới lỏng để ít bỏ ảnh hơn
# ================== HÀM TIỆN ÍCH ==================
def ensure(p: Path):
    p.mkdir(parents=True, exist_ok=True)
def preprocess_face_center(img_rgb: np.ndarray) -> np.ndarray:
    """
    Dùng center-crop hình vuông lớn nhất (LFW đã căn chỉnh khá tốt),
    sau đó grayscale + equalize + resize 200x200.
    """
    h, w, _ = img_rgb.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = img_rgb[y0:y0+side, x0:x0+side]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA)
    return gray
def preprocess_face_haar(img_rgb: np.ndarray, detector: cv2.CascadeClassifier) -> np.ndarray | None:
    """
    Dùng HaarCascade: detect mặt lớn nhất, rồi grayscale + equalize + resize 200x200.
    Trả về None nếu không phát hiện được mặt.
    """
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray, scaleFactor=HAAR_SCALE_FACTOR, minNeighbors=HAAR_MIN_NEIGHBORS, minSize=HAAR_MIN_FACE
    )
    if len(faces) == 0:
        return None
    x, y, w, h = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)[0]
    roi = gray[y:y+h, x:x+w]
    roi = cv2.equalizeHist(roi)
    roi = cv2.resize(roi, (200, 200), interpolation=cv2.INTER_AREA)
    return roi
def save_img(img_gray_200: np.ndarray, out_path: Path):
    ensure(out_path.parent)
    cv2.imwrite(str(out_path), img_gray_200)
# ================== TẢI & THỐNG KÊ LFW ==================
def load_lfw_counts():
    ds = tfds.load('lfw', split='train', as_supervised=False)
    cnt = defaultdict(int)
    for ex in tfds.as_numpy(ds):
        cnt[ex['label'].decode()] += 1
    return cnt
def gather_images_for(names_set: set[str]) -> dict[str, list[np.ndarray]]:
    ds = tfds.load('lfw', split='train', as_supervised=False)
    buckets = {name: [] for name in names_set}
    for ex in tfds.as_numpy(ds):
        name = ex['label'].decode()
        if name in buckets:
            buckets[name].append(ex['image'])
    return buckets
# ================== MAIN ==================
def main():
    random.seed(RANDOM_SEED)
    print(" Đang tải thống kê LFW...")
    label_count = load_lfw_counts()
    needed_per_person = PER_TRAIN + PER_VAL + PER_TEST  # 30 ảnh/người
    eligible = [name for name, c in label_count.items() if c >= needed_per_person]
    eligible.sort(key=lambda k: label_count[k], reverse=True)
    selected_people = eligible[:PEOPLE_MAX]
    print(f"Chọn {len(selected_people)} người (mỗi người ≥ {needed_per_person} ảnh).")
    # Ánh xạ tên → ID số (10001, 10002, ...)
    mapping = {name: (10001 + i) for i, name in enumerate(selected_people)}
    # Chuẩn bị detector (nếu dùng haar)
    detector = None
    if PREPROCESS_MODE == "haar":
        detector = cv2.CascadeClassifier(CASCADE_PATH)
    # Gom ảnh theo người
    print(" Đang gom ảnh theo từng người...")
    per_person_images = gather_images_for(set(selected_people))
    # Xử lý KNOWN: chia train/val/test
    train_saved = val_saved = test_saved = 0
    skipped_known = 0
    for name in selected_people:
        imgs = per_person_images[name]
        random.shuffle(imgs)
        # Lấy đúng số lượng cần
        imgs = imgs[:needed_per_person]
        processed: list[np.ndarray] = []
        for arr in imgs:
            if PREPROCESS_MODE == "center":
                face = preprocess_face_center(arr)
            else:
                face = preprocess_face_haar(arr, detector)
                if face is None:
                    skipped_known += 1
                    continue
            processed.append(face)
        # Kiểm tra đủ ảnh sau tiền xử lý
        if len(processed) < needed_per_person:
            print(f"  {name}: sau tiền xử lý chỉ còn {len(processed)}/{needed_per_person}. Vẫn tiếp tục (thiếu ảnh).")
        pid = mapping[name]
        # Chia theo thứ tự sau khi shuffle
        train_set = processed[:PER_TRAIN]
        val_set   = processed[PER_TRAIN:PER_TRAIN+PER_VAL]
        test_set  = processed[PER_TRAIN+PER_VAL:PER_TRAIN+PER_VAL+PER_TEST]
        # Lưu
        for i, face in enumerate(train_set, 1):
            out = OUTPUT_ROOT / "train" / str(pid) / f"{pid}_train_{i:04d}.jpg"
            save_img(face, out); train_saved += 1
        for i, face in enumerate(val_set, 1):
            out = OUTPUT_ROOT / "val" / "known" / str(pid) / f"{pid}_val_{i:04d}.jpg"
            save_img(face, out); val_saved += 1
        for i, face in enumerate(test_set, 1):
            out = OUTPUT_ROOT / "test" / "known" / str(pid) / f"{pid}_test_{i:04d}.jpg"
            save_img(face, out); test_saved += 1
    # Xử lý UNKNOWN: lấy từ các người KHÔNG nằm trong selected_people
    print("Đang tạo unknown cho val/test...")
    unknown_names = [n for n in label_count.keys() if n not in selected_people]
    val_unknown = test_unknown = 0
    skipped_unknown = 0
    # Duyệt toàn bộ dataset lần nữa, bốc ảnh unknown
    ds = tfds.load('lfw', split='train', as_supervised=False)
    for ex in tfds.as_numpy(ds):
        if val_unknown >= VAL_UNKNOWN_TARGET and test_unknown >= TEST_UNKNOWN_TARGET:
            break
        name = ex['label'].decode()
        if name in selected_people:
            continue
        img = ex['image']
        if PREPROCESS_MODE == "center":
            face = preprocess_face_center(img)
        else:
            face = preprocess_face_haar(img, detector)
            if face is None:
                skipped_unknown += 1
                continue
        if val_unknown < VAL_UNKNOWN_TARGET:
            out = OUTPUT_ROOT / "val" / "unknown" / f"u_val_{val_unknown+1:05d}.jpg"
            save_img(face, out); val_unknown += 1
        elif test_unknown < TEST_UNKNOWN_TARGET:
            out = OUTPUT_ROOT / "test" / "unknown" / f"u_test_{test_unknown+1:05d}.jpg"
            save_img(face, out); test_unknown += 1
    # Lưu mapping
    ensure(OUTPUT_ROOT)
    with open(OUTPUT_ROOT / "mapping_name_to_id.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    # Tóm tắt
    print("\n================= TÓM TẮT =================")
    print(f"Người đã chọn (known): {len(mapping)}")
    print(f"Ảnh KNOWN - train: {train_saved}, val: {val_saved}, test: {test_saved}")
    print(f"Ảnh UNKNOWN - val: {val_unknown}, test: {test_unknown}")
    if PREPROCESS_MODE == 'haar':
        print(f"Bỏ KNOWN (không thấy mặt): {skipped_known}, bỏ UNKNOWN: {skipped_unknown}")
    print(f"Output root: {OUTPUT_ROOT.resolve()}")
    print("Cây thư mục:\n")
    print("""lfw_lbph_data/
├─ mapping_name_to_id.json
├─ train/
│  └─ <ID số>/*.jpg
├─ val/
│  ├─ known/<ID số>/*.jpg
│  └─ unknown/*.jpg
└─ test/
   ├─ known/<ID số>/*.jpg
   └─ unknown/*.jpg
""")
if __name__ == "__main__":
    main()

