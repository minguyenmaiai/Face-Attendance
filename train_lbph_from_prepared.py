# train_lbph_from_prepared.py
import cv2, numpy as np
from pathlib import Path
TRAIN_ROOT = Path("lfw_lbph_data/train")   # mỗi thư mục con = ID số
MODEL_OUT  = "Trainner.yml"
faces, labels = [], []
for person_dir in sorted([d for d in TRAIN_ROOT.iterdir() if d.is_dir()]):
    lid = int(person_dir.name)
    for p in person_dir.glob("*.*"):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        if img.shape != (200, 200):
            img = cv2.resize(img, (200,200))
        faces.append(img); labels.append(lid)
if not faces: raise SystemExit("Không có ảnh train.")
rec = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
rec.train(faces, np.array(labels, np.int32))
rec.write(MODEL_OUT)
print(f"Saved {MODEL_OUT} | images={len(faces)} | persons={len(set(labels))}")

