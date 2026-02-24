import os, zipfile, traceback
from pathlib import Path
import numpy as np
import pandas as pd

# ---------- CONFIG ----------
IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
RESIZE_FOR_CLASSICAL = (128, 128)
GLCM_DISTANCES = [1,2,4]
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]

# ---------- IMPORTS ----------
try:
    import cv2
    CV2 = True
except Exception:
    CV2 = False
    from PIL import Image

try:
    from skimage.feature import greycomatrix, greycoprops
    from skimage.color import rgb2gray, rgb2lab
    SKIMAGE = True
except Exception:
    SKIMAGE = False

try:
    from scipy import stats
    SCIPY = True
except Exception:
    SCIPY = False


# ---------- HELPERS ----------
def is_image(p: Path):
    return p.suffix.lower() in IMG_EXTS


def gather_images_recursive(root: Path):
    images = [p for p in root.rglob("*") if p.is_file() and is_image(p)]
    images = [p for p in images if "__MACOSX" not in str(p)]
    return sorted(images)


def read_image(path: Path):
    if CV2:
        arr = cv2.imread(str(path))
        if arr is None:
            raise IOError(f"cv2 failed to read {path}")
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return arr
    else:
        from PIL import Image
        return np.array(Image.open(path).convert("RGB"))


def get_label_path_for_image(img_path: Path) -> Path:
    candidate = img_path.with_suffix(".txt")
    if candidate.exists():
        return candidate

    parts = list(img_path.parts)
    for i, p in enumerate(parts):
        if p == "images":
            parts[i] = "labels"
            break
    else:
        return img_path.with_suffix(".txt")

    return Path(*parts).with_suffix(".txt")


def read_yolo_annotation_for_image(img_path: Path, img_w, img_h):
    txt_path = get_label_path_for_image(img_path)
    if not txt_path.exists():
        return []
    bboxes = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            xc = float(parts[1]); yc = float(parts[2])
            w = float(parts[3]); h = float(parts[4])
            x1 = int((xc - w/2) * img_w); y1 = int((yc - h/2) * img_h)
            x2 = int((xc + w/2) * img_w); y2 = int((yc + h/2) * img_h)
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(img_w-1, x2); y2 = min(img_h-1, y2)
            if x2 > x1 and y2 > y1:
                bboxes.append((cls, x1, y1, x2, y2))
    return bboxes


def crop_roi(img, bbox):
    x1, y1, x2, y2 = bbox
    return img[y1:y2+1, x1:x2+1]


# ---------- FEATURE FUNCTIONS ----------
def color_stats(img):
    out = {}
    for i, ch in enumerate(["R", "G", "B"]):
        vals = img[..., i].ravel().astype(np.float32)
        out[f"{ch}_mean"] = float(np.mean(vals))
        out[f"{ch}_std"] = float(np.std(vals))
        if SCIPY:
            out[f"{ch}_skew"] = float(stats.skew(vals))
            out[f"{ch}_kurtosis"] = float(stats.kurtosis(vals))
        else:
            out[f"{ch}_skew"] = 0.0
            out[f"{ch}_kurtosis"] = 0.0

    try:
        if SKIMAGE:
            lab = rgb2lab(img)
            L, a, b = lab[..., 0].ravel(), lab[..., 1].ravel(), lab[..., 2].ravel()
        elif CV2:
            lab = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2LAB)
            L, a, b = lab[..., 0].ravel(), lab[..., 1].ravel(), lab[..., 2].ravel()
        else:
            L = img[..., 0].ravel(); a = img[..., 1].ravel(); b = img[..., 2].ravel()

        for name, arr in zip(["L", "a", "b"], [L, a, b]):
            out[f"{name}_mean"] = float(np.mean(arr))
            out[f"{name}_std"] = float(np.std(arr))
            if SCIPY:
                out[f"{name}_skew"] = float(stats.skew(arr))
                out[f"{name}_kurtosis"] = float(stats.kurtosis(arr))
            else:
                out[f"{name}_skew"] = 0.0
                out[f"{name}_kurtosis"] = 0.0
    except:
        pass

    return out


def glcm_features(gray, distances=GLCM_DISTANCES, angles=GLCM_ANGLES, levels=256):
    d = {}
    if not SKIMAGE:
        d["glcm_contrast_mean"] = float(np.mean((gray.astype(np.float32) - gray.mean())**2))
        d["glcm_homogeneity_mean"] = float(np.mean(np.abs(np.diff(gray.astype(np.float32).ravel()))))
        d["glcm_correlation_mean"] = 0.0
        d["glcm_energy_mean"] = float(np.mean((gray/255.0)**2))
        d["glcm_entropy"] = float(-np.sum((gray/255.0)*np.log((gray/255.0)+1e-12)))
        d["glcm_contrast_std"] = 0.0
        d["glcm_homogeneity_std"] = 0.0
    else:
        gray_q = gray
        if gray_q.max() > levels-1:
            gray_q = (gray_q.astype(np.float32) / gray_q.max() * (levels-1)).astype(np.uint8)
        glcm = greycomatrix(gray_q, distances=distances, angles=angles, symmetric=True, normed=True)
        props = ["contrast", "homogeneity", "correlation", "energy"]
        for p in props:
            val = greycoprops(glcm, p)
            d[f"glcm_{p}_mean"] = float(np.mean(val))
            d[f"glcm_{p}_std"] = float(np.std(val))
        glcm_norm = glcm / (glcm.sum() + 1e-12)
        d["glcm_entropy"] = float(-np.sum(glcm_norm * np.log(glcm_norm + 1e-12)))

    return d


def process_all_images(dataset_root: Path):
    images = gather_images_recursive(dataset_root)
    records = []

    for img_path in images:
        img = read_image(img_path)
        h, w = img.shape[:2]

        bboxes = read_yolo_annotation_for_image(img_path, w, h)
        if len(bboxes) == 0:
            rois = [(-1, 0, 0, w-1, h-1)]
        else:
            rois = [(cls, x1, y1, x2, y2) for (cls,x1,y1,x2,y2) in bboxes]

        for (cls, x1, y1, x2, y2) in rois:
            roi = crop_roi(img, (x1, y1, x2, y2))
            if roi.size == 0:
                continue

            if CV2:
                roi_small = cv2.resize(roi, RESIZE_FOR_CLASSICAL)
            else:
                from PIL import Image
                roi_small = np.array(Image.fromarray(roi).resize(RESIZE_FOR_CLASSICAL))

            cstats = color_stats(roi_small)

            if SKIMAGE:
                gray = (rgb2gray(roi_small) * 255).astype(np.uint8)
            else:
                gray = (0.2989*roi_small[...,0] + 0.5870*roi_small[...,1] + 0.1140*roi_small[...,2]).astype(np.uint8)

            glcm = glcm_features(gray)

            rec = {
                "image_path": str(img_path),
                "bbox_x1": int(x1),
                "bbox_y1": int(y1),
                "bbox_x2": int(x2),
                "bbox_y2": int(y2),
                "class": int(cls)
            }

            rec.update(cstats)
            rec.update(glcm)
            records.append(rec)

    df = pd.DataFrame.from_records(records)
    return df