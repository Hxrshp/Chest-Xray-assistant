import io
import sys
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from grayscale import convert_to_grayscale, is_grayscale_image

MIN_DIM = 128


def _trim_uniform_borders(rgb_uint8):
    """Trim uniform black/white letterboxing margins around an X-ray scan."""
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    row_std = gray.std(axis=1)
    row_mean = gray.mean(axis=1)
    col_std = gray.std(axis=0)
    col_mean = gray.mean(axis=0)

    r_idx = np.where((row_std > 6.0) & (row_mean > 8.0) & (row_mean < 247.0))[0]
    c_idx = np.where((col_std > 6.0) & (col_mean > 8.0) & (col_mean < 247.0))[0]
    if len(r_idx) == 0 or len(c_idx) == 0:
        return rgb_uint8, False

    y0, y1 = int(r_idx[0]), int(r_idx[-1]) + 1
    x0, x1 = int(c_idx[0]), int(c_idx[-1]) + 1
    h, w = gray.shape
    if (y1 - y0) < MIN_DIM or (x1 - x0) < MIN_DIM:
        return rgb_uint8, False

    trimmed = (y0 > 2 or y1 < h - 2 or x0 > 2 or x1 < w - 2)
    return rgb_uint8[y0:y1, x0:x1], trimmed


def _is_multicolor_photo(rgb_uint8):
    """Distinguish multi-color photographs from grayscale or single-tint (e.g. blue-tone) X-rays."""
    small = cv2.resize(rgb_uint8, (256, 256), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma_std = float(np.hypot(lab[:, :, 1].std(), lab[:, :, 2].std()))
    if chroma_std > 22.0:
        return True

    r = small[:, :, 0].ravel().astype(np.float32)
    g = small[:, :, 1].ravel().astype(np.float32)
    b = small[:, :, 2].ravel().astype(np.float32)
    c_rg = float(np.corrcoef(r, g)[0, 1]) if r.std() > 1.0 and g.std() > 1.0 else 1.0
    c_gb = float(np.corrcoef(g, b)[0, 1]) if g.std() > 1.0 and b.std() > 1.0 else 1.0
    c_rb = float(np.corrcoef(r, b)[0, 1]) if r.std() > 1.0 and b.std() > 1.0 else 1.0
    min_corr = min(c_rg, c_gb, c_rb)

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    sat_mask = (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 30)
    sat_frac = float(sat_mask.mean())

    if min_corr < 0.80 and sat_frac > 0.10:
        return True

    if sat_mask.sum() > 50:
        hues = hsv[:, :, 0][sat_mask]
        hist, _ = np.histogram(hues, bins=6, range=(0, 180))
        active_hue_bins = int((hist > 0.08 * sat_mask.sum()).sum())
    else:
        active_hue_bins = 0

    if active_hue_bins >= 2 and sat_frac > 0.15 and chroma_std > 12.0:
        return True

    return False


def _has_xray_structure(gray_uint8):
    """Verify radiographic tonal quality and frontal chest X-ray anatomical profile."""
    mean_val = float(np.mean(gray_uint8))
    std_val = float(np.std(gray_uint8))
    if mean_val < 10.0 or mean_val > 245.0 or std_val < 12.0:
        return False, "Image is not a chest X-ray (blank or lacks diagnostic contrast)."

    gray_256 = cv2.resize(gray_uint8, (256, 256), interpolation=cv2.INTER_AREA)
    blur_score = float(cv2.Laplacian(gray_256, cv2.CV_64F).var())
    if blur_score < 15.0:
        return False, "Image is not a chest X-ray (too blurry for reliable analysis)."
    if blur_score > 6000.0:
        return False, "Image is not a chest X-ray (synthetic pattern or excessive noise detected)."

    g = cv2.resize(gray_uint8, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Radiographic tonal continuity and edge profile (rejects flat UI/docs, cartoons, grids)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    flat_frac = float((grad_mag < 2.0).mean())
    sharp_frac = float((grad_mag > 120.0).mean())

    hist_32, _ = np.histogram(g, bins=32, range=(0, 256))
    occ_bins = int((hist_32 >= 0.005 * g.size).sum())
    if flat_frac > 0.50 or sharp_frac > 0.28 or occ_bins < 10:
        return False, "Image is not a chest X-ray (looks like a document, graphic, or non-radiograph image)."

    # Coarse left-right thoracic symmetry
    core = g[20:104, 16:112]
    sym_corr = (
        float(np.corrcoef(core[:, :48].ravel(), np.fliplr(core[:, 48:]).ravel())[0, 1])
        if core.std() > 1.0
        else 0.0
    )
    if sym_corr < 0.20:
        return False, "Image is not a chest X-ray (missing expected chest radiograph symmetry)."

    # Anatomical lung-mediastinum-lung ("W") radiodensity profile across mid-thorax
    h_prof = g[32:90, :].mean(axis=0)
    h_smooth = cv2.GaussianBlur(h_prof.reshape(1, -1), (1, 9), 0).ravel()

    med_idx = 44 + int(np.argmax(h_smooth[44:84]))
    med_val = float(h_smooth[med_idx])

    left_slice = h_smooth[16:max(17, med_idx - 8)]
    right_slice = h_smooth[min(111, med_idx + 8):112]
    if len(left_slice) == 0 or len(right_slice) == 0:
        return False, "Image is not a chest X-ray (missing thoracic lung-field structure)."

    left_valley_idx = 16 + int(np.argmin(left_slice))
    right_valley_idx = min(111, med_idx + 8) + int(np.argmin(right_slice))
    left_min = float(h_smooth[left_valley_idx])
    right_min = float(h_smooth[right_valley_idx])

    med_drop_left = med_val - left_min
    med_drop_right = med_val - right_min
    if min(med_drop_left, med_drop_right) < 15.0 or max(med_drop_left, med_drop_right) < 25.0:
        return False, "Image is not a chest X-ray (missing aerated lung fields flanking the mediastinum)."

    # Lateral chest wall / ribcage must rise outside both lung valleys (rejects bright objects on dark bg)
    left_wall_slice = h_smooth[4:left_valley_idx]
    right_wall_slice = h_smooth[right_valley_idx + 1:124]
    wall_rise_left = float(left_wall_slice.max()) - left_min if len(left_wall_slice) else 0.0
    wall_rise_right = float(right_wall_slice.max()) - right_min if len(right_wall_slice) else 0.0
    if min(wall_rise_left, wall_rise_right) < 12.0:
        return False, "Image is not a chest X-ray (missing lateral thoracic chest-wall borders)."

    # Lower diaphragm/abdomen density must exceed upper-mid aerated lung fields
    upper_mid_lungs = float(g[24:72, 26:102].mean())
    lower_diaphragm = float(g[98:122, 28:100].mean())
    if (lower_diaphragm - upper_mid_lungs) < 12.0:
        return False, "Image is not a chest X-ray (missing expected lung-to-diaphragm density gradient)."

    return True, ""


def validate_xray(image_source):
    try:
        if isinstance(image_source, Image.Image):
            img = image_source.copy()
        elif isinstance(image_source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image_source))
        else:
            img = Image.open(image_source)
        img.load()
    except (UnidentifiedImageError, OSError, ValueError):
        return False, "Unsupported or corrupted image file. Upload a valid PNG or JPG scan.", None

    w, h = img.size
    if w < MIN_DIM or h < MIN_DIM:
        return False, f"Image is not a valid chest X-ray (resolution {w}x{h} is smaller than {MIN_DIM}x{MIN_DIM} pixels).", None

    aspect_ratio = w / float(h)
    if aspect_ratio < 0.5 or aspect_ratio > 2.5:
        return False, "Image is not a chest X-ray (proportions do not match a standard chest radiograph).", None

    rgb_img = img.convert("RGB")
    rgb_raw = np.asarray(rgb_img, dtype=np.uint8)
    rgb_active, was_trimmed = _trim_uniform_borders(rgb_raw)
    ah, aw = rgb_active.shape[:2]
    active_ar = aw / float(ah)
    if active_ar < 0.5 or active_ar > 2.0:
        return False, "Image is not a chest X-ray (proportions do not match a standard chest radiograph).", None

    if _is_multicolor_photo(rgb_active):
        return False, "Image is not a chest X-ray (multi-color photograph detected). Please upload a chest X-ray.", None

    gray_uint8 = cv2.cvtColor(rgb_active, cv2.COLOR_RGB2GRAY)
    ok_struct, struct_msg = _has_xray_structure(gray_uint8)
    if not ok_struct:
        return False, struct_msg, None

    active_pil = Image.fromarray(rgb_active) if was_trimmed else rgb_img
    was_grayscale = is_grayscale_image(active_pil)
    gray_rgb_img = convert_to_grayscale(active_pil)
    msg = (
        "Valid grayscale chest X-ray image."
        if was_grayscale
        else "Valid tinted chest X-ray detected and converted to grayscale."
    )
    return True, msg, gray_rgb_img


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validator.py <path_to_image>")
        sys.exit(1)
    ok, msg, _ = validate_xray(sys.argv[1])
    print(f"Valid: {ok} | {msg}")
