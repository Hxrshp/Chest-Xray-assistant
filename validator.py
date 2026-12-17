import io
import sys
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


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
    if w < 224 or h < 224:
        return False, f"Image resolution ({w}x{h}) is too small. Minimum size is 224x224 pixels.", None

    aspect_ratio = w / float(h)
    if aspect_ratio < 0.5 or aspect_ratio > 2.0:
        return False, "Image proportions do not match a standard chest X-ray.", None

    rgb_img = img.convert("RGB")
    rgb = np.array(rgb_img, dtype=np.float32)
    channel_diff = float(np.mean(np.max(rgb, axis=2) - np.min(rgb, axis=2)))
    if channel_diff > 25.0:
        return False, "Color photograph detected. Please upload a grayscale chest X-ray.", None

    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))
    if mean_val < 10.0 or mean_val > 245.0 or std_val < 12.0:
        return False, "Image is blank or lacks diagnostic contrast.", None

    gray_resized = cv2.resize(gray, (256, 256))
    blur_score = float(cv2.Laplacian(gray_resized, cv2.CV_64F).var())
    if blur_score < 15.0:
        return False, "Image is too blurry for reliable analysis.", None

    return True, "Valid chest X-ray image.", rgb_img


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validator.py <path_to_image>")
        sys.exit(1)
    ok, msg, _ = validate_xray(sys.argv[1])
    print(f"Valid: {ok} | {msg}")