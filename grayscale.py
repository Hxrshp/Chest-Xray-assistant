import io
import numpy as np
from PIL import Image


def is_grayscale_image(image):
    """Return True if a PIL image already has identical R, G, and B channels."""
    if image.mode in ("1", "L", "LA"):
        return True
    rgb = np.asarray(image.convert("RGB"))
    return bool(np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(rgb[:, :, 1], rgb[:, :, 2]))


def convert_to_grayscale(image_source):
    """Convert an image (PIL Image, bytes, or path) to a 3-channel grayscale RGB PIL Image."""
    if isinstance(image_source, Image.Image):
        img = image_source.copy()
    elif isinstance(image_source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_source))
        img.load()
    else:
        img = Image.open(image_source)
        img.load()

    if is_grayscale_image(img):
        return img.convert("RGB")

    # Convert tinted/color-cast X-ray to single-channel luminance, then back to 3-channel RGB
    # so downstream DenseNet-121 preprocessing and Grad-CAM++ overlays see pure grayscale.
    return img.convert("L").convert("RGB")


def pil_to_png_bytes(pil_image):
    """Encode a PIL Image as PNG bytes."""
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()
