"""Image preprocessing and research-only inference using the saved EfficientNetB0."""
from functools import lru_cache
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter, ImageStat, UnidentifiedImageError

from .config import IMAGE_FILE, IMAGE_CONFIG, IMAGE_THRESHOLD, REFERRAL_MARGIN

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 12_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP", "TIFF"}
INPUT_SIZE = (224, 224)

class ImageInputError(ValueError):
    pass

def inspect_image(upload: bytes):
    """Decode image in memory, with format and size validation."""
    if not isinstance(upload, bytes) or not upload:
        raise ImageInputError("A non-empty image file is required.")
    if len(upload) > MAX_UPLOAD_BYTES:
        raise ImageInputError("Image exceeds the 10 MB limit.")
    try:
        with Image.open(BytesIO(upload)) as original:
            fmt = original.format
            if fmt not in SUPPORTED_FORMATS:
                raise ImageInputError("Unsupported image type; use JPG, PNG, BMP, or TIFF.")
            if original.width * original.height > MAX_PIXELS:
                raise ImageInputError("Image exceeds the permitted pixel dimensions.")
            if original.width < 32 or original.height < 32:
                raise ImageInputError("Image is too small; at least 32 × 32 pixels is required.")
            original.seek(0)
            rgb = original.convert("RGB")
            rgb.load()
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageInputError("Image cannot be read or is damaged.") from exc
    return rgb, {"width": rgb.width, "height": rgb.height, "format": fmt,
                 "size_bytes": len(upload)}

def prepare_image(image: Image.Image):
    """Match Kaggle's PIL ImageOps.pad/BILINEAR/black RGB preprocessing."""
    rgb = ImageOps.pad(
        image.convert("RGB"), INPUT_SIZE,
        method=Image.Resampling.BILINEAR, color=(0, 0, 0)
    )
    return np.asarray(rgb, dtype=np.float32)

def image_descriptors(image: Image.Image):
    """Descriptive statistics, not validated measures of image adequacy."""
    grayscale = ImageOps.grayscale(image)
    stats = ImageStat.Stat(grayscale)
    return {"mean_brightness": round(float(stats.mean[0]), 1),
            "grayscale_std": round(float(stats.stddev[0]), 1)}

@lru_cache(maxsize=1)
def load_image_model():
    if not IMAGE_FILE.is_file():
        raise FileNotFoundError("The selected EfficientNetB0 model artifact is missing.")
    # Keras is imported only when the image pathway is used.
    import keras
    model = keras.models.load_model(str(IMAGE_FILE), compile=False)
    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise RuntimeError("Unexpected image model input shape.")
    if tuple(model.output_shape[1:]) != (1,):
        raise RuntimeError("Unexpected image model output shape.")
    return model

def score_array(array: np.ndarray, model=None):
    if array.shape != (224, 224, 3):
        raise ValueError("Expected a 224 × 224 RGB image.")
    model = model if model is not None else load_image_model()
    output = np.asarray(model.predict(array[np.newaxis, ...], verbose=0)).ravel()
    if output.size != 1:
        raise RuntimeError("Image model returned more than one score.")
    score = float(output[0])
    if not math.isfinite(score) or score < 0 or score > 1:
        raise RuntimeError("Image model returned an invalid classification score.")
    return score

def classify_image(image: Image.Image, model=None):
    prepared = prepare_image(image)
    score = score_array(prepared, model=model)
    predicted = int(score >= IMAGE_THRESHOLD)
    is_referral = abs(score - IMAGE_THRESHOLD) <= REFERRAL_MARGIN
    return {
        "pathway": "Blood-smear",
        "model_name": "EfficientNetB0",
        "prediction": predicted,
        "class_label": "Positive / Sickled morphology" if predicted else "Negative / Clear morphology",
        "model_score": score,
        "decision_threshold": IMAGE_THRESHOLD,
        "review_band_flag": bool(is_referral),
        "review_band_margin": REFERRAL_MARGIN,
        "score_note": "Image-level model score, not a patient diagnosis or calibrated probability.",
    }

def quality_sensitivity(image: Image.Image, model=None):
    """Single-image illustrative perturbations, with original fixed model/threshold."""
    model = model if model is not None else load_image_model()
    original = Image.fromarray(prepare_image(image).astype(np.uint8))
    variants = {
        "Original": original,
        "Reduced brightness (75%)": ImageEnhance.Brightness(original).enhance(0.75),
        "Gaussian blur (radius 1.2)": original.filter(ImageFilter.GaussianBlur(radius=1.2)),
    }
    result = []
    for name, variant in variants.items():
        arr = np.asarray(variant,dtype=np.float32)
        score = score_array(arr, model=model)
        result.append({
            "Condition": name,
            "Positive-class score": score,
            "Classification": "Positive / Sickled" if score >= IMAGE_THRESHOLD else "Negative / Clear",
        })
    return result

def occlusion_sensitivity(image: Image.Image, model=None, grid=5):
    """Exploratory signed effect of masking regions on the positive-class score."""
    if grid not in (5, 7):
        raise ValueError("Grid must be 5 or 7.")
    model = model if model is not None else load_image_model()
    source = prepare_image(image)
    original_score = score_array(source, model=model)
    h,w = source.shape[:2]
    modified_images=[]
    for row in range(grid):
        for col in range(grid):
            sample=source.copy()
            y0,y1=row*h//grid,(row+1)*h//grid
            x0,x1=col*w//grid,(col+1)*w//grid
            sample[y0:y1,x0:x1,:]=127.0
            modified_images.append(sample)
    scores=np.asarray(model.predict(np.stack(modified_images),verbose=0)).reshape(grid,grid)
    return original_score - scores
