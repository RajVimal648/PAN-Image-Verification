
import sys
import numpy as np
import cv2
import base64
import ailia
from typing import Optional, Dict, Any

sys.path.append('util')
from image_utils import load_image
from model_utils import check_and_download_models

# ======================
# PARAMETERS
# ======================
MODEL_LISTS = [
    'arcface',
    'arcface_mixed_90_82',
    'arcface_mixed_90_99',
    'arcface_mixed_eq_90_89',
]
REMOTE_PATH = "./"
IMAGE_HEIGHT = 128
IMAGE_WIDTH  = 128
THRESHOLD    = 0.25572845

FACE_WEIGHT_PATH = 'yolov3-face.opt.onnx'
FACE_MODEL_PATH  = 'yolov3-face.opt.onnx.prototxt'
FACE_REMOTE_PATH = './'
FACE_CATEGORY    = ["face"]
FACE_MARGIN      = 1.2

WEIGHT_PATH = 'arcface.onnx'
MODEL_PATH  = 'arcface.onnx.prototxt'


# ======================
# PAN Card — Profile Image Extractor
# ======================
def extract_profile_image_array(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Extract profile photo from PAN card image.
    Returns a BGR numpy array, or None if extraction fails.
    Strategy: Haar face detection → fixed left-region fallback.
    """
    try:
        h, w = image.shape[:2]

        # --- Primary: Haar cascade face detection ---
        try:
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=4,
                minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(faces) > 0:
                x, y, w_face, h_face = max(faces, key=lambda f: f[2] * f[3])
                pad_x = int(w_face * 0.35)
                pad_y = int(h_face * 0.40)
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(w, x + w_face + pad_x)
                y2 = min(h, y + h_face + pad_y)
                photo = image[y1:y2, x1:x2]
                if photo.size > 0 and photo.shape[0] > 40 and photo.shape[1] > 40:
                    return photo
        except Exception as e:
            print(f"[WARN] Face detection failed: {e}")

        # --- Fallback: fixed left-side crop (PAN card standard layout) ---
        photo_region = image[
            int(h * 0.10):int(h * 0.75),
            int(w * 0.02):int(w * 0.35),
        ]
        return photo_region if photo_region.size > 0 else None

    except Exception as e:
        print(f"[ERROR] extract_profile_image_array: {e}")
        return None


def image_array_to_base64(image: np.ndarray) -> str:
    """Encode a BGR numpy array as a base64 PNG data-URI string."""
    _, buffer = cv2.imencode('.png', image)
    return "data:image/png;base64," + base64.b64encode(buffer).decode('utf-8')


# ======================
# ArcFace — Preprocessing
# ======================
def preprocess_image(image: np.ndarray, arch: str = 'arcface') -> np.ndarray:
    """
    Prepare a grayscale image (H×W) for ArcFace inference.
    Output shape: (2, 1, H, W), dtype float32, range [-1, 1].
    """
    if "eq_" in arch:
        image = cv2.equalizeHist(image)
    image = np.dstack((image, np.fliplr(image)))   # horizontal flip augment
    image = image.transpose((2, 0, 1))
    image = image[:, np.newaxis, :, :]
    return (image.astype(np.float32) / 127.5) - 1.0


def prepare_from_array(bgr: np.ndarray, arch: str = 'arcface') -> np.ndarray:
    """Prepare ArcFace input tensor from a BGR numpy array."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMAGE_WIDTH, IMAGE_HEIGHT))
    return preprocess_image(gray, arch)


def prepare_from_path(path: str, arch: str = 'arcface') -> np.ndarray:
    """Prepare ArcFace input tensor from an image file path."""
    image = load_image(
        path,
        image_shape=(IMAGE_HEIGHT, IMAGE_WIDTH),
        rgb=False,
        normalize_type='None',
    )
    return preprocess_image(image, arch)


def cosin_metric(x1: np.ndarray, x2: np.ndarray) -> float:
    """Cosine similarity in [-1, 1]. Higher = more similar."""
    return float(np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2)))


# ======================
# ArcFace — Feature Extraction
# ======================
def extract_features(net: ailia.Net, img_input: np.ndarray) -> np.ndarray:
    """
    Run ArcFace inference.
    Supports BATCH_SIZE=2 and BATCH_SIZE=4 model variants.
    Returns a single concatenated 512-d (or 1024-d) feature vector.
    """
    BATCH_SIZE = net.get_input_shape()[0]

    if BATCH_SIZE == 4:
        imgs  = np.concatenate([img_input, img_input], axis=0)
        preds = net.predict(imgs)
    else:
        preds = net.predict(img_input)   # shape (2, 1, H, W)

    return np.concatenate([preds[0], preds[1]], axis=0)


def _load_net(arch: str, env_id: int = 0) -> ailia.Net:
    w = arch + '.onnx'
    m = arch + '.onnx.prototxt'
    check_and_download_models(w, m, REMOTE_PATH)
    return ailia.Net(m, w, env_id=env_id)


# ======================
# Public API functions
# ======================
def compare_pan_vs_input(
    pan_card_path: str,
    input_image_path: str,
    arch: str = 'arcface',
    threshold: float = THRESHOLD,
    env_id: int = 0,
) -> Dict[str, Any]:
    """
    Extract the face from a PAN card and compare it with a live/selfie image.

    Returns a dict:
        matched         (bool)
        similarity      (float)
        threshold       (float)
        pan_face_found  (bool)
        pan_face_image  (base64 str | None)
        message         (str)
    """
    result: Dict[str, Any] = {
        "matched":        False,
        "similarity":     0.0,
        "threshold":      threshold,
        "pan_face_found": False,
        "pan_face_image": None,
        "message":        "",
    }

    # Step 1: Load PAN card & extract face
    pan_img = cv2.imread(pan_card_path)
    if pan_img is None:
        result["message"] = f"Cannot read PAN card image: {pan_card_path}"
        return result

    pan_face = extract_profile_image_array(pan_img)
    if pan_face is None:
        result["message"] = "Could not extract a face from the PAN card."
        return result

    result["pan_face_found"] = True
    result["pan_face_image"] = image_array_to_base64(pan_face)

    # Step 2: Load model
    net = _load_net(arch, env_id)

    # Step 3: Prepare tensors
    pan_tensor  = prepare_from_array(pan_face, arch)
    live_tensor = prepare_from_path(input_image_path, arch)

    # Step 4: Extract feature vectors
    fe_pan  = extract_features(net, pan_tensor)
    fe_live = extract_features(net, live_tensor)

    # Step 5: Compute similarity & threshold
    sim     = cosin_metric(fe_pan, fe_live)
    matched = sim >= threshold

    result["similarity"] = round(sim, 6)
    result["matched"]    = matched
    result["message"]    = (
        f"✅ Face MATCHED  (similarity {sim:.4f} ≥ threshold {threshold})"
        if matched else
        f"❌ Face NOT matched (similarity {sim:.4f} < threshold {threshold})"
    )
    print(result["message"])
    return result


def compare_two_faces(
    image_path_1: str,
    image_path_2: str,
    arch: str = 'arcface',
    threshold: float = THRESHOLD,
    env_id: int = 0,
) -> Dict[str, Any]:
    """
    Compare two arbitrary face images (no PAN card extraction).

    Returns a dict:
        matched     (bool)
        similarity  (float)
        threshold   (float)
        message     (str)
    """
    net  = _load_net(arch, env_id)

    imgs_1 = prepare_from_path(image_path_1, arch)
    imgs_2 = prepare_from_path(image_path_2, arch)
    imgs   = np.concatenate([imgs_1, imgs_2], axis=0)

    BATCH_SIZE = net.get_input_shape()[0]
    if BATCH_SIZE == 4:
        preds = net.predict(imgs)
    else:
        shape = net.get_output_shape()
        preds = np.zeros((4, shape[1]), dtype=np.float32)
        preds[0:2] = net.predict(imgs[0:2])
        preds[2:4] = net.predict(imgs[2:4])

    fe_1 = np.concatenate([preds[0], preds[1]], axis=0)
    fe_2 = np.concatenate([preds[2], preds[3]], axis=0)
    sim  = cosin_metric(fe_1, fe_2)
    matched = sim >= threshold

    return {
        "matched":    matched,
        "similarity": round(float(sim), 6),
        "threshold":  threshold,
        "message": (
            f"✅ Same face  (similarity {sim:.4f})"
            if matched else
            f"❌ Different face (similarity {sim:.4f})"
        ),
    }

