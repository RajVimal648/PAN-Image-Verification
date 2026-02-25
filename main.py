import sys
import time
import numpy as np
import cv2
import base64
import ailia
from typing import Optional, Dict, Any, Tuple

sys.path.append('util')
from arg_utils import get_base_parser, update_parser
import webcamera_utils
from image_utils import load_image
from model_utils import check_and_download_models

# ======================
# PARAMETERS
# ======================
MODEL_LISTS = [
    'arcface', 'arcface_mixed_90_82',
    'arcface_mixed_90_99', 'arcface_mixed_eq_90_89'
]
REMOTE_PATH = "./"
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 128
THRESHOLD = 0.25572845

FACE_MODEL_LISTS = ['yolov3', 'blazeface', 'yolov3-mask']
FACE_THRESHOLD = 0.4
FACE_IOU = 0.45
FACE_WEIGHT_PATH = 'yolov3-face.opt.onnx'
FACE_MODEL_PATH = 'yolov3-face.opt.onnx.prototxt'
FACE_REMOTE_PATH = './'
FACE_CATEGORY = ["face"]
FACE_ALGORITHM = ailia.DETECTOR_ALGORITHM_YOLOV3
FACE_RANGE = ailia.NETWORK_IMAGE_RANGE_U_FP32
FACE_MARGIN = 1.2

WEIGHT_PATH = 'arcface.onnx'
MODEL_PATH = 'arcface.onnx.prototxt'


# ======================
# PAN CARD - Profile Image Extractor
# ======================
def extract_profile_image_array(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Extract profile photo from PAN card.
    Returns numpy array (BGR) instead of base64.
    """
    try:
        h, w = image.shape[:2]

        # Try face detection first
        try:
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=4,
                minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE
            )

            if len(faces) > 0:
                x, y, w_face, h_face = max(faces, key=lambda f: f[2] * f[3])
                padding_x = int(w_face * 0.35)
                padding_y = int(h_face * 0.40)
                x1 = max(0, x - padding_x)
                y1 = max(0, y - padding_y)
                x2 = min(w, x + w_face + padding_x)
                y2 = min(h, y + h_face + padding_y)
                photo = image[y1:y2, x1:x2]
                if photo.size > 0 and photo.shape[0] > 40 and photo.shape[1] > 40:
                    return photo
        except Exception as e:
            print(f"Face detection failed: {e}")

        # Fallback: fixed region (left side of PAN card)
        x_start = int(w * 0.02)
        x_end   = int(w * 0.35)
        y_start = int(h * 0.10)
        y_end   = int(h * 0.75)
        photo_region = image[y_start:y_end, x_start:x_end]
        if photo_region.size > 0:
            return photo_region

        return None

    except Exception as e:
        print(f"Error extracting profile image: {e}")
        return None


def image_array_to_base64(image: np.ndarray) -> str:
    """Convert numpy BGR image to base64 PNG string."""
    _, buffer = cv2.imencode('.png', image)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"


# ======================
# ArcFace - Preprocessing
# ======================
def preprocess_image(image: np.ndarray, arch: str = 'arcface', input_is_bgr: bool = False) -> np.ndarray:
    """Preprocess image for ArcFace inference."""
    if input_is_bgr:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if "eq_" in arch:
        image = cv2.equalizeHist(image)
    image = np.dstack((image, np.fliplr(image)))
    image = image.transpose((2, 0, 1))
    image = image[:, np.newaxis, :, :]
    image = image.astype(np.float32, copy=False)
    return image / 127.5 - 1.0


def prepare_from_array(image_bgr: np.ndarray, arch: str = 'arcface') -> np.ndarray:
    """Prepare ArcFace input from a BGR numpy array."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMAGE_WIDTH, IMAGE_HEIGHT))
    return preprocess_image(gray, arch=arch)


def prepare_from_path(image_path: str, arch: str = 'arcface') -> np.ndarray:
    """Prepare ArcFace input from a file path."""
    image = load_image(
        image_path,
        image_shape=(IMAGE_HEIGHT, IMAGE_WIDTH),
        rgb=False,
        normalize_type='None'
    )
    return preprocess_image(image, arch=arch)


def cosin_metric(x1: np.ndarray, x2: np.ndarray) -> float:
    """Cosine similarity between two feature vectors."""
    return float(np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2)))


# ======================
# ArcFace - Feature Extraction
# ======================
def extract_features(net: ailia.Net, img_input: np.ndarray) -> np.ndarray:
    """
    Run ArcFace inference and return concatenated feature vector.
    Handles both BATCH_SIZE=2 and BATCH_SIZE=4 models.
    """
    BATCH_SIZE = net.get_input_shape()[0]

    if BATCH_SIZE == 4:
        imgs = np.concatenate([img_input, img_input], axis=0)
        preds = net.predict(imgs)
    else:
        imgs = img_input  # shape: (2, 1, H, W)
        preds = net.predict(imgs)

    fe = np.concatenate([preds[0], preds[1]], axis=0)
    return fe


# ======================
# CORE: Compare PAN card face vs input face
# ======================
def compare_pan_vs_input(
    pan_card_path: str,
    input_image_path: str,
    arch: str = 'arcface',
    threshold: float = THRESHOLD,
    env_id: int = 0
) -> Dict[str, Any]:
    """
    Compare the face on a PAN card with an input face image.

    Args:
        pan_card_path   : Path to the PAN card image.
        input_image_path: Path to the live/input face image.
        arch            : ArcFace model variant.
        threshold       : Cosine similarity threshold.
        env_id          : ailia environment ID.

    Returns:
        dict with keys:
            - matched         (bool)
            - similarity      (float)
            - threshold       (float)
            - pan_face_found  (bool)
            - pan_face_image  (base64 str | None)
            - message         (str)
    """
    result = {
        "matched": False,
        "similarity": 0.0,
        "threshold": threshold,
        "pan_face_found": False,
        "pan_face_image": None,
        "message": ""
    }

    # --- Step 1: Extract face from PAN card ---
    pan_card_img = cv2.imread(pan_card_path)
    if pan_card_img is None:
        result["message"] = f"Failed to read PAN card image: {pan_card_path}"
        return result

    pan_face = extract_profile_image_array(pan_card_img)
    if pan_face is None:
        result["message"] = "Could not extract face from PAN card."
        return result

    result["pan_face_found"] = True
    result["pan_face_image"] = image_array_to_base64(pan_face)

    # --- Step 2: Load ArcFace model ---
    weight_path = arch + '.onnx'
    model_path  = arch + '.onnx.prototxt'
    check_and_download_models(weight_path, model_path, REMOTE_PATH)
    net = ailia.Net(model_path, weight_path, env_id=env_id)

    # --- Step 3: Prepare inputs ---
    pan_input   = prepare_from_array(pan_face, arch=arch)
    live_input  = prepare_from_path(input_image_path, arch=arch)

    # --- Step 4: Extract features ---
    fe_pan  = extract_features(net, pan_input)
    fe_live = extract_features(net, live_input)

    # --- Step 5: Compute similarity ---
    similarity = cosin_metric(fe_pan, fe_live)
    matched    = similarity >= threshold

    result["similarity"] = round(similarity, 6)
    result["matched"]    = matched
    result["message"]    = (
        f"✅ Face MATCHED (similarity: {similarity:.4f} >= threshold: {threshold})"
        if matched else
        f"❌ Face NOT matched (similarity: {similarity:.4f} < threshold: {threshold})"
    )

    print(result["message"])
    return result


# ======================
# Compare two arbitrary face images (no PAN card involved)
# ======================
def compare_two_faces(
    image_path_1: str,
    image_path_2: str,
    arch: str = 'arcface',
    threshold: float = THRESHOLD,
    env_id: int = 0
) -> Dict[str, Any]:
    """
    Compare any two face images directly.
    Mirrors the original compare_images() logic but returns a structured dict.
    """
    check_and_download_models(arch + '.onnx', arch + '.onnx.prototxt', REMOTE_PATH)
    net = ailia.Net(arch + '.onnx.prototxt', arch + '.onnx', env_id=env_id)

    imgs_1 = prepare_from_path(image_path_1, arch=arch)
    imgs_2 = prepare_from_path(image_path_2, arch=arch)
    imgs   = np.concatenate([imgs_1, imgs_2], axis=0)

    BATCH_SIZE = net.get_input_shape()[0]
    if BATCH_SIZE == 4:
        preds = net.predict(imgs)
    else:
        shape  = net.get_output_shape()
        preds  = np.zeros((4, shape[1]))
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
            f"✅ Same face (similarity: {sim:.4f})"
            if matched else
            f"❌ Different face (similarity: {sim:.4f})"
        )
    }


# ======================
# Main
# ======================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PAN Card Face Verification")
    parser.add_argument('--pan',   required=True, help='Path to PAN card image')
    parser.add_argument('--input', required=True, help='Path to live/selfie image to compare')
    parser.add_argument('--arch',  default='arcface', choices=MODEL_LISTS)
    parser.add_argument('--threshold', type=float, default=THRESHOLD)
    args = parser.parse_args()

    output = compare_pan_vs_input(
        pan_card_path=args.pan,
        input_image_path=args.input,
        arch=args.arch,
        threshold=args.threshold
    )

    print("\n=== RESULT ===")
    for k, v in output.items():
        if k not in ("pan_face_image",):  # skip base64 blob in terminal
            print(f"  {k}: {v}")