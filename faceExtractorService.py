import cv2
import numpy as np
import base64
from typing import Optional, Dict, Any
from pyzbar import pyzbar
import ailia


def extract_profile_image(image: np.ndarray) -> Optional[str]:
    """Extract profile photo from PAN card"""
    try:
        h, w = image.shape[:2]
        
        # Try face detection first
        try:
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=4,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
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
                    _, buffer = cv2.imencode('.png', photo)
                    photo_base64 = base64.b64encode(buffer).decode('utf-8')
                    return f"data:image/png;base64,{photo_base64}"
        except Exception as e:
            print(f"Face detection failed: {e}")
        
        # Fallback: extract from expected region
        x_start = int(w * 0.02)
        x_end = int(w * 0.35)
        y_start = int(h * 0.10)
        y_end = int(h * 0.75)
        
        photo_region = image[y_start:y_end, x_start:x_end]
        
        if photo_region.size > 0:
            _, buffer = cv2.imencode('.png', photo_region)
            photo_base64 = base64.b64encode(buffer).decode('utf-8')
            return f"data:image/png;base64,{photo_base64}"
        
        return None
        
    except Exception as e:
        print(f"Error extracting profile image: {e}")
        return None


MODEL_PATH = "arcface.onnx.prototxt"
WEIGHT_PATH = "arcface.onnx"

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 128

THRESHOLD = 0.60


def extract_profile_image(image: np.ndarray):

    h, w = image.shape[:2]

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.05, 4)

    if len(faces) > 0:
        x, y, wf, hf = max(faces, key=lambda f: f[2] * f[3])

        photo = image[y:y + hf, x:x + wf]

        _, buffer = cv2.imencode('.png', photo)
        photo_base64 = base64.b64encode(buffer).decode('utf-8')

        return f"data:image/png;base64,{photo_base64}"

    return None


def base64_to_image(base64_string, output_path):

    base64_data = base64_string.split(",")[1]

    with open(output_path, "wb") as f:
        f.write(base64.b64decode(base64_data))


def preprocess_image(image):

    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT))

    image = np.dstack((image, np.fliplr(image)))
    image = image.transpose((2, 0, 1))
    image = image[:, np.newaxis, :, :]
    image = image.astype(np.float32)

    return image / 127.5 - 1.0


def cosine_similarity(x1, x2):
    return np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2))


def get_embedding(net, image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise Exception(f"Image not found: {image_path}")

    input_data = preprocess_image(img)

    preds = net.predict(input_data)

    embedding = np.concatenate([preds[0], preds[1]], axis=0)

    return embedding


def compare_faces(image1_path, image2_path):

    net = ailia.Net(MODEL_PATH, WEIGHT_PATH)

    emb1 = get_embedding(net, image1_path)
    emb2 = get_embedding(net, image2_path)

    similarity = cosine_similarity(emb1, emb2)

    same_person = similarity >= THRESHOLD

    return {
        "similarity": float(similarity),
        "same_person": same_person,
        "message": "Same person" if same_person else "Different person"
    }


if __name__ == "__main__":

    pan_img = cv2.imread("Media.jpg")

    photo_base64 = extract_profile_image(pan_img)

    if photo_base64 is None:
        print("No face detected in PAN image")
        exit()

    base64_to_image(photo_base64, "pan_face.jpg")

    result = compare_faces("Virat (1).jpg", "virat (2).jpg")

    print(result)