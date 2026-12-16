import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from model import EmotionCNN

st.set_page_config(page_title="Hissiyot klassifikatori", page_icon="🙂")

LABELS = {
    "hursand": "😊 Hursand",
    "xafa": "😢 Xafa",
    "neytral": "😐 Neytral",
    "jahldor": "😠 Jahldor",
}


@st.cache_resource
def load_model(path="best_model.pth"):
    ckpt = torch.load(path, map_location="cpu")
    model = EmotionCNN(num_classes=len(ckpt["class_names"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@st.cache_resource
def load_detector():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def find_face(rgb):
    """Eng katta yuzni topadi -> (x, y, w, h) yoki None (trening bilan bir xil)."""
    h, w = rgb.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(rgb, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    faces = load_detector().detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    return int(x / scale), int(y / scale), int(fw / scale), int(fh / scale)


def square_crop(rgb, box, expand=1.4):
    x, y, w, h = box
    cx, cy = x + w // 2, y + h // 2
    half = int(max(w, h) * expand / 2)
    H, W = rgb.shape[:2]
    return rgb[max(cy - half, 0):min(cy + half, H),
               max(cx - half, 0):min(cx + half, W)]


def predict(face_rgb, model, ckpt):
    size = ckpt["img_size"]
    face = cv2.resize(face_rgb, (size, size))
    x = torch.from_numpy(face).permute(2, 0, 1).float() / 255
    mean = torch.tensor(ckpt["mean"])[:, None, None]
    std = torch.tensor(ckpt["std"])[:, None, None]
    x = ((x - mean) / std).unsqueeze(0)
    with torch.no_grad():
        # asl va gorizontal akslantirilgan rasm ehtimollarining o'rtachasi
        p = torch.softmax(model(x), 1) + torch.softmax(model(torch.flip(x, [3])), 1)
    return (p / 2)[0].numpy()


def analyze(file):
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")  # telefon rasmlari burilishi uchun
    rgb = np.array(img)

    box = find_face(rgb)
    if box is None:
        st.warning("Yuz topilmadi. Yuz kadrda aniq va yetarlicha katta bo'lsin.")
        return

    model, ckpt = load_model()
    probs = predict(square_crop(rgb, box), model, ckpt)
    names = ckpt["class_names"]
    best = int(probs.argmax())

    marked = rgb.copy()
    x, y, w, h = box
    cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 255, 0), 3)

    col1, col2 = st.columns(2)
    col1.image(marked, caption="Topilgan yuz", use_container_width=True)
    col2.subheader(LABELS.get(names[best], names[best]))
    col2.metric("Ishonch darajasi", f"{probs[best] * 100:.1f}%")
    st.bar_chart(pd.Series(
        {LABELS.get(n, n): float(p) for n, p in zip(names, probs)}))


st.title("🙂 Hissiyot klassifikatori")
st.caption("4 ta hissiyot: Hursand, Xafa, Neytral, Jahldor. "
           "PyTorch'da noldan yozilgan CNN.")

tab_cam, tab_up = st.tabs(["📷 Kamera", "🖼 Rasm yuklash"])
with tab_cam:
    shot = st.camera_input("Rasmga oling")
    if shot:
        analyze(shot)
with tab_up:
    up = st.file_uploader("Rasm tanlang", type=["jpg", "jpeg", "png"])
    if up:
        analyze(up)

st.info("Model kichik datasetda (bitta odam) o'qitilgan, shuning uchun boshqa "
        "yuz, yorug'lik yoki burchakda xato qilishi mumkin.")