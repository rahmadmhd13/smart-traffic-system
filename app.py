import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO, YOLOE

st.set_page_config(page_title="Smart Traffic System", page_icon="🚦", layout="wide")
st.title("🚦 Smart Traffic System: Cek Helm, Spion, dan Plat")

MIRRORS = ["motorcycle side mirror", "rear view mirror", "side mirror"]
PROMPTS = MIRRORS + ["license plate"]


@st.cache_resource
def load_models():
    umum = YOLO("yolov8s.pt")           # motor
    pose = YOLO("yolov8s-pose.pt")      # orang dan posisi kepalanya
    extra = YOLOE("yoloe-11s-seg.pt")   # spion dan plat (pakai teks)
    extra.set_classes(PROMPTS, extra.get_text_pe(PROMPTS))

    helm = None
    try:
        helm = YOLO("best (3).pt")      # model helm hasil training
    except Exception as helm_error:
        st.session_state["helm_error"] = str(helm_error)
    return helm, umum, pose, extra


@st.cache_resource
def load_clip():
    name = "openai/clip-vit-base-patch32"
    return CLIPModel.from_pretrained(name), CLIPProcessor.from_pretrained(name)


def helmet_score(crop_bgr):
    """Peluang (0-1) bahwa potongan kepala ini memakai helm, bukan rambut."""
    model, processor = load_clip()
    texts = ["a head wearing a hard glossy motorcycle helmet",
             "a bare head with short hair, no helmet",
             "a head with a cap or hijab, no helmet"]
    image = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    data = processor(text=texts, images=image, return_tensors="pt", padding=True)
    return float(model(**data).logits_per_image.softmax(1)[0, 0])


def boxes(model, img, conf, imgsz):
    r = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
    return [(r.names[int(b.cls)], b.xyxy[0].tolist()) for b in r.boxes]


def find_persons(model, img):
    """Kotak tiap orang beserta titik tengah kepalanya."""
    r = model.predict(img, conf=0.3, imgsz=1280, verbose=False)[0]
    persons = []
    for b, kp in zip(r.boxes, r.keypoints.data.tolist()):
        box = b.xyxy[0].tolist()
        pts = [(x, y) for x, y, c in kp[:5] if c > 0.5]  # hidung, mata, telinga
        if pts:
            head = (sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))
        else:
            head = ((box[0] + box[2]) / 2, box[1] + 0.1 * (box[3] - box[1]))
        persons.append((box, head))
    return persons


def match_helmets(persons, helmets):
    """Satu kotak helm hanya boleh dipakai satu kepala (yang paling dekat)."""
    pairs = []
    for i, (_, (hx, hy)) in enumerate(persons):
        for j, (_, b) in enumerate(helmets):
            size = max(b[2] - b[0], b[3] - b[1])
            d = ((hx - (b[0] + b[2]) / 2) ** 2 + (hy - (b[1] + b[3]) / 2) ** 2) ** 0.5
            if d < 0.7 * size:
                pairs.append((d / size, i, j))
    result, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in result and j not in used:
            result[i] = helmets[j][0]
            used.add(j)
    return result


def inside(box, area):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return area[0] <= x <= area[2] and area[1] <= y <= area[3]


def is_rider(person, motor):
    x = (person[0] + person[2]) / 2
    return motor[0] <= x <= motor[2] and person[1] < motor[1] and motor[1] < person[3] <= motor[3] + 20


def draw(img, box, text, color):
    x1, y1, x2, y2 = map(int, box)
    scale = max(img.shape[1] / 1600, 0.5)  # ikut ukuran foto
    tebal = max(int(2 * scale), 1)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, tebal + 1)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, tebal)
    x = max(min(x1, img.shape[1] - tw - 6), 0)
    y = max(y1, th + 10)
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (0, 0, 0), tebal)


try:
    helm_model, general_model, pose_model, extra_model = load_models()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

names = list(helm_model.names.values()) if helm_model is not None else []

if "helm_error" in st.session_state:
    st.warning(
        "Model helm khusus tidak dapat dimuat. Hasil helm akan menggunakan "
        "pemeriksaan CLIP sebagai pengganti. Perbaiki atau unduh ulang "
        "'best (3).pt' jika memakai model hasil pelatihan."
    )


def is_negative(n):
    n = n.lower().replace("_", " ").replace("-", " ")
    return n.startswith(("no ", "non ", "tanpa ", "tidak ", "without ", "nohelm"))


st.sidebar.header("Pengaturan")
helm_yes = st.sidebar.multiselect(
    "Kelas yang berarti PAKAI helm", names,
    [n for n in names if "helm" in n.lower() and not is_negative(n)])
helm_no = st.sidebar.multiselect(
    "Kelas yang berarti TANPA helm", names, [n for n in names if is_negative(n)])
conf_helm = st.sidebar.slider("Confidence helm", 0.05, 0.9, 0.25, 0.05)
conf_mirror = st.sidebar.slider("Confidence spion", 0.01, 0.9, 0.05, 0.01)
conf_plate = st.sidebar.slider("Confidence plat", 0.01, 0.9, 0.10, 0.01)

min_helm = st.sidebar.slider("Keyakinan cek rambut vs helm", 0.1, 0.9, 0.5, 0.05)

file = st.file_uploader("Upload foto jalan raya", type=["jpg", "jpeg", "png"])

if file:
    rgb = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = img.copy()
    H, W = img.shape[:2]

    with st.spinner("Mendeteksi..."):
        general = boxes(general_model, img, 0.3, 1280)
        helmets = boxes(helm_model, img, conf_helm, 1280) if helm_model is not None else []
        motors = [b for n, b in general if n == "motorcycle"]
        persons = find_persons(pose_model, img)
        used_helmets = [(n, b) for n, b in helmets if n in helm_yes + helm_no]
        matched = match_helmets(persons, used_helmets)

        rows = []
        for i, m in enumerate(motors, 1):
            riders = [k for k, (p, _) in enumerate(persons) if is_rider(p, m)]

            # Helm: kepala tanpa helm yang cocok dianggap tidak memakai helm
            status = []
            for k in riders:
                p, (hx, hy) = persons[k]
                r = 0.2 * (p[2] - p[0])
                if r < 8:
                    status.append("Tidak jelas")
                    continue
                ok = matched.get(k) in helm_yes
                c = 1.3 * r
                head_crop = img[int(max(hy - c, 0)):int(min(hy + c, H)),
                                int(max(hx - c, 0)):int(min(hx + c, W))]
                if r >= 16 and head_crop.size:  # kepala cukup besar untuk diperiksa
                    ok = helmet_score(head_crop) >= min_helm
                status.append("Pakai helm" if ok else "Tanpa helm")
                draw(out, [hx - r, hy - r, hx + r, hy + r],
                     "Pakai helm" if ok else "TIDAK PAKAI HELM",
                     (0, 200, 0) if ok else (0, 0, 255))

            # Spion dan plat: dicari pada potongan gambar motor agar lebih jelas
            mw, mh = m[2] - m[0], m[3] - m[1]
            x1, y1 = int(max(m[0] - 0.15 * mw, 0)), int(max(m[1] - 0.3 * mh, 0))
            x2, y2 = int(min(m[2] + 0.15 * mw, W)), int(min(m[3] + 0.05 * mh, H))

            if mw < 80:
                spion = plat = "Terlalu kecil untuk dinilai"
            else:
                crop = img[y1:y2, x1:x2]
                mirrors, plates = [], []
                for n, bx in boxes(extra_model, crop, conf_mirror, 1280):
                    full = [bx[0] + x1, bx[1] + y1, bx[2] + x1, bx[3] + y1]
                    on_head = any(full[0] <= hx <= full[2] and full[1] <= hy <= full[3]
                                  for _, (hx, hy) in persons)
                    if (n in MIRRORS and not on_head and full[2] - full[0] < 0.22 * mw
                            and full[1] < m[1] + 0.4 * mh):
                        mirrors.append(full)
                for n, bx in boxes(extra_model, crop, conf_plate, 1280):
                    if n == "license plate":
                        plates.append([bx[0] + x1, bx[1] + y1, bx[2] + x1, bx[3] + y1])
                for bx in mirrors:
                    draw(out, bx, "Spion", (255, 200, 0))
                for bx in plates[:1]:
                    draw(out, bx, "Plat", (255, 200, 0))
                spion = "Ada" if mirrors else "Tidak terdeteksi"
                plat = "Ada" if plates else "Tidak terdeteksi"

            langgar = []
            if spion == "Tidak terdeteksi":
                langgar.append("TIDAK PAKAI SPION")
            if plat == "Tidak terdeteksi":
                langgar.append("TIDAK PAKAI PLAT")
            draw(out, m, " | ".join([f"Motor {i}"] + langgar),
                 (0, 0, 255) if langgar else (0, 255, 255))

            rows.append({"Motor": i, "Pengendara": len(riders),
                         "Helm": ", ".join(status) or "Pengendara tidak terdeteksi",
                         "Spion": spion, "Plat": plat})

    hasil = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    st.image(hasil, caption="Hasil deteksi", use_container_width=True)

    if rows:
        df = pd.DataFrame(rows)

        st.subheader("Keterangan")
        for row in rows:
            ket = []
            jumlah = row["Helm"].count("Tanpa helm")
            if jumlah:
                ket.append(f"{jumlah} orang tidak pakai helm")
            if row["Spion"] == "Tidak terdeteksi":
                ket.append("tidak pakai spion")
            if row["Plat"] == "Tidak terdeteksi":
                ket.append("tidak pakai plat")
            if ket:
                st.error(f"Motor {row['Motor']}: " + ", ".join(ket))
            elif "Terlalu kecil" in row["Spion"] or "tidak" in row["Helm"].lower():
                st.warning(f"Motor {row['Motor']}: terlalu jauh atau tidak jelas untuk dinilai lengkap")
            else:
                st.success(f"Motor {row['Motor']}: helm, spion, dan plat terdeteksi")

        c = st.columns(4)
        c[0].metric("Motor", len(df))
        c[1].metric("Tanpa helm", int(df["Helm"].str.count("Tanpa helm").sum()))
        c[2].metric("Spion tak terdeteksi", int((df["Spion"] == "Tidak terdeteksi").sum()))
        c[3].metric("Plat tak terdeteksi", int((df["Plat"] == "Tidak terdeteksi").sum()))
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False), "rekap.csv", "text/csv")
    else:
        st.warning("Tidak ada motor yang terdeteksi.")

    st.caption("'Tidak terdeteksi' belum tentu tidak ada: bisa terhalang atau tidak "
               "terlihat dari sudut foto. Periksa ulang secara manual.")