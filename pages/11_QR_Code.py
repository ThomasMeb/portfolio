"""
Page QR Code de contact personnel
Génère localement un QR code vCard (prénom + téléphone + photo) et une carte visuelle.
"""

import base64
from io import BytesIO

import qrcode
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from components import render_sidebar

NAME = "Thomas"
PHONE = "+33622515934"
PHOTO_PATH = "assets/photo_thomas.png"
VCARD_BYTE_LIMIT = 2900


def _photo_to_jpeg_b64(photo_path: str, size: int, quality: int) -> str:
    img = Image.open(photo_path).convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _wrap_b64(b64: str, width: int = 75) -> str:
    return "\n ".join(b64[i : i + width] for i in range(0, len(b64), width))


def _compose_vcard(name: str, phone: str, photo_b64: str) -> str:
    return (
        "BEGIN:VCARD\r\n"
        "VERSION:3.0\r\n"
        f"N:;{name};;;\r\n"
        f"FN:{name}\r\n"
        f"TEL;TYPE=CELL:{phone}\r\n"
        f"PHOTO;ENCODING=b;TYPE=JPEG:{_wrap_b64(photo_b64)}\r\n"
        "END:VCARD\r\n"
    )


@st.cache_data(show_spinner=False)
def build_vcard(name: str, phone: str, photo_path: str) -> tuple[str, tuple[int, int]]:
    for size, quality in [(96, 40), (80, 30), (64, 25)]:
        b64 = _photo_to_jpeg_b64(photo_path, size, quality)
        vcard = _compose_vcard(name, phone, b64)
        if len(vcard.encode("utf-8")) <= VCARD_BYTE_LIMIT:
            return vcard, (size, quality)
    return vcard, (size, quality)


@st.cache_data(show_spinner=False)
def generate_qr_png(vcard_str: str) -> bytes:
    qr = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=2,
    )
    qr.add_data(vcard_str)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _circular_photo(photo_path: str, diameter: int) -> Image.Image:
    img = Image.open(photo_path).convert("RGB")
    img = img.resize((diameter, diameter), Image.LANCZOS)
    mask = Image.new("L", (diameter, diameter), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, diameter, diameter), fill=255)
    out = Image.new("RGBA", (diameter, diameter), (255, 255, 255, 0))
    out.paste(img, (0, 0), mask=mask)
    return out


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/Library/Fonts/Arial.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


@st.cache_data(show_spinner=False)
def compose_card_png(qr_png_bytes: bytes, photo_path: str, name: str, phone: str) -> bytes:
    W, H = 720, 1180
    canvas = Image.new("RGB", (W, H), "white")

    photo_d = 280
    photo = _circular_photo(photo_path, photo_d)
    canvas.paste(photo, ((W - photo_d) // 2, 60), mask=photo)

    draw = ImageDraw.Draw(canvas)
    name_font = _load_font(64)
    phone_font = _load_font(32)

    name_bbox = draw.textbbox((0, 0), name, font=name_font)
    name_w = name_bbox[2] - name_bbox[0]
    draw.text(((W - name_w) // 2, 370), name, fill=(20, 20, 20), font=name_font)

    phone_bbox = draw.textbbox((0, 0), phone, font=phone_font)
    phone_w = phone_bbox[2] - phone_bbox[0]
    draw.text(((W - phone_w) // 2, 455), phone, fill=(110, 110, 110), font=phone_font)

    qr_img = Image.open(BytesIO(qr_png_bytes)).convert("RGB")
    qr_size = 520
    qr_img = qr_img.resize((qr_size, qr_size), Image.NEAREST)
    qr_y = 540
    canvas.paste(qr_img, ((W - qr_size) // 2, qr_y))

    hint_font = _load_font(22)
    hint = "Scanne pour m'ajouter à tes contacts"
    hint_bbox = draw.textbbox((0, 0), hint, font=hint_font)
    hint_w = hint_bbox[2] - hint_bbox[0]
    draw.text(((W - hint_w) // 2, qr_y + qr_size + 30), hint, fill=(140, 140, 140), font=hint_font)

    buf = BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


st.set_page_config(
    page_title="Mon QR Code | Thomas",
    page_icon="📱",
    layout="wide",
)

render_sidebar()

st.title("📱 Mon QR Code de contact")
st.caption("Un QR code à garder sur le téléphone pour partager mon contact en un scan.")
st.divider()

vcard_str, (used_size, used_quality) = build_vcard(NAME, PHONE, PHOTO_PATH)
qr_png = generate_qr_png(vcard_str)
card_png = compose_card_png(qr_png, PHOTO_PATH, NAME, PHONE)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("🪪 Carte visuelle")
    st.caption("À sauvegarder dans la galerie du téléphone.")
    st.image(card_png, use_container_width=True)
    st.download_button(
        "⬇️ Télécharger la carte (PNG)",
        data=card_png,
        file_name="thomas_contact_card.png",
        mime="image/png",
        type="primary",
        use_container_width=True,
    )

with col2:
    st.subheader("🔲 QR code seul")
    st.caption("Le QR code pur, vCard avec photo intégrée.")
    st.image(qr_png, width=400)
    st.download_button(
        "⬇️ Télécharger le QR (PNG)",
        data=qr_png,
        file_name="thomas_qr.png",
        mime="image/png",
        use_container_width=True,
    )
    st.download_button(
        "⬇️ Télécharger la vCard (.vcf)",
        data=vcard_str.encode("utf-8"),
        file_name="thomas.vcf",
        mime="text/vcard",
        use_container_width=True,
    )

st.divider()

st.markdown(
    """
    ### Comment l'utiliser
    1. Télécharge la **carte visuelle** et sauvegarde-la dans la galerie de ton téléphone.
    2. Quand tu veux partager ton contact, ouvre l'image en plein écran.
    3. La personne en face scanne avec son appareil photo → le contact est ajouté avec ta photo.

    > 💡 Tout est généré **localement** : aucun appel réseau, aucune donnée envoyée à un service externe.
    """
)

with st.expander("🔍 Détails techniques"):
    st.markdown(
        f"""
        - **Photo embarquée** : {used_size}×{used_size} px, JPEG qualité {used_quality}
        - **Taille de la vCard** : {len(vcard_str.encode("utf-8"))} octets (limite ~{VCARD_BYTE_LIMIT})
        - **Format** : vCard 3.0 avec champs `FN`, `N`, `TEL`, `PHOTO` (base64)
        - **Correction d'erreur QR** : niveau L (faible) pour maximiser la capacité utile
        """
    )
    preview = vcard_str.split("PHOTO")[0] + "PHOTO;ENCODING=b;TYPE=JPEG:[…base64 photo…]\r\nEND:VCARD"
    st.code(preview, language="text")
