"""
Génère localement un QR code de contact (vCard 3.0) + une carte visuelle PNG.

Usage:
    pip install 'qrcode[pil]>=7.4.0' pillow
    python scripts/generate_qr.py

Sortie (dossier `private/`, ignoré par git) :
    private/thomas_qr.png            — QR code seul
    private/thomas_contact_card.png  — carte avec photo + prénom + QR (à mettre sur le tél)
    private/thomas.vcf               — fichier vCard standalone

Aucune connexion réseau. Tout est généré en local.
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import qrcode
from PIL import Image, ImageDraw, ImageFont

NAME = "Thomas"
PHONE = "+33622515934"
ROOT = Path(__file__).resolve().parent.parent
PHOTO_PATH = ROOT / "assets" / "photo_thomas.png"
OUT_DIR = ROOT / "private"
VCARD_BYTE_LIMIT = 2900


def _photo_to_jpeg_b64(photo_path: Path, size: int, quality: int) -> str:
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


def build_vcard(name: str, phone: str, photo_path: Path) -> tuple[str, int, int]:
    for size, quality in [(96, 40), (80, 30), (64, 25)]:
        b64 = _photo_to_jpeg_b64(photo_path, size, quality)
        vcard = _compose_vcard(name, phone, b64)
        if len(vcard.encode("utf-8")) <= VCARD_BYTE_LIMIT:
            return vcard, size, quality
    return vcard, size, quality


def generate_qr_image(vcard_str: str) -> Image.Image:
    qr = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=2,
    )
    qr.add_data(vcard_str)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").convert("RGB")


def _circular_photo(photo_path: Path, diameter: int) -> Image.Image:
    img = Image.open(photo_path).convert("RGB").resize((diameter, diameter), Image.LANCZOS)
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
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def compose_card(qr_img: Image.Image, photo_path: Path, name: str, phone: str) -> Image.Image:
    W, H = 720, 1180
    canvas = Image.new("RGB", (W, H), "white")

    photo_d = 280
    photo = _circular_photo(photo_path, photo_d)
    canvas.paste(photo, ((W - photo_d) // 2, 60), mask=photo)

    draw = ImageDraw.Draw(canvas)
    name_font = _load_font(64)
    phone_font = _load_font(32)
    hint_font = _load_font(22)

    nb = draw.textbbox((0, 0), name, font=name_font)
    draw.text(((W - (nb[2] - nb[0])) // 2, 370), name, fill=(20, 20, 20), font=name_font)

    pb = draw.textbbox((0, 0), phone, font=phone_font)
    draw.text(((W - (pb[2] - pb[0])) // 2, 455), phone, fill=(110, 110, 110), font=phone_font)

    qr_size = 520
    qr_resized = qr_img.resize((qr_size, qr_size), Image.NEAREST)
    qr_y = 540
    canvas.paste(qr_resized, ((W - qr_size) // 2, qr_y))

    hint = "Scanne pour m'ajouter à tes contacts"
    hb = draw.textbbox((0, 0), hint, font=hint_font)
    draw.text(((W - (hb[2] - hb[0])) // 2, qr_y + qr_size + 30), hint, fill=(140, 140, 140), font=hint_font)

    return canvas


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    vcard_str, size, quality = build_vcard(NAME, PHONE, PHOTO_PATH)
    qr_img = generate_qr_image(vcard_str)
    card_img = compose_card(qr_img, PHOTO_PATH, NAME, PHONE)

    qr_path = OUT_DIR / "thomas_qr.png"
    card_path = OUT_DIR / "thomas_contact_card.png"
    vcf_path = OUT_DIR / "thomas.vcf"

    qr_img.save(qr_path)
    card_img.save(card_path)
    vcf_path.write_text(vcard_str, encoding="utf-8")

    vcard_bytes = len(vcard_str.encode("utf-8"))
    print(f"Photo embarquée : {size}x{size} px, JPEG qualité {quality}")
    print(f"vCard           : {vcard_bytes} octets (limite ~{VCARD_BYTE_LIMIT})")
    print(f"QR              : {qr_img.size[0]}x{qr_img.size[1]} px")
    print()
    print("Générés :")
    print(f"  • {card_path.relative_to(ROOT)}  ← à transférer sur le téléphone")
    print(f"  • {qr_path.relative_to(ROOT)}")
    print(f"  • {vcf_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
