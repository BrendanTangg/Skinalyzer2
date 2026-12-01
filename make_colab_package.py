"""
Pack the app-style face crops into one zip for training on Google Colab.

- Every crop is shrunk so its long side is at most MAX_SIDE px (training resizes to
  1024 anyway, so no detail the model uses is lost). Smaller crops are left as they are.
- Labels are copied unchanged (YOLO labels are fractions of the image size).
- yolo26m.pt is included so Colab starts from the exact same weights as the laptop run.

Output: colab/acne04v2_crops_1600.zip   (upload to Google Drive, folder "Skinalyzer2")

Usage:
    python make_colab_package.py
"""

import shutil
import zipfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE / "datasets/acne04v2_crops"
OUT_DIR = HERE / "colab"
STAGE = OUT_DIR / "acne04v2_crops_1600"
ZIP = OUT_DIR / "acne04v2_crops_1600.zip"
MAX_SIDE = 1600

YAML = """# Acne04-v2 photos cropped to the face like the app does, long side <= 1600 px.
# Research use only: ACNE04 is 'free for academic usage'; Acne04-v2 states no license.
path: /content/acne04v2_crops_1600
train: images/train
val: images/val
test: images/test
names:
  0: acne
"""


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    shrunk = kept = boxes = 0
    for part in ("train", "val", "test"):
        (STAGE / "images" / part).mkdir(parents=True)
        (STAGE / "labels" / part).mkdir(parents=True)
        for img in sorted((SRC / "images" / part).glob("*.jpg")):
            with Image.open(img) as im:
                im.load()
                if max(im.size) > MAX_SIDE:
                    s = MAX_SIDE / max(im.size)
                    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
                    shrunk += 1
                else:
                    kept += 1
                im.save(STAGE / "images" / part / img.name, quality=95)
            label = SRC / "labels" / part / (img.stem + ".txt")
            shutil.copy2(label, STAGE / "labels" / part / label.name)
            boxes += sum(1 for line in label.read_text().splitlines() if line.strip())
    (STAGE / "data.yaml").write_text(YAML)
    shutil.copy2(HERE / "yolo26m.pt", STAGE / "yolo26m.pt")

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:   # JPEGs don't compress further
        for f in sorted(STAGE.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(OUT_DIR))
    shutil.rmtree(STAGE)   # only the zip is needed
    print(f"Shrunk {shrunk} crops to <= {MAX_SIDE} px, kept {kept} as they were, {boxes} boxes copied")
    print(f"Package: {ZIP}  ({ZIP.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
