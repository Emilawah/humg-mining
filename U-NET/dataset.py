import os
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms
import random

DATA_DIR       = "data"
IMAGES_ZIP     = os.path.join(DATA_DIR, "images.zip")
JSONS_ZIP      = os.path.join(DATA_DIR, "jsons.zip")
IMAGES_EXTRACT = os.path.join(DATA_DIR, "images")
JSONS_EXTRACT  = os.path.join(DATA_DIR, "jsons")
MASKS_DIR      = os.path.join(DATA_DIR, "masks")


def find_dir_with_ext(base, extensions):
    """
    Cherche recursivement le premier dossier contenant
    au moins un fichier avec l'une des extensions donnees.
    """
    for root, dirs, files in os.walk(base):
        if any(f.lower().endswith(tuple(extensions)) for f in files):
            return root
    return None


def extract_zips():
    os.makedirs(IMAGES_EXTRACT, exist_ok=True)
    os.makedirs(JSONS_EXTRACT,  exist_ok=True)

    # Images
    imgs_dir = find_dir_with_ext(IMAGES_EXTRACT, [".jpg", ".jpeg"])
    if imgs_dir is None:
        print(f"Extraction {IMAGES_ZIP}...")
        with zipfile.ZipFile(IMAGES_ZIP, "r") as z:
            z.extractall(IMAGES_EXTRACT)
        imgs_dir = find_dir_with_ext(IMAGES_EXTRACT, [".jpg", ".jpeg"])
    imgs = [f for f in os.listdir(imgs_dir) if f.lower().endswith((".jpg", ".jpeg"))]
    print(f"  Images : {len(imgs)} dans {imgs_dir}")

    # JSONs
    json_dir = find_dir_with_ext(JSONS_EXTRACT, [".json"])
    if json_dir is None:
        print(f"Extraction {JSONS_ZIP}...")
        with zipfile.ZipFile(JSONS_ZIP, "r") as z:
            z.extractall(JSONS_EXTRACT)
        json_dir = find_dir_with_ext(JSONS_EXTRACT, [".json"])
    jsons = [f for f in os.listdir(json_dir) if f.endswith(".json")]
    print(f"  JSONs  : {len(jsons)} dans {json_dir}")

    return imgs_dir, json_dir


def labelme_to_mask(json_path):
    with open(json_path) as f:
        data = json.load(f)
    h, w = data["imageHeight"], data["imageWidth"]
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    for shape in data.get("shapes", []):
        pts   = [tuple(p) for p in shape["points"]]
        stype = shape.get("shape_type", "polygon")
        if stype == "polygon" and len(pts) >= 3:
            draw.polygon(pts, fill=255)
        elif stype == "rectangle" and len(pts) == 2:
            x0 = min(pts[0][0], pts[1][0])
            y0 = min(pts[0][1], pts[1][1])
            x1 = max(pts[0][0], pts[1][0])
            y1 = max(pts[0][1], pts[1][1])
            draw.rectangle([x0, y0, x1, y1], fill=255)
        elif stype == "circle" and len(pts) == 2:
            x0, y0 = pts[0]; x1, y1 = pts[1]
            r = ((x1-x0)**2 + (y1-y0)**2) ** 0.5
            draw.ellipse([x0-r, y0-r, x0+r, y0+r], fill=255)
    return np.array(mask)


def convert_all_masks(json_dir):
    os.makedirs(MASKS_DIR, exist_ok=True)
    jsons = sorted([f for f in os.listdir(json_dir) if f.endswith(".json")])
    ok, skipped, errors = 0, 0, []
    for fname in jsons:
        stem      = os.path.splitext(fname)[0]
        json_path = os.path.join(json_dir, fname)
        mask_path = os.path.join(MASKS_DIR, stem + ".png")
        if os.path.exists(mask_path):
            skipped += 1; continue
        try:
            Image.fromarray(labelme_to_mask(json_path)).save(mask_path)
            ok += 1
        except Exception as e:
            errors.append((fname, str(e)))
    print(f"  Masques : {ok} generes | {skipped} deja presents")
    if errors:
        print(f"  {len(errors)} erreurs :")
        for f, e in errors[:3]:
            print(f"    {f} : {e}")
    return errors


def prepare_data():
    print("-- Preparation des donnees ------------------------------")
    imgs_dir, json_dir = extract_zips()
    convert_all_masks(json_dir)

    imgs  = sorted([f for f in os.listdir(imgs_dir) if f.lower().endswith((".jpg", ".jpeg"))])
    masks = sorted([f for f in os.listdir(MASKS_DIR) if f.endswith(".png")])

    img_stems  = {os.path.splitext(f)[0] for f in imgs}
    mask_stems = {os.path.splitext(f)[0] for f in masks}
    paired     = sorted(img_stems & mask_stems)

    print(f"  Paires valides : {len(paired)}")
    print("-" * 55 + "\n")
    return paired, imgs_dir


class SegDataset(Dataset):
    def __init__(self, paired_stems, imgs_dir, size=512, augment=False):
        self.stems    = paired_stems
        self.imgs_dir = imgs_dir
        self.size     = size
        self.augment  = augment

        self.tf_img = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std =[0.229, 0.224, 0.225])
        ])
        self.tf_mask = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        stem = self.stems[i]
        for ext in (".jpg", ".jpeg", ".JPG", ".JPEG"):
            img_path = os.path.join(self.imgs_dir, stem + ext)
            if os.path.exists(img_path):
                break
        mask_path = os.path.join(MASKS_DIR, stem + ".png")

        img  = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.augment:
            if random.random() > 0.5:
                img  = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() > 0.5:
                img  = img.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            angle = random.choice([0, 90, 180, 270])
            if angle:
                img  = img.rotate(angle)
                mask = mask.rotate(angle)

        return self.tf_img(img), (self.tf_mask(mask) > 0.5).float()


if __name__ == "__main__":
    paired, imgs_dir = prepare_data()
    ds = SegDataset(paired, imgs_dir, size=512)
    print(f"Dataset : {len(ds)} paires")
    img, mask = ds[0]
    print(f"Image  : {img.shape}")
    print(f"Masque : {mask.shape}  valeurs={mask.unique().tolist()}")
    print("dataset.py OK")