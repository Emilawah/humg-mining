"""
verify_dataset.py
-----------------
Lance ce script EN LOCAL sur ton PC pendant l'upload Drive.

Usage :
    python3 verify_dataset.py
"""

import os
import zipfile
import json
import random
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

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
    Gere le cas ou le zip cree un sous-dossier du meme nom.
    """
    for root, dirs, files in os.walk(base):
        if any(f.lower().endswith(tuple(extensions)) for f in files):
            return root
    return None


# ── 1. Verification des ZIPs ──────────────────────────────────────────────

def check_zips():
    print("-- 1. Verification des fichiers ZIP ---------------------")
    ok = True
    for zpath in [IMAGES_ZIP, JSONS_ZIP]:
        if os.path.exists(zpath):
            size_mb = os.path.getsize(zpath) / 1e6
            print(f"  OK  {zpath}  ({size_mb:.1f} Mo)")
        else:
            print(f"  MANQUANT : {zpath}")
            ok = False
    return ok


# ── 2. Extraction ─────────────────────────────────────────────────────────

def extract_and_check():
    print("\n-- 2. Extraction et verification ------------------------")
    os.makedirs(IMAGES_EXTRACT, exist_ok=True)
    os.makedirs(JSONS_EXTRACT,  exist_ok=True)

    # Images : on cherche d'abord si deja extraites, peu importe le sous-dossier
    imgs_dir = find_dir_with_ext(IMAGES_EXTRACT, [".jpg", ".jpeg"])
    if imgs_dir is None:
        print(f"  Extraction {IMAGES_ZIP}...")
        with zipfile.ZipFile(IMAGES_ZIP, "r") as z:
            z.extractall(IMAGES_EXTRACT)
        imgs_dir = find_dir_with_ext(IMAGES_EXTRACT, [".jpg", ".jpeg"])

    if imgs_dir is None:
        print(f"  ERREUR : aucune image JPG trouvee apres extraction de {IMAGES_ZIP}")
        return None, None, None, None

    imgs = sorted([f for f in os.listdir(imgs_dir) if f.lower().endswith((".jpg", ".jpeg"))])
    print(f"  {len(imgs)} images dans {imgs_dir}")
    print(f"  ex: {imgs[0]} ... {imgs[-1]}")

    # JSONs : meme logique
    json_dir = find_dir_with_ext(JSONS_EXTRACT, [".json"])
    if json_dir is None:
        print(f"  Extraction {JSONS_ZIP}...")
        with zipfile.ZipFile(JSONS_ZIP, "r") as z:
            z.extractall(JSONS_EXTRACT)
        json_dir = find_dir_with_ext(JSONS_EXTRACT, [".json"])

    if json_dir is None:
        print(f"  ERREUR : aucun JSON trouve apres extraction de {JSONS_ZIP}")
        return imgs, None, imgs_dir, None

    jsons = sorted([f for f in os.listdir(json_dir) if f.endswith(".json")])
    print(f"  {len(jsons)} JSONs dans {json_dir}")
    print(f"  ex: {jsons[0]} ... {jsons[-1]}")

    # Appariement par stem
    img_stems  = {os.path.splitext(f)[0] for f in imgs}
    json_stems = {os.path.splitext(f)[0] for f in jsons}
    only_imgs  = img_stems  - json_stems
    only_jsons = json_stems - img_stems

    print(f"\n  Paires image/JSON valides : {len(img_stems & json_stems)}")
    if only_imgs:
        print(f"  Images sans JSON : {sorted(only_imgs)[:5]}")
    if only_jsons:
        print(f"  JSONs sans image : {sorted(only_jsons)[:5]}")

    return imgs, jsons, imgs_dir, json_dir


# ── 3. Verification de quelques JSONs ─────────────────────────────────────

def check_json_sample(json_dir, jsons, n=5):
    print(f"\n-- 3. Verification de {min(n, len(jsons))} JSONs LabelMe ----------------")
    sample = random.sample(jsons, min(n, len(jsons)))
    shape_types = set()

    for fname in sample:
        path = os.path.join(json_dir, fname)
        try:
            with open(path) as f:
                data = json.load(f)
            keys_ok  = all(k in data for k in ["imageHeight", "imageWidth", "shapes"])
            n_shapes = len(data.get("shapes", []))
            types    = {s.get("shape_type", "?") for s in data.get("shapes", [])}
            shape_types |= types
            status = "OK" if keys_ok and n_shapes > 0 else "VIDE"
            print(f"  {status}  {fname} : {n_shapes} formes {types}  ({data['imageWidth']}x{data['imageHeight']})")
        except Exception as e:
            print(f"  ERREUR  {fname} : {e}")

    print(f"\n  Types d'annotations trouves : {shape_types}")
    return shape_types


# ── 4. Generation des masques ─────────────────────────────────────────────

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
            # min/max pour gerer tous les ordres de coins possibles dans LabelMe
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


def generate_masks(json_dir, jsons):
    print(f"\n-- 4. Generation des masques PNG ------------------------")
    os.makedirs(MASKS_DIR, exist_ok=True)

    # Supprimer les fichiers vides laisses par un run precedent en erreur
    for f in os.listdir(MASKS_DIR):
        fpath = os.path.join(MASKS_DIR, f)
        if os.path.getsize(fpath) == 0:
            os.remove(fpath)

    ok, skipped, errors = 0, 0, []
    for fname in jsons:
        stem      = os.path.splitext(fname)[0]
        json_path = os.path.join(json_dir, fname)
        mask_path = os.path.join(MASKS_DIR, stem + ".png")
        if os.path.exists(mask_path):
            skipped += 1
            continue
        try:
            mask = labelme_to_mask(json_path)
            Image.fromarray(mask).save(mask_path)
            ok += 1
        except Exception as e:
            errors.append((fname, str(e)))

    print(f"  {ok} generes | {skipped} deja presents")
    if errors:
        print(f"  {len(errors)} erreurs :")
        for f, e in errors[:3]:
            print(f"    {f} : {e}")
    return errors


# ── 5. Verification visuelle ──────────────────────────────────────────────

def visual_check(imgs, imgs_dir, n=4):
    print(f"\n-- 5. Verification visuelle ({n} exemples) --------------")

    mask_files   = sorted([f for f in os.listdir(MASKS_DIR) if f.endswith(".png")])
    mask_by_stem = {os.path.splitext(f)[0]: f for f in mask_files}
    img_by_stem  = {os.path.splitext(f)[0]: f for f in imgs}

    paired = [(img_by_stem[s], mask_by_stem[s]) for s in img_by_stem if s in mask_by_stem]

    if not paired:
        print("  Aucune paire image/masque disponible")
        return

    sample = random.sample(paired, min(n, len(paired)))
    os.makedirs("outputs", exist_ok=True)

    fig = plt.figure(figsize=(15, n * 4))
    gs  = gridspec.GridSpec(n, 3, figure=fig, hspace=0.35)
    coverages = []

    for row, (img_f, mask_f) in enumerate(sample):
        img      = Image.open(os.path.join(imgs_dir, img_f)).convert("RGB")
        mask     = Image.open(os.path.join(MASKS_DIR, mask_f)).convert("L")
        mask_rs  = np.array(mask.resize(img.size))
        cov      = (mask_rs > 127).mean() * 100
        coverages.append(cov)

        overlay = np.array(img).copy()
        overlay[mask_rs > 127] = [255, 70, 70]

        ax0 = fig.add_subplot(gs[row, 0]); ax0.imshow(img);               ax0.set_title(img_f, fontsize=8);             ax0.axis("off")
        ax1 = fig.add_subplot(gs[row, 1]); ax1.imshow(mask, cmap="gray"); ax1.set_title(f"Masque ({cov:.1f}% annote)"); ax1.axis("off")
        ax2 = fig.add_subplot(gs[row, 2]); ax2.imshow(overlay);           ax2.set_title("Superposition");               ax2.axis("off")

    fig.suptitle("Verification dataset - rouge = zone annotee", fontsize=13)
    out = "outputs/verification_dataset.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.show()
    print(f"  Figure sauvegardee : {out}")
    print(f"  Couverture moyenne : {np.mean(coverages):.1f}%")

    if np.mean(coverages) < 3:
        print("  Couverture tres faible - verifier les annotations")
    elif np.mean(coverages) > 85:
        print("  Couverture tres elevee - verifier les annotations")
    else:
        print("  Couverture coherente")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  VERIFICATION DU DATASET")
    print("=" * 55)

    if not check_zips():
        print("\nPlacer images.zip et jsons.zip dans le dossier data/")
        return

    imgs, jsons, imgs_dir, json_dir = extract_and_check()

    if imgs is None or jsons is None:
        print("\nExtraction echouee - voir les messages ci-dessus.")
        return

    check_json_sample(json_dir, jsons)
    errors = generate_masks(json_dir, jsons)
    visual_check(imgs, imgs_dir, n=4)

    print("\n" + "=" * 55)
    total_masks = len([f for f in os.listdir(MASKS_DIR) if f.endswith(".png")])
    print(f"  Dataset pret : {len(imgs)} images | {total_masks} masques")
    if errors:
        print(f"  Attention : {len(errors)} masques non generes")
    print("  Lancer train.py sur Colab quand le Drive est pret")
    print("=" * 55)


if __name__ == "__main__":
    main()