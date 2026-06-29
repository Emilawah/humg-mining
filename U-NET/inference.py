import os
import numpy as np
import torch
import rasterio
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from model import UNet

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH  = "unet_model.pth"
T1_PATH     = "outputs/image_T1.tif"
T2_PATH     = "outputs/image_T2.tif"
OUTPUT_DIR  = "outputs"
IMG_SIZE    = 512        # doit correspondre à l'entraînement
THRESHOLD   = 0.5        # seuil de binarisation (ajustable)
# ─────────────────────────────────────────────


def load_model(model_path, device):
    model = UNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Modèle loaded : {model_path}")
    return model


def run_inference(tiff_path, model, device, threshold=0.5):

    with rasterio.open(tiff_path) as src:
        arr     = src.read([1, 2, 3]).astype(np.float32)
        profile = src.profile

    # Normalisation Sentinel-2 : valeurs 0-10000 → 0-1
    arr = np.clip(arr / 10000.0, 0, 1)

    H_orig, W_orig = arr.shape[1], arr.shape[2]

    # Transformer en tensor normalisé ImageNet
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )
    ])
    img_np     = np.transpose(arr, (1, 2, 0))   # (C,H,W) → (H,W,C)
    img_tensor = tf(img_np).unsqueeze(0).to(device)

    # Redimension with a multiple of 32 (contrainte U-Net)
    H2 = (H_orig // 32) * 32
    W2 = (W_orig // 32) * 32
    if H2 != H_orig or W2 != W_orig:
        img_tensor = torch.nn.functional.interpolate(
            img_tensor, size=(H2, W2), mode="bilinear", align_corners=False
        )

    with torch.no_grad():
        pred = torch.sigmoid(model(img_tensor)).squeeze().cpu().numpy()

    # Return to original size
    if H2 != H_orig or W2 != W_orig:
        pred = np.array(
            Image.fromarray(pred).resize((W_orig, H_orig), Image.BILINEAR)
        )

    mask = (pred > threshold).astype(np.uint8)
    return mask, profile, pred   # pred = probabilités brutes (pour viz)


def save_geotiff(mask, profile, out_path):
    """Sauvegarde un masque binaire en GeoTIFF géoréférencé."""
    profile.update(count=1, dtype="uint8", compress="lzw")
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mask, 1)
    print(f"GeoTIFF sauvegardé : {out_path}")


def compute_change(mask_t1, mask_t2):
    """
    Calcule la carte de changement.
    Retourne :
        expansion  (1 = nouvelles constructions)
        demolition (1 = bâtiments disparus)
        stable     (1 = bâti présent aux deux dates)
    """
    diff       = mask_t2.astype(int) - mask_t1.astype(int)
    expansion  = (diff ==  1).astype(np.uint8)
    demolition = (diff == -1).astype(np.uint8)
    stable     = ((mask_t1 == 1) & (mask_t2 == 1)).astype(np.uint8)
    return expansion, demolition, stable


def print_stats(expansion, demolition, stable, profile):
    """Affiche les statistiques de changement."""
    print("\n── Statistiques ──────────────────────")
    print(f"  Pixels expansion  : {expansion.sum():>10,}")
    print(f"  Pixels démolition : {demolition.sum():>10,}")
    print(f"  Pixels stables    : {stable.sum():>10,}")

    # Surface si on connaît la résolution (en mètres)
    try:
        res = abs(profile["transform"][0])
        px  = res ** 2
        print(f"\n  Résolution pixel  : {res:.1f} m")
        print(f"  Surface expansion : {expansion.sum() * px / 1e4:,.1f} ha")
        print(f"  Surface démolition: {demolition.sum() * px / 1e4:,.1f} ha")
    except Exception:
        pass
    print("──────────────────────────────────────\n")


def visualize(mask_t1, mask_t2, expansion, demolition, stable, out_path):
    """Génère et sauvegarde la figure de comparaison."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Détection de changement urbain — U-Net", fontsize=14)

    axes[0].imshow(mask_t1, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Masque T1 (avant)")
    axes[0].axis("off")

    axes[1].imshow(mask_t2, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Masque T2 (après)")
    axes[1].axis("off")

    # Carte colorée
    rgb = np.zeros((*mask_t1.shape, 3), dtype=np.uint8)
    rgb[stable     == 1] = [160, 160, 160]   # gris  = stable
    rgb[expansion  == 1] = [220,  50,  50]   # rouge = expansion
    rgb[demolition == 1] = [ 50,  50, 220]   # bleu  = démolition

    axes[2].imshow(rgb)
    axes[2].set_title("Carte de changement")
    axes[2].axis("off")

    patches = [
        mpatches.Patch(color=(220/255, 50/255, 50/255), label="Expansion"),
        mpatches.Patch(color=(50/255, 50/255, 220/255), label="Démolition"),
        mpatches.Patch(color=(160/255, 160/255, 160/255), label="Stable"),
    ]
    axes[2].legend(handles=patches, loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Visualisation sauvegardée : {out_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}\n")

    # 1. Charger le modèle
    model = load_model(MODEL_PATH, device)

    # 2. Inférence T1 et T2
    print(f"Inférence sur {T1_PATH}...")
    mask_t1, profile, prob_t1 = run_inference(T1_PATH, model, device, THRESHOLD)
    print(f"  → {mask_t1.sum():,} pixels bâtis détectés")

    print(f"Inférence sur {T2_PATH}...")
    mask_t2, _, prob_t2 = run_inference(T2_PATH, model, device, THRESHOLD)
    print(f"  → {mask_t2.sum():,} pixels bâtis détectés")

    # 3. Sauvegarder les masques individuels
    save_geotiff(mask_t1, profile, os.path.join(OUTPUT_DIR, "mask_T1.tif"))
    save_geotiff(mask_t2, profile, os.path.join(OUTPUT_DIR, "mask_T2.tif"))

    # 4. Détection de changement
    expansion, demolition, stable = compute_change(mask_t1, mask_t2)
    print_stats(expansion, demolition, stable, profile)

    # 5. Sauvegarder la carte d'expansion (à uploader dans GEE)
    save_geotiff(expansion, profile, os.path.join(OUTPUT_DIR, "expansion_map.tif"))

    # 6. Visualisation
    visualize(
        mask_t1, mask_t2, expansion, demolition, stable,
        os.path.join(OUTPUT_DIR, "changement_visualisation.png")
    )


if __name__ == "__main__":
    main()