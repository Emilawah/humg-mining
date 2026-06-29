import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from model   import UNet
from dataset import prepare_data, SegDataset

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH = "unet_model.pth"
EPOCHS     = 50
BATCH_SIZE = 4
LR         = 1e-4
IMG_SIZE   = 512
VAL_SPLIT  = 0.15
# ─────────────────────────────────────────────


def dice_loss(pred, target, smooth=1.0):
    pred   = torch.sigmoid(pred).view(-1)
    target = target.view(-1)
    inter  = (pred * target).sum()
    return 1 - (2 * inter + smooth) / (pred.sum() + target.sum() + smooth)

def combined_loss(pred, target):
    return nn.BCEWithLogitsLoss()(pred, target) + dice_loss(pred, target)

def iou_score(pred, target, threshold=0.5):
    pred  = (torch.sigmoid(pred) > threshold).float()
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return (inter / (union + 1e-6)).item()


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")
    if device == "cpu":
        print("Pas de GPU detecte. Sur Colab : Execution > Modifier le type d'execution > GPU T4\n")

    # 1. Preparer les donnees (dezip + masques)
    paired, imgs_dir = prepare_data()

    # 2. Split train / val
    dataset = SegDataset(paired, imgs_dir, size=IMG_SIZE, augment=True)
    n_val   = max(1, int(len(dataset) * VAL_SPLIT))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    print(f"Train : {n_train} | Val : {n_val}\n")

    # 3. Modele
    model     = UNet().to(device)
    optim_    = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim_, mode="min", patience=5, factor=0.5
    )

    best_val_loss  = float("inf")
    patience_count = 0
    EARLY_STOP     = 10

    # 4. Boucle d'entrainement
    for epoch in range(1, EPOCHS + 1):

        model.train()
        tl, ti = 0, 0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            pred = model(imgs)
            loss = combined_loss(pred, masks)
            optim_.zero_grad(); loss.backward(); optim_.step()
            tl += loss.item(); ti += iou_score(pred, masks)

        model.eval()
        vl, vi = 0, 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                pred = model(imgs)
                vl += combined_loss(pred, masks).item()
                vi += iou_score(pred, masks)

        tl /= len(train_loader); vl /= len(val_loader)
        ti /= len(train_loader); vi /= len(val_loader)

        print(f"Epoch {epoch:3d}/{EPOCHS} | Train loss {tl:.4f}  IoU {ti:.3f} | Val loss {vl:.4f}  IoU {vi:.3f}")
        scheduler.step(vl)

        if vl < best_val_loss:
            best_val_loss  = vl
            patience_count = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  -> Modele sauvegarde (val loss={vl:.4f})")
        else:
            patience_count += 1
            if patience_count >= EARLY_STOP:
                print(f"\nEarly stopping a l'epoch {epoch}")
                break

    print(f"\nTermine. Meilleure val loss : {best_val_loss:.4f}")
    print(f"Modele : {MODEL_PATH}")


if __name__ == "__main__":
    train()