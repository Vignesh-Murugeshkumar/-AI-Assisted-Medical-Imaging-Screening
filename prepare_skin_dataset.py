"""
prepare_skin_dataset.py
========================
The skin cancer dataset uses a Train/Test folder-per-class layout but has
NO validation split.  YOLO classify expects:
    data_dir/
        train/
        val/       ← missing
        test/

This script creates a `val/` split by moving ~15 % of the Train images
into a new Val folder (stratified per class, deterministic seed).

Run once before training:
    python prepare_skin_dataset.py
"""

import os
import shutil
import random

from config import DATASETS

SEED = 42
VAL_RATIO = 0.15  # fraction of train to hold out for validation

def main():
    skin_cfg = DATASETS["skin"]
    data_dir = skin_cfg["data_dir"]

    train_dir = os.path.join(data_dir, "Train")
    val_dir   = os.path.join(data_dir, "Val")
    test_dir  = os.path.join(data_dir, "Test")

    if not os.path.isdir(train_dir):
        print(f"[ERROR] Train folder not found: {train_dir}")
        return

    if os.path.isdir(val_dir):
        print(f"[SKIP] Val folder already exists: {val_dir}")
        print("       Delete it manually if you want to regenerate.")
        return

    print(f"Creating validation split ({VAL_RATIO*100:.0f}%) from Train …")

    rng = random.Random(SEED)
    total_moved = 0

    for cls_name in sorted(os.listdir(train_dir)):
        cls_train = os.path.join(train_dir, cls_name)
        if not os.path.isdir(cls_train):
            continue

        files = sorted(os.listdir(cls_train))
        rng.shuffle(files)

        n_val = max(1, int(len(files) * VAL_RATIO))
        val_files = files[:n_val]

        cls_val = os.path.join(val_dir, cls_name)
        os.makedirs(cls_val, exist_ok=True)

        for fname in val_files:
            src = os.path.join(cls_train, fname)
            dst = os.path.join(cls_val, fname)
            shutil.move(src, dst)

        total_moved += n_val
        print(f"  {cls_name:35s}  {n_val:>4d} images → Val")

    print(f"\nDone.  {total_moved} images moved to {val_dir}")
    print(f"Remaining Train images and Test images are untouched.")


# ── Rename Test → test, Train → train for YOLO compatibility ─────────
def normalize_folder_names():
    """YOLO classify expects lowercase: train/ val/ test/."""
    skin_cfg = DATASETS["skin"]
    data_dir = skin_cfg["data_dir"]

    renames = [
        ("Train", "train"),
        ("Test",  "test"),
        ("Val",   "val"),
    ]
    for old, new in renames:
        old_path = os.path.join(data_dir, old)
        new_path = os.path.join(data_dir, new)
        if os.path.isdir(old_path) and not os.path.isdir(new_path):
            os.rename(old_path, new_path)
            print(f"  Renamed {old} → {new}")


if __name__ == "__main__":
    main()
    print()
    normalize_folder_names()
    print("\n[INFO] Skin dataset is now ready for YOLO classify training.")
