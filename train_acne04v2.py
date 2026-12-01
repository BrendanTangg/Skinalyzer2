"""
Train a new acne detector on the Acne04-v2 dataset (made by prepare_acne04v2.py).

Same model type as the current skinalyzer2.pt (YOLO26m), so the comparison is
about the data, not the model. Trained at imgsz 1024, the same size the app
uses for predictions: acne spots are small (often ~40 px across in a 3000+ px
photo), so a smaller training size would shrink many of them to a few pixels.

Results go to runs/detect/<NAME>/ ; the trained model is weights/best.pt there.

The full run starts from the generic yolo26m.pt (nothing from our own photos) and
trains on the app-style face crops (acne04v2_crops.yaml, made by prepare_app_crops.py).

Usage:
    python train_acne04v2.py            # full training run (long: hours)
    python train_acne04v2.py --quick    # 1 epoch on 10% of the photos, to check it works and time it
    python train_acne04v2.py --epochs 55   # shorter full run
    python train_acne04v2.py --resume   # continue a stopped run from its newest undamaged save
                                        # (backups epochN.pt are kept every SAVE_PERIOD epochs)
"""

import argparse
import re
from pathlib import Path

import torch
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
NAME = "EXP-009_acne04v2"   # experiment name = start of the output folder name
SAVE_PERIOD = 5             # also keep a backup copy epochN.pt every this many epochs (crash protection)
MODEL = "yolo26m.pt"        # starting weights: generic COCO-pretrained, no acne data of ours
DATA = HERE / "acne04v2_crops.yaml"   # app-style face crops of the ACNE04 photos, Acne04-v2 labels
IMGSZ = 1024
BATCH = 4                   # lower this to 2 if you get an out-of-memory error
EPOCHS = 100
PATIENCE = 20               # stop early if validation hasn't improved for this many epochs


def newest_good_checkpoint(run_dir):
    """last.pt, or the newest epochN.pt backup that isn't damaged (e.g. by a power cut)."""
    weights = run_dir / "weights"
    backups = sorted(weights.glob("epoch*.pt"), key=lambda p: -int(re.search(r"epoch(\d+)", p.name).group(1)))
    for path in [weights / "last.pt", *backups]:
        if not path.exists():
            continue
        try:
            torch.load(path, map_location="cpu", weights_only=False)
            return path
        except Exception:
            print(f"damaged, skipping: {path.name}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 epoch on 10%% of the data, as a test")
    ap.add_argument("--resume", action="store_true",
                    help="continue the newest stopped run from its newest undamaged save")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help=f"length of a full run (default {EPOCHS})")
    ap.add_argument("--finetune", type=int, metavar="EPOCHS",
                    help="short run: start from the current skinalyzer2.pt on the app-style face crops "
                         "(acne04v2_crops.yaml) for this many epochs")
    args = ap.parse_args()

    project = HERE / "runs/detect"
    if args.resume:
        run_dir = sorted(project.glob(NAME + "*"), key=lambda p: p.stat().st_mtime)[-1]
        ckpt = newest_good_checkpoint(run_dir)
        if ckpt is None:
            raise SystemExit(f"No undamaged save in {run_dir}/weights: start a new run instead.")
        print(f"Resuming {run_dir.name} from {ckpt.name}")
        YOLO(ckpt).train(resume=True)
        return

    if args.finetune:
        model, data, epochs, name = HERE / "skinalyzer2.pt", HERE / "acne04v2_crops.yaml", args.finetune, \
            f"{NAME}_finetune{args.finetune}ep"
    else:
        model, data, epochs, name = HERE / MODEL, DATA, args.epochs, f"{NAME}_{args.epochs}ep"
    if args.quick:
        epochs, name = 1, name + "_quicktest"

    YOLO(model).train(
        data=str(data),
        imgsz=IMGSZ,
        batch=BATCH,
        epochs=epochs,
        fraction=0.1 if args.quick else 1.0,
        patience=PATIENCE,
        save_period=-1 if args.quick else SAVE_PERIOD,
        warmup_epochs=min(3, max(1, epochs // 4)),   # short runs: don't spend most of them warming up
        workers=2,
        device=0,
        project=str(project),
        name=name,
        exist_ok=args.quick,   # quick tests overwrite each other; real runs never overwrite
        seed=0,
    )


if __name__ == "__main__":
    main()
