# Scaffold for COCO captioning training (fill TODOs before running)
import argparse
from pathlib import Path

def main(args):
    data_root = Path(args.data_root)
    ann_train = data_root / "annotations" / "captions_train2017.json"
    img_train = data_root / "train2017"
    assert ann_train.exists() and img_train.exists(), "COCO train2017 not found under data_root"
    print("Scaffold only. Implement dataset, model, and training loop.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/coco")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    main(args)
