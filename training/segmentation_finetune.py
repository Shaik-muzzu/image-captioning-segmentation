# Scaffold for Mask R-CNN finetuning on VOC (fill TODOs)
import argparse
from pathlib import Path

def main(args):
    voc_root = Path(args.voc_root)
    assert voc_root.exists(), "VOC root not found"
    print("Scaffold only. Use torchvision references to implement training.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc_root", type=str, default="data/voc/VOCdevkit/VOC2012")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()
    main(args)
