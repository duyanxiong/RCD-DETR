"""Evaluate the released RCD-DETR checkpoint on the bundled seed-2 test split."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from predict import IMAGE_SIZE, image_tensor
from rcd_detr.checkpoint import WEIGHTS, load_rcd_detr
from rcd_detr.metrics import correct_predictions, summarize, xyxy


DATASET = Path(__file__).resolve().parent / "dataset"
CLASSES = {0: "D10", 1: "D00", 2: "D20", 3: "Repair", 4: "D40"}


def test_records(dataset):
    with (dataset / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        records = sorted((row for row in csv.DictReader(stream) if row["split"] == "test"),
                         key=lambda row: row["filename"])
    filenames = {row["filename"] for row in records}
    images = dataset / "images/test"
    if len(records) != 875 or len(filenames) != 875 or filenames != {path.name for path in images.glob("*.jpg")}:
        raise ValueError("The dataset does not contain the 875 images of the bundled seed-2 test split.")
    return records


def read_pair(dataset, record):
    filename = record["filename"]
    image = (dataset / "images/test" / filename).read_bytes()
    label = (dataset / "labels/test" / Path(filename).with_suffix(".txt")).read_text(encoding="utf-8-sig")
    if (hashlib.sha256(image).hexdigest() != record["image_sha256"]
            or hashlib.sha256(label.encode("utf-8")).hexdigest() != record["label_sha256"]):
        raise ValueError(f"Image or label does not match the seed-2 manifest: {filename}")
    pixels = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"Could not decode {filename}")
    labels = np.array([line.split() for line in label.splitlines() if line.strip()], dtype=np.float32).reshape(-1, 5)
    _, unique = np.unique(labels, axis=0, return_index=True)
    if len(unique) != len(labels):
        labels = labels[unique]
    # Match the original validation transform's pixel-to-normalized round trip.
    labels[:, 1:] *= IMAGE_SIZE
    labels[:, 1:] *= 1 / IMAGE_SIZE
    return image_tensor(pixels), pixels.shape[:2], labels


def score_image(raw, shape, labels, thresholds):
    height, width = shape
    scores, classes = raw[:, 4:].max(dim=1)
    order = scores.argsort(descending=True)
    size = raw.new_tensor((width, height, width, height))
    scale = raw.new_tensor((width / IMAGE_SIZE, height / IMAGE_SIZE, width / IMAGE_SIZE, height / IMAGE_SIZE))
    boxes = xyxy(raw[order, :4] * IMAGE_SIZE) * scale
    targets = torch.from_numpy(labels).to(raw.device)
    target_boxes = xyxy(targets[:, 1:]) * size
    correct = correct_predictions(boxes, classes[order], target_boxes, targets[:, 0], thresholds)
    return correct, scores[order].cpu().numpy(), classes[order].cpu().numpy(), labels[:, 0]


@torch.inference_mode()
def evaluate(dataset, device, batch_size):
    records = test_records(dataset)
    model = load_rcd_detr(WEIGHTS).fuse().to(device)
    if model.names != CLASSES:
        raise ValueError("The checkpoint class order differs from the bundled dataset.")
    thresholds = torch.linspace(0.5, 0.95, 10).tolist()
    stats = []
    for start in range(0, len(records), batch_size):
        images, shapes, labels = zip(*(read_pair(dataset, row) for row in records[start:start + batch_size]))
        inputs = torch.stack(images).to(device, dtype=torch.float32).div_(255)
        stats.extend(score_image(raw, shape, label, thresholds)
                     for raw, shape, label in zip(model(inputs), shapes, labels))
        if len(stats) == len(records) or len(stats) % (batch_size * 25) == 0:
            print(f"Evaluated {len(stats)}/{len(records)} images", file=sys.stderr, flush=True)
    return {"split_seed": 2, "training_seed": 0, "split": "test", "images": len(records),
            "device": str(device), "batch_size": batch_size, **summarize(stats, CLASSES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device such as cuda:0")
    parser.add_argument("--batch-size", type=int, default=1, help="Images per forward pass (default: 1)")
    parser.add_argument("--output", type=Path, default=Path("runs/seed2-test.json"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    report = json.dumps(evaluate(args.dataset, device, args.batch_size), indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
