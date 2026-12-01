"""Detect five RDD2022 damage classes in one image with RCD-DETR."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from rcd_detr.checkpoint import WEIGHTS, load_rcd_detr


IMAGE_SIZE = 640


def image_tensor(image):
    resized = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    pixels = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(pixels)


def preprocess(image, device):
    return image_tensor(image).unsqueeze(0).to(device, dtype=torch.float32).div_(255)


def detections(output, names, image_shape, confidence):
    coords = output[:, :4]
    scores, class_ids = output[:, 4:].max(dim=1)
    selected = scores > confidence
    centers, half_sizes = coords[selected, :2], coords[selected, 2:] / 2
    height, width = image_shape[:2]
    boxes = torch.cat((centers - half_sizes, centers + half_sizes), dim=1)
    boxes *= output.new_tensor((width, height, width, height))
    return [
        {"class_id": index, "class_name": names[index], "confidence": score, "xyxy": box}
        for index, score, box in zip(class_ids[selected].tolist(), scores[selected].tolist(), boxes.tolist())
    ]


def save_annotated(path, image, results):
    for result in results:
        x1, y1, x2, y2 = (round(v) for v in result["xyxy"])
        color = (40, 200, 40)
        label = f'{result["class_name"]} {result["confidence"]:.2f}'
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (max(0, x1), max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Could not encode the result using {path.suffix}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device such as cuda:0")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold from 0 to 1")
    parser.add_argument("--output", type=Path, help="Optional annotated image, .jpg or .png")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.output is not None:
        if args.output.suffix.lower() not in (".jpg", ".png"):
            parser.error("--output must end in .jpg or .png")
        if args.output.resolve() == args.image.resolve():
            parser.error("Choose a different path for the annotated image.")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    image = cv2.imdecode(np.frombuffer(args.image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Could not decode {args.image}")

    model = load_rcd_detr(args.weights).fuse().to(device)
    with torch.inference_mode():
        raw = model(preprocess(image, device))[0].cpu()
    results = detections(raw, model.names, image.shape, args.conf)
    if args.output is not None:
        save_annotated(args.output, image, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
