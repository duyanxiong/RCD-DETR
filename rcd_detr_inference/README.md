# RCD-DETR prediction and testing

This package runs five-class road-damage detection on images. It includes the RCD-DETR architecture YAML, the PyTorch inference components, and the checkpoint and dataset from the RDD2022 China experiment with data split seed 2 and training seed 0.

| Class ID | Label |
| --- | --- |
| 0 | D10 |
| 1 | D00 |
| 2 | D20 |
| 3 | Repair |
| 4 | D40 |

## Run a prediction

Use Python 3.10 and run these commands from the project directory.

```bash
python -m pip install -r requirements.txt
python predict.py /path/to/road.jpg --conf 0.25 --output runs/prediction.jpg
```

The script prints a JSON list of detections. Each detection includes a class ID, class name, confidence and four corner coordinates in original-image pixels. The `--output` option saves an annotated image. Inference uses CPU by default. With a CUDA-enabled PyTorch installation, use `--device cuda:0` to run prediction on a GPU.

The script loads the verified FP32 checkpoint, applies inference fusion and processes images at 640 × 640. The resulting fused model has 18,410,005 parameters. The [RCD-DETR configuration](configs/rcd-detr.yaml) records the architecture stored in the checkpoint.

## Test the checkpoint

The bundled `dataset/` contains the 3,060 training, 438 validation and 875 test image/label pairs in the seed-2 split. The evaluator uses the test pairs and checks their hashes against `dataset/manifest.csv`.

```bash
python evaluate.py --device cuda:0
```

Use `--device cpu` for CPU testing. The evaluator uses FP32 at 640 × 640 and writes precision, recall, AP50, AP50–95 and per-class AP to `runs/seed2-test.json`. It applies the original RT-DETR prediction matching and AP integration protocol. The default batch size is 1. Use `--batch-size 8` to match the original server evaluation batch size when GPU memory permits.

## Get the data and checkpoint

The full Release archive contains `weights/` and `dataset/` in their ready-to-use locations. The source checkout can be paired with those folders from the same Release. The loader checks the checkpoint SHA-256 against `weights/SHA256SUMS`. [Data source and license](dataset/README.md)

## Source attribution

This inference code is derived from the Ultralytics-based RCD-DETR fork. [AGPL-3.0 license](LICENSE)

The MambaOut and Diverse Branch Block implementations were adapted for RCD-DETR inference. The component files retain their upstream references. [MambaOut](https://github.com/yuweihao/MambaOut) · [Diverse Branch Block](https://github.com/DingXiaoH/DiverseBranchBlock) · [Apache-2.0 license](LICENSE-APACHE-2.0)
