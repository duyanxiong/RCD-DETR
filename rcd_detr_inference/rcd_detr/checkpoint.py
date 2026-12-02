"""Load the released checkpoint with its RCD-DETR inference components."""

import hashlib
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from . import blocks, conv, decoder, mambaout, rep_block
from .model import RTDETRDetectionModel


WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
WEIGHTS = WEIGHTS_DIR / "rcd-detr-rdd2022-cn-5cls-split2-train0.pt"


class StoredTrainingState(nn.Module):
    """Unpickling target for unused training objects in the original checkpoint."""


CHECKPOINT_CLASSES = {
    "ultralytics.nn.tasks": {"RTDETRDetectionModel": RTDETRDetectionModel},
    "ultralytics.nn.modules.conv": {"Conv": conv.Conv},
    "ultralytics.nn.modules.head": {"RTDETRDecoder": decoder.RTDETRDecoder},
    "ultralytics.nn.modules.transformer": {
        cls.__name__: cls for cls in (
            decoder.AIFI, decoder.MLP, decoder.MSDeformAttn,
            decoder.DeformableTransformerDecoder, decoder.DeformableTransformerDecoderLayer,
        )
    },
    "ultralytics.nn.backbone.MambaOut": {
        "GatedCNNBlock_BCHW": mambaout.GatedCNNBlock_BCHW,
        "LayerNormGeneral": mambaout.LayerNormGeneral,
    },
    "ultralytics.nn.extra_modules.block": {
        cls.__name__: cls for cls in (
            blocks.C2f_MambaOut, blocks.ADown, blocks.DySample, blocks.Fusion, blocks.DBBC3,
            blocks.CGAFusion, blocks.SpatialAttention_CGA, blocks.ChannelAttention_CGA, blocks.PixelAttention_CGA,
        )
    },
    "ultralytics.nn.extra_modules.rep_block": {
        cls.__name__: cls for cls in (rep_block.DiverseBranchBlock, rep_block.BNAndPadLayer, rep_block.IdentityBasedConv1x1)
    },
    "ultralytics.models.utils.loss": {"RTDETRDetectionLoss": StoredTrainingState},
    "ultralytics.models.utils.ops": {"HungarianMatcher": StoredTrainingState},
    "ultralytics.utils.loss": {"FocalLoss": StoredTrainingState, "VarifocalLoss": StoredTrainingState},
    "ultralytics.utils": {"IterableSimpleNamespace": SimpleNamespace},
}


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("ultralytics."):
            return CHECKPOINT_CLASSES[module][name]
        if (module, name) == ("dill._dill", "_load_type"):
            return _legacy_builtin
        return super().find_class(module, name)


def _legacy_builtin(name):
    # The source checkpoint used dill to store the built-in set type.
    if name != "set":
        raise pickle.UnpicklingError(f"Unsupported type in the released checkpoint: {name}")
    return set


def load_rcd_detr(weights=WEIGHTS):
    """Verify and load the released five-class model as an FP32 CPU module."""
    expected = (WEIGHTS_DIR / "SHA256SUMS").read_text(encoding="utf-8").split()[0]
    with Path(weights).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Checkpoint SHA-256 differs from the released RCD-DETR checkpoint.")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False, pickle_module=sys.modules[__name__])
    model = checkpoint.get("ema") or checkpoint["model"]
    if hasattr(model, "criterion"):
        del model.criterion
    return model.float().eval().requires_grad_(False)
