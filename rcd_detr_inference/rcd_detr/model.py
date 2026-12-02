# Derived from Ultralytics YOLO, AGPL-3.0 license.

import torch
from torch import nn

from .conv import Conv, fuse_conv_and_bn
from .rep_block import DiverseBranchBlock


class RTDETRDetectionModel(nn.Module):
    """Run the RCD-DETR layer graph stored in the checkpoint."""

    def forward(self, features):
        outputs = []
        for layer in self.model[:-1]:
            source = layer.f
            if isinstance(source, list):
                features = [features if i == -1 else outputs[i] for i in source]
            elif source != -1:
                features = outputs[source]
            features = layer(features)
            outputs.append(features if layer.i in self.save else None)
        head = self.model[-1]
        return head([outputs[i] for i in head.f])

    @torch.no_grad()
    def fuse(self):
        """Fold Conv–BN and Diverse Branch Block branches for inference."""
        self.eval()
        for layer in self.modules():
            if isinstance(layer, Conv) and hasattr(layer, "bn"):
                layer.conv = fuse_conv_and_bn(layer.conv, layer.bn)
                del layer.bn
                layer.forward = layer.forward_fuse
            if isinstance(layer, DiverseBranchBlock):
                layer.switch_to_deploy()
        return self
