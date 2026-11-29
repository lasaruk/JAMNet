"""Flat ONNX-compatible view of the JAMNet transformer network."""

from __future__ import annotations

import torch
from torch import nn

try:
    from .TransformerNetwork import TransformerNetwork
except ImportError:
    from TransformerNetwork import TransformerNetwork


class OnnxNetwork(nn.Module):
    def __init__(self, network: TransformerNetwork) -> None:
        """
        Wrap a transformer network with ONNX-compatible outputs.

        network : Trained transformer network.
        """
        super().__init__()
        self.network = network

    def forward(
        self,
        event_features: torch.Tensor,
        padding_mask: torch.Tensor,
        desire_features: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Run the network and flatten all instrument outputs into tensors.

        event_features : Event feature batch.
        padding_mask : Padded-event mask.
        desire_features : Desire feature batch.

        return : Five output tensors for each of four instrument heads.
        """
        outputs = self.network(
            event_features,
            padding_mask,
            desire_features,
        )
        flat = []
        for instrument in ("drums", "bass", "pad", "rhythm"):
            flat.extend(
                (
                    outputs[instrument]["event_type"],
                    outputs[instrument]["pitch"],
                    outputs[instrument]["relative_time"],
                    outputs[instrument]["velocity"],
                    outputs[instrument]["duration"],
                )
            )
        return tuple(flat)
