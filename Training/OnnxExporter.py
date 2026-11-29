"""Export trained JAMNet networks to ONNX."""

from __future__ import annotations

from pathlib import Path

import torch

try:
    from .ModelConfig import ModelConfig
    from .OnnxNetwork import OnnxNetwork
    from .TransformerNetwork import TransformerNetwork
except ImportError:
    from ModelConfig import ModelConfig
    from OnnxNetwork import OnnxNetwork
    from TransformerNetwork import TransformerNetwork


class OnnxExporter:
    def __init__(self, config: ModelConfig) -> None:
        """
        Configure fixed export dimensions.

        config : Transformer model configuration.
        """
        self.config = config

    def export(
        self,
        network: TransformerNetwork,
        path: str | Path,
        batch_size: int = 1,
    ) -> Path:
        """
        Export a trained network to an ONNX model file.

        network : Transformer network to export.
        path : Destination ONNX file.
        batch_size : Example batch size used for export.

        return : Exported ONNX file path.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        wrapper = OnnxNetwork(network).eval()
        event_features = torch.zeros(
            batch_size,
            self.config.input_events,
            self.config.event_feature_size,
            dtype=torch.float32,
        )
        padding_mask = torch.ones(
            batch_size,
            self.config.input_events,
            dtype=torch.bool,
        )
        padding_mask[:, 0] = False
        desire_features = torch.zeros(
            batch_size,
            self.config.desire_feature_size,
            dtype=torch.float32,
        )

        output_names = []
        for instrument in ("drums", "bass", "pad", "rhythm"):
            output_names.extend(
                (
                    f"{instrument}_event_type",
                    f"{instrument}_pitch",
                    f"{instrument}_relative_time",
                    f"{instrument}_velocity",
                    f"{instrument}_duration",
                )
            )

        torch.onnx.export(
            wrapper,
            (event_features, padding_mask, desire_features),
            destination,
            input_names=[
                "event_features",
                "padding_mask",
                "desire_features",
            ],
            output_names=output_names,
            dynamic_axes={
                "event_features": {0: "batch"},
                "padding_mask": {0: "batch"},
                "desire_features": {0: "batch"},
                **{
                    name: {0: "batch"}
                    for name in output_names
                },
            },
            opset_version=18,
            do_constant_folding=True,
            dynamo=False,
        )
        return destination
