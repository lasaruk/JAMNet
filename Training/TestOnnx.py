"""Tests for ONNX export structure and numerical PyTorch compatibility."""

import tempfile
import unittest
from pathlib import Path

import torch
import onnx
import numpy as np
import onnxruntime as ort

try:
    from .ModelConfig import ModelConfig
    from .OnnxExporter import OnnxExporter
    from .OnnxNetwork import OnnxNetwork
    from .TransformerNetwork import TransformerNetwork
except ImportError:
    from ModelConfig import ModelConfig
    from OnnxExporter import OnnxExporter
    from OnnxNetwork import OnnxNetwork
    from TransformerNetwork import TransformerNetwork


class TestOnnx(unittest.TestCase):
    def test_export_has_expected_inputs_and_outputs(self):
        """
        Export a small model and validate ONNX graph structure.

        return : None.
        """
        config = ModelConfig(
            hidden_size=32,
            transformer_layers=1,
            attention_heads=4,
            mlp_size=64,
        )
        network = TransformerNetwork(config).eval()

        with tempfile.TemporaryDirectory() as directory:
            path = OnnxExporter(config).export(
                network,
                Path(directory) / "JAMNet.onnx",
            )
            model = onnx.load(str(path))
            onnx.checker.check_model(model)

            input_names = [value.name for value in model.graph.input]
            output_names = [value.name for value in model.graph.output]
            self.assertEqual(
                input_names,
                ["event_features", "padding_mask", "desire_features"],
            )
            self.assertEqual(len(output_names), 20)

    def test_flat_wrapper_matches_network_shapes(self):
        """
        Verify flat ONNX wrapper emits one tensor per instrument attribute.

        return : None.
        """
        config = ModelConfig(
            hidden_size=32,
            transformer_layers=1,
            attention_heads=4,
            mlp_size=64,
        )
        network = TransformerNetwork(config).eval()
        wrapped = OnnxNetwork(network).eval()
        event_features = torch.zeros(2, 100, 102)
        padding_mask = torch.ones(2, 100, dtype=torch.bool)
        padding_mask[:, :3] = False
        desire_features = torch.zeros(2, 30)

        with torch.no_grad():
            outputs = wrapped(
                event_features,
                padding_mask,
                desire_features,
            )

        self.assertEqual(len(outputs), 20)
        self.assertEqual(outputs[0].shape, (2, 10, 6))
        self.assertEqual(outputs[1].shape, (2, 10, 88))

    def test_onnxruntime_matches_pytorch(self):
        """
        Compare ONNX Runtime output tensors with PyTorch within tolerance.

        return : None.
        """
        config = ModelConfig(
            hidden_size=32,
            transformer_layers=1,
            attention_heads=4,
            mlp_size=64,
        )
        network = TransformerNetwork(config).eval()

        with tempfile.TemporaryDirectory() as directory:
            path = OnnxExporter(config).export(
                network,
                Path(directory) / "JAMNet.onnx",
            )
            event_features = torch.zeros(2, 100, 102)
            padding_mask = torch.ones(2, 100, dtype=torch.bool)
            padding_mask[:, :3] = False
            desire_features = torch.zeros(2, 30)

            with torch.no_grad():
                pytorch_outputs = OnnxNetwork(network)(
                    event_features,
                    padding_mask,
                    desire_features,
                )

            session = ort.InferenceSession(
                str(path),
                providers=["CPUExecutionProvider"],
            )
            runtime_outputs = session.run(
                None,
                {
                    "event_features": event_features.numpy(),
                    "padding_mask": padding_mask.numpy(),
                    "desire_features": desire_features.numpy(),
                },
            )

            self.assertEqual(len(runtime_outputs), 20)
            for pytorch_output, runtime_output in zip(
                pytorch_outputs,
                runtime_outputs,
            ):
                np.testing.assert_allclose(
                    pytorch_output.numpy(),
                    runtime_output,
                    rtol=1e-4,
                    atol=1e-5,
                )


if __name__ == "__main__":
    unittest.main()
