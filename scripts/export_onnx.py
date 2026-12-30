"""Export a trained Murk-Depth student checkpoint to ONNX for the browser demo.

The exported graph takes RGB in [0, 1] with shape (1, 3, 336, 448) and returns
metric depth in metres with shape (1, 1, 336, 448). ImageNet normalisation and
the exp() of the log-depth head are inside the graph.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from murkjepa.models.depth_net import build_depth_net

HW = (336, 448)


class Exported(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, rgb):
        return self.net.predict_depth(rgb)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="best.pt from scripts/train_depth.py")
    parser.add_argument("output", type=Path, help="destination .onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    net = build_depth_net(cfg["model_size"], cfg.get("decoder_ch"))
    net.load_state_dict(state["model"])
    model = Exported(net).eval()

    dummy = torch.rand(1, 3, *HW)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (dummy,), str(args.output), input_names=["rgb"],
                      output_names=["depth"], opset_version=args.opset, dynamo=False)

    import onnxruntime as ort
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(dummy).numpy()
    got = session.run(None, {"rgb": dummy.numpy()})[0]
    rel = float(np.abs(got - expected).max() / np.abs(expected).max())
    params = sum(p.numel() for p in net.parameters())
    print(f"{args.output}: {params:,} params, step {state['step']}, max rel error {rel:.2e}")
    if rel > 1e-4:
        raise SystemExit("ONNX output does not match PyTorch")


if __name__ == "__main__":
    main()
