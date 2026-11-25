"""Compute-matched underwater place recognition training."""

from murkjepa.models.encoders import SmallCNN, build_encoder


def make_encoder(c):
    if c["encoder_size"] == "tiny":
        return SmallCNN(width=4, depth_blocks=(1, 1), emb_dim=c["emb_dim"])
    return build_encoder(c["encoder_size"], c["emb_dim"])
