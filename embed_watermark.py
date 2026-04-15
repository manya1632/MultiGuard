#!/usr/bin/env python3
"""
embed_watermark.py
──────────────────
Embed a watermark derived from a userId and caption into an image using a
trained DualMark model.  Training / validation code is completely untouched;
this script is purely an inference utility.

Watermark bit layout (128 bits):
    [0  : 95 ]  →  first 96 bits of caption BLAKE3 hash
    [96 : 127]  →  32-bit userid BLAKE3 hash

Usage example:
    python embed_watermark.py \\
        --image    path/to/photo.png \\
        --userid   "alice" \\
        --caption  "Sunset over the mountains" \\
        --output   path/to/watermarked_photo.png \\
        --config   cfg/embed_DualMark.yaml
"""

import argparse
import os
import yaml
import torch
import numpy as np
from easydict import EasyDict
from PIL import Image
from torchvision import transforms

from network.Dual_Mark import Network
from hasher import generate_watermark_bits


# ── Image helpers ──────────────────────────────────────────────────────────────

def load_image(path: str, image_size: int) -> torch.Tensor:
    """
    Load an RGB image from disk and pre-process it into a (1, 3, H, W)
    tensor normalised to [-1, 1], matching the training pipeline.
    """
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    img = Image.open(path).convert("RGB")
    return tf(img).unsqueeze(0)


def save_image(tensor: torch.Tensor, path: str) -> None:
    """
    Save a (1, 3, H, W) tensor in [-1, 1] as a PNG file.
    Uses the same uint8 rounding as test_Dual_Mark.py to avoid any
    rounding artefacts that would differ from the test pipeline.
    """
    arr = (
        (tensor.squeeze(0).clamp(-1, 1).permute(1, 2, 0) + 1) / 2 * 255
    ).add(0.5).clamp(0, 255).to("cpu", torch.uint8).numpy()
    Image.fromarray(arr).save(path)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Embed a DualMark watermark derived from userId + caption."
    )
    parser.add_argument("--image",   required=True,
                        help="Path to the input (cover) image.")
    parser.add_argument("--userid",  required=True,
                        help="Content owner's user ID / username.")
    parser.add_argument("--caption", required=True,
                        help="Caption or description of the image.")
    parser.add_argument("--output",  required=True,
                        help="Path where the watermarked image will be saved.")
    parser.add_argument("--config",  default="cfg/embed_DualMark.yaml",
                        help="Path to the embed/test config YAML "
                             "(default: cfg/embed_DualMark.yaml).")
    args = parser.parse_args()

    # ── Load embed config ──────────────────────────────────────────────────────
    with open(args.config, "r") as f:
        cfg = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    result_folder   = "results/" + cfg.result_folder
    model_epoch     = cfg.model_epoch
    strength_factor = float(cfg.get("strength_factor", 1.0))

    # Load the matching training config from the result folder
    with open(os.path.join(result_folder, "train_DualMark.yaml"), "r") as f:
        train_cfg = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    image_size     = train_cfg.image_size
    message_length = train_cfg.message_length
    message_range  = train_cfg.message_range

    if message_length != 128:
        raise ValueError(
            f"embed_watermark.py requires message_length == 128 "
            f"(96 caption bits + 32 userid bits), but got {message_length}."
        )

    # ── Generate watermark from userId + caption ───────────────────────────────
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    watermark = generate_watermark_bits(args.userid, args.caption, message_range).to(device)
    # watermark: (1, 128) float32, values ±message_range

    # Decode watermark back to bit string for the user's reference
    wm_bits = "".join(["1" if v > 0 else "0" for v in watermark[0].tolist()])

    print("=" * 60)
    print("WATERMARK GENERATION")
    print("=" * 60)
    print(f"  User ID        : {args.userid}")
    print(f"  Caption        : {args.caption}")
    print(f"  Caption bits   [0:95]   : {wm_bits[:96]}")
    print(f"  UserID  bits   [96:127] : {wm_bits[96:]}")
    print("=" * 60)

    # ── Load trained model ─────────────────────────────────────────────────────
    network = Network(
        message_length,
        train_cfg.noise_layers.pool_R,
        train_cfg.noise_layers.pool_F,
        device,
        batch_size=1,
        lr=train_cfg.lr,
        beta1=train_cfg.beta1,
        attention_encoder=train_cfg.attention_encoder,
        attention_decoder=train_cfg.attention_decoder,
        weight=train_cfg.weight,
    )

    ec_path = os.path.join(result_folder, "models", f"EC_{model_epoch}.pth")
    if not os.path.exists(ec_path):
        raise FileNotFoundError(
            f"Model checkpoint not found: {ec_path}\n"
            f"Check result_folder and model_epoch in {args.config}."
        )
    network.load_model_ed(ec_path)
    network.encoder_decoder.eval()

    print(f"  Model loaded   : {ec_path}")

    # ── Encode image ───────────────────────────────────────────────────────────
    image = load_image(args.image, image_size).to(device)

    with torch.no_grad():
        # encoder outputs the residual-augmented image
        encoded = network.encoder_decoder.module.encoder(image, watermark)
        # strength_factor blends residual: 1.0 = full watermark strength
        encoded = image + (encoded - image) * strength_factor

    # ── Save watermarked image ─────────────────────────────────────────────────
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    save_image(encoded, args.output)

    print(f"  Output saved   : {args.output}")
    print("=" * 60)
    print("Done. Watermarked image saved successfully.")


if __name__ == "__main__":
    main()
