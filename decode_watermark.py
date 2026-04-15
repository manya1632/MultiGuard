#!/usr/bin/env python3
"""
decode_watermark.py
───────────────────
Decode a DualMark watermark from a watermarked image and optionally:
  1. Claim copyright ownership  — verify last 32 bits match a userId hash
  2. Check caption integrity    — verify first 96 bits match a caption hash
  3. Detect image manipulation  — use the fragile spatial decoder to produce
                                  a per-pixel tamper probability map

Watermark bit layout (128 bits):
    [0  : 95 ]  →  first 96 bits of caption BLAKE3 hash  (integrity)
    [96 : 127]  →  32-bit userid BLAKE3 hash              (ownership)

The robust decoder (decoder_RF) is used to extract copyright / caption bits
because it is trained to survive JPEG compression, resizing, colour shifts, etc.

The fragile decoder (decoder_F_spatial) produces a (H × W) manipulation map;
it fires when face-swap or GAN-based attacks have altered pixel regions.

Usage examples:
    # Copyright claim only:
    python decode_watermark.py --image wm.png --userid "alice"

    # Caption integrity only:
    python decode_watermark.py --image wm.png --caption "Sunset over the mountains"

    # Full verification + save tamper map:
    python decode_watermark.py \\
        --image    wm.png \\
        --userid   "alice" \\
        --caption  "Sunset over the mountains" \\
        --save_map tamper_map.png

    # Tamper detection only:
    python decode_watermark.py --image wm.png --save_map tamper.png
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
from hasher import verify_watermark_bits


# ── Image helpers ──────────────────────────────────────────────────────────────

def load_image(path: str, image_size: int) -> torch.Tensor:
    """Load RGB image → (1, 3, H, W) tensor in [-1, 1]."""
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    img = Image.open(path).convert("RGB")
    return tf(img).unsqueeze(0)


def save_tamper_map(tensor: torch.Tensor, path: str) -> None:
    """
    Save the (1, 1, H, W) or (1, H, W) fragile decoder output as a
    greyscale PNG.  Brighter = higher manipulation probability.
    """
    arr = (tensor.squeeze().clamp(0.0, 1.0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Decode and verify a DualMark watermark from an image."
    )
    parser.add_argument("--image",    required=True,
                        help="Path to the (potentially watermarked) image.")
    parser.add_argument("--userid",   default=None,
                        help="User ID to verify copyright ownership "
                             "(checks last 32 watermark bits).")
    parser.add_argument("--caption",  default=None,
                        help="Caption to verify integrity "
                             "(checks first 96 watermark bits).")
    parser.add_argument("--save_map", default=None,
                        help="Optional path to save the fragile tamper-detection "
                             "map as a greyscale PNG.")
    parser.add_argument("--config",   default="cfg/embed_DualMark.yaml",
                        help="Path to the embed/test config YAML "
                             "(default: cfg/embed_DualMark.yaml).")
    args = parser.parse_args()

    # Require at least one verification mode or tamper map
    if args.userid is None and args.caption is None and args.save_map is None:
        print(
            "No verification requested.  Provide at least one of:\n"
            "  --userid, --caption, --save_map\n"
            "Run with -h for usage details."
        )
        return

    # ── Load config ────────────────────────────────────────────────────────────
    with open(args.config, "r") as f:
        cfg = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    result_folder = "results/" + cfg.result_folder
    model_epoch   = cfg.model_epoch

    with open(os.path.join(result_folder, "train_DualMark.yaml"), "r") as f:
        train_cfg = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))

    image_size     = train_cfg.image_size
    message_length = train_cfg.message_length

    if message_length != 128:
        raise ValueError(
            f"decode_watermark.py requires message_length == 128, got {message_length}."
        )

    # ── Load model ─────────────────────────────────────────────────────────────
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    # ── Decode ─────────────────────────────────────────────────────────────────
    image = load_image(args.image, image_size).to(device)

    with torch.no_grad():
        # Robust decoder: survives common signal-processing attacks.
        # decoder_RF has shared weights across R and F branches — use it for
        # copyright / caption verification as it was trained on both attack pools.
        decoded_robust = network.encoder_decoder.module.decoder_RF(image)  # (1, 128)

        # Fragile spatial decoder: detects pixel-level deepfake / face-swap
        # manipulation. Returns per-pixel probability in [0, 1].
        tamper_map = network.encoder_decoder.module.decoder_F_spatial(image)  # (1,1,H,W)

    # ── Print decoded bit layout ───────────────────────────────────────────────
    decoded_bits_str = "".join(
        ["1" if float(v) > 0 else "0" for v in decoded_robust[0].tolist()]
    )
    print("=" * 60)
    print("DECODED WATERMARK")
    print("=" * 60)
    print(f"  Caption bits  [0:95]   : {decoded_bits_str[:96]}")
    print(f"  UserID  bits  [96:127] : {decoded_bits_str[96:]}")

    # ── Copyright claim: verify last 32 bits against userId hash ──────────────
    if args.userid is not None:
        result = verify_watermark_bits(decoded_robust, username=args.userid)
        n_wrong = int(result["userid_ber"] * 32)

        print("\n── COPYRIGHT CLAIM ──────────────────────────────────")
        if result["copyright_valid"]:
            print(f"  ✅ VALID   — Image belongs to user '{args.userid}'")
            print(f"               UserID bit error rate : 0.000  (0/32 bits wrong)")
        else:
            print(f"  ❌ INVALID — Image does NOT appear to belong to '{args.userid}'")
            print(
                f"               UserID bit error rate : "
                f"{result['userid_ber']:.3f}  ({n_wrong}/32 bits wrong)"
            )

    # ── Caption integrity: verify first 96 bits against caption hash ──────────
    if args.caption is not None:
        result = verify_watermark_bits(decoded_robust, caption=args.caption)
        n_wrong = int(result["caption_ber"] * 96)

        print("\n── CAPTION INTEGRITY ────────────────────────────────")
        if result["caption_intact"]:
            print(f"  ✅ INTACT  — Caption matches the embedded watermark")
            print(f"               Caption bit error rate : 0.000  (0/96 bits wrong)")
        else:
            print(
                f"  ⚠️  ALTERED — Caption bit error rate : "
                f"{result['caption_ber']:.3f}  ({n_wrong}/96 bits wrong)"
            )
            print(
                f"               The caption may have been modified or "
                f"the image re-watermarked with different text."
            )

    # ── Fragile tamper detection ───────────────────────────────────────────────
    tamper_mean = float(tamper_map.mean().item())
    tamper_max  = float(tamper_map.max().item())

    print("\n── TAMPER DETECTION  (Fragile Spatial Decoder) ──────")
    print(f"  Mean manipulation score : {tamper_mean:.4f}")
    print(f"  Max  manipulation score : {tamper_max:.4f}")
    print(f"  (0.0 = pristine  ·  1.0 = fully manipulated)")

    if tamper_mean > 0.5:
        print(
            "  ⚠️  HIGH manipulation probability — image likely contains "
            "face-swap or GAN-generated regions."
        )
    elif tamper_mean > 0.2:
        print(
            "  ⚠️  MODERATE manipulation signal — some pixel regions may "
            "have been altered."
        )
    else:
        print("  ✅ LOW manipulation signal — image appears authentic.")

    if args.save_map is not None:
        map_dir = os.path.dirname(os.path.abspath(args.save_map))
        if map_dir:
            os.makedirs(map_dir, exist_ok=True)
        save_tamper_map(tamper_map, args.save_map)
        print(f"\n  Tamper map saved → {args.save_map}")
        print(
            "  (Brighter pixels = higher probability of manipulation.)"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()
