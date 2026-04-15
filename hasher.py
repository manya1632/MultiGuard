#!/usr/bin/env python3
import blake3
from typing import Dict, Union, Optional, Tuple
from dataclasses import dataclass


@dataclass
class UserIdHash:
    username: str
    userid_hex: str
    userid_bits: str
    userid_bytes: bytes


@dataclass
class CaptionHash:
    caption: str
    caption_hex: str
    caption_bits: str
    caption_bytes: bytes


@dataclass
class PostHashResult:
    userid: UserIdHash
    caption: CaptionHash


class SocialHasher:
    def __init__(self, salt: Optional[bytes] = None):
        self.user_salt = salt or b"user_32bit_v1.2_secure_2026"
        self.caption_salt = salt or b"caption_128bit_v1.2_secure_2026"

    def hash_userid(self, username: str) -> UserIdHash:
        clean_username = username.lower().strip()
        if not clean_username:
            raise ValueError("Username required")

        data = clean_username.encode('utf-8')
        full_hash = blake3.blake3(data + self.user_salt).digest()
        userid_bytes = full_hash[:4]  # 32-bit = 4 bytes

        userid_hex = userid_bytes.hex().upper()
        userid_bits = ''.join(f'{byte:08b}' for byte in userid_bytes)

        return UserIdHash(
            username=clean_username,
            userid_hex=userid_hex,
            userid_bits=userid_bits,
            userid_bytes=userid_bytes
        )

    def hash_caption(self, caption: str) -> CaptionHash:
        clean_caption = caption.strip()
        if not clean_caption:
            raise ValueError("Caption required")

        data = clean_caption.encode('utf-8')
        full_hash = blake3.blake3(data + self.caption_salt).digest()
        caption_bytes = full_hash[:16]  # 128-bit = 16 bytes

        caption_hex = caption_bytes.hex().upper()
        caption_bits = ''.join(f'{byte:08b}' for byte in caption_bytes)

        return CaptionHash(
            caption=clean_caption,
            caption_hex=caption_hex,
            caption_bits=caption_bits,
            caption_bytes=caption_bytes
        )

    def hash_post(self, username: str, caption: str) -> PostHashResult:
        userid = self.hash_userid(username)
        caption_hash = self.hash_caption(caption)
        return PostHashResult(userid=userid, caption=caption_hash)

    def bytes_to_bits(self, hex_input: str, bit_length: int = 128) -> Dict[str, Union[str, bytes]]:
        binary_bytes = bytes.fromhex(hex_input.strip())
        expected_bytes = bit_length // 8

        if len(binary_bytes) != expected_bytes:
            raise ValueError(f"Expected {expected_bytes} bytes ({bit_length} bits), got {len(binary_bytes)}")

        raw_bits = ''.join(f'{b:08b}' for b in binary_bytes)
        byte_bits = ' '.join(f'{b:08b}' for b in binary_bytes)

        return {
            'binary_bytes': binary_bytes,
            'hex_hash': binary_bytes.hex().upper(),
            'raw_bits': raw_bits,
            'byte_bits': byte_bits
        }

    def verify_userid(self, username: str, expected_userid_hex: str) -> bool:
        try:
            expected_bytes = bytes.fromhex(expected_userid_hex)
            test_result = self.hash_userid(username)
            return test_result.userid_bytes == expected_bytes
        except:
            return False

    def verify_caption(self, caption: str, expected_caption_hex: str) -> bool:
        try:
            expected_bytes = bytes.fromhex(expected_caption_hex)
            test_result = self.hash_caption(caption)
            return test_result.caption_bytes == expected_bytes
        except:
            return False


# ── Watermark utility functions ────────────────────────────────────────────────
#
# Watermark bit layout (128 bits total):
#
#   bits [0  : 95 ]  →  first 96 bits of caption BLAKE3 hash  (12 bytes)
#   bits [96 : 127]  →  32-bit userid BLAKE3 hash              (4 bytes)
#
# This allows:
#   • Bits [0:95]  → caption integrity check  (was the caption altered?)
#   • Bits [96:127]→ copyright ownership claim (does this user own this image?)
# ──────────────────────────────────────────────────────────────────────────────

def generate_watermark_bits(username: str, caption: str, message_range: float = 0.1):
    """
    Generate a 128-bit watermark tensor from a username and caption.

    Bit layout:
        [0 : 95 ]  = first 96 bits of caption BLAKE3 hash
        [96 : 127] = 32-bit userid BLAKE3 hash

    Args:
        username      : the content owner's user ID (string)
        caption       : the caption/description of the content (string)
        message_range : model's message amplitude (default 0.1, matches training config)

    Returns:
        torch.Tensor of shape (1, 128), dtype float32
        Values are +message_range for bit=1 and -message_range for bit=0.
        This matches the format expected by the encoder during training.
    """
    import torch

    hasher = SocialHasher()

    # 96 bits from caption hash (first 12 bytes of the 16-byte BLAKE3 hash)
    caption_result = hasher.hash_caption(caption)
    caption_96_bits = caption_result.caption_bits[:96]   # str of '0'/'1', length 96

    # 32 bits from userid hash
    userid_result = hasher.hash_userid(username)
    userid_32_bits = userid_result.userid_bits            # str of '0'/'1', length 32

    # Concatenate → 128-bit watermark string
    combined_bits = caption_96_bits + userid_32_bits      # length 128

    # Convert bit string to ±message_range float tensor
    floats = [message_range if b == '1' else -message_range for b in combined_bits]
    return torch.tensor(floats, dtype=torch.float32).unsqueeze(0)  # shape (1, 128)


def verify_watermark_bits(
    decoded_tensor,
    username: Optional[str] = None,
    caption: Optional[str] = None,
) -> dict:
    """
    Verify copyright ownership and/or caption integrity from a decoded watermark tensor.

    The decoded tensor values are thresholded at 0 (>0 → bit=1, ≤0 → bit=0),
    which is the same logic used internally by Network.decoded_message_error_rate().

    Bit layout expected:
        [0 : 95 ]  → caption hash bits  (first 96 bits)
        [96 : 127] → userid hash bits   (last 32 bits)

    Args:
        decoded_tensor : torch.Tensor of shape (1, 128) or (128,) — raw decoder output
        username       : if provided, verify copyright ownership via last 32 bits
        caption        : if provided, verify caption integrity via first 96 bits

    Returns:
        dict with keys:
            'copyright_valid'  : bool or None  — True if userid matches
            'caption_intact'   : bool or None  — True if caption matches
            'userid_ber'       : float or None — bit error rate for userid bits  [0.0, 1.0]
            'caption_ber'      : float or None — bit error rate for caption bits [0.0, 1.0]
    """
    import torch

    hasher = SocialHasher()

    # Flatten to 1-D
    t = decoded_tensor
    if hasattr(t, 'dim') and t.dim() > 1:
        t = t.squeeze(0)

    # Threshold: >0 → '1', else → '0'  (mirrors model's .gt(0) logic)
    decoded_bit_chars = ['1' if float(v) > 0 else '0' for v in t.tolist()]

    result = {
        'copyright_valid': None,
        'caption_intact':  None,
        'userid_ber':      None,
        'caption_ber':     None,
    }

    # ── Copyright check: compare last 32 decoded bits vs userid hash ──────────
    if username is not None:
        userid_result          = hasher.hash_userid(username)
        expected_userid_chars  = list(userid_result.userid_bits)          # 32 chars
        decoded_userid_chars   = decoded_bit_chars[96:128]                # last 32

        wrong = sum(a != b for a, b in zip(decoded_userid_chars, expected_userid_chars))
        result['userid_ber']      = wrong / 32
        result['copyright_valid'] = (wrong == 0)

    # ── Caption integrity: compare first 96 decoded bits vs caption hash ──────
    if caption is not None:
        caption_result          = hasher.hash_caption(caption)
        expected_caption_chars  = list(caption_result.caption_bits[:96])  # first 96 chars
        decoded_caption_chars   = decoded_bit_chars[0:96]                 # first 96

        wrong = sum(a != b for a, b in zip(decoded_caption_chars, expected_caption_chars))
        result['caption_ber']    = wrong / 96
        result['caption_intact'] = (wrong == 0)

    return result


# ── CLI (unchanged) ────────────────────────────────────────────────────────────

def main():
    hasher = SocialHasher()

    print("🔥 Separate 32-bit UserID + 128-bit Caption Hasher")
    print("=================================================")
    print("Enter username and caption (type 'quit' to exit)\n")

    while True:
        username = input("👤 Username: ").strip()
        if username.lower() in ['quit', 'q', 'exit']:
            break

        caption = input("💭 Caption: ").strip()
        if not caption:
            print("❌ Caption required!\n")
            continue

        result = hasher.hash_post(username, caption)

        print("\n✅ RESULT:")
        print(f"👤 USERID (32-bit):")
        print(f"   HEX:    {result.userid.userid_hex}")
        print(f"   BINARY: {result.userid.userid_bits}")
        print(f"   BYTES:  {result.userid.userid_bytes.hex()}")
        print()
        print(f"💭 CAPTION (128-bit):")
        print(f"   HEX:    {result.caption.caption_hex}")
        print(f"   BINARY: {result.caption.caption_bits}")
        print(f"   BYTES:  {result.caption.caption_bytes.hex()}")
        print()


if __name__ == "__main__":
    main()
