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