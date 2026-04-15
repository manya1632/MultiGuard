import blake3
from typing import Dict, Union, Optional
from dataclasses import dataclass


@dataclass
class HashResult:
    username: str
    caption: str
    binary_bytes: bytes
    hex_hash: str
    raw_bits: str
    byte_bits: str

    def __post_init__(self):
        assert len(self.binary_bytes) == 16, "Must be 16 bytes"
        assert len(self.raw_bits) == 128, "Must be 128 bits"
        assert len(self.hex_hash) == 32, "Must be 32 hex chars"

    def __str__(self) -> str:
        return f"HEX: {self.hex_hash}\nBINARY: {self.raw_bits}"

    def __repr__(self) -> str:
        return f"HashResult(hex='{self.hex_hash}', bits='{self.raw_bits}')"


class Social128BitHasher:
    def __init__(self, salt: Optional[bytes] = None):
        self.salt = salt or b"2026"

    def hash_post(self, username: str, caption: str) -> HashResult:
        clean_username = username.lower().strip()
        clean_caption = caption.strip()

        if not clean_username or not clean_caption:
            raise ValueError("Username and caption required")

        data = f"{clean_username}:{clean_caption}".encode('utf-8')
        print(data)
        full_hash = blake3.blake3(data + self.salt).digest()
        binary_hash = full_hash[:16]

        hex_hash = binary_hash.hex().upper()
        raw_bits = ''.join(f'{byte:08b}' for byte in binary_hash)
        byte_bits = ' '.join(f'{byte:08b}' for byte in binary_hash)

        return HashResult(
            username=clean_username,
            caption=clean_caption,
            binary_bytes=binary_hash,
            hex_hash=hex_hash,
            raw_bits=raw_bits,
            byte_bits=byte_bits
        )

    def bytes_to_bits(self, hex_input: str) -> Dict[str, Union[str, bytes]]:
        binary_bytes = bytes.fromhex(hex_input.strip())

        if len(binary_bytes) != 16:
            raise ValueError(f"Expected 16 bytes (32 hex chars), got {len(binary_bytes)}")

        raw_bits = ''.join(f'{b:08b}' for b in binary_bytes)
        byte_bits = ' '.join(f'{b:08b}' for b in binary_bytes)

        return {
            'binary_bytes': binary_bytes,
            'hex_hash': binary_bytes.hex().upper(),
            'raw_bits': raw_bits,
            'byte_bits': byte_bits
        }

    def bits_to_bytes(self, bit_string: str) -> Dict[str, Union[str, bytes]]:
        clean_bits = bit_string.replace(' ', '').replace('\n', '').replace('\r', '')

        if len(clean_bits) != 128:
            raise ValueError(f"Expected 128 bits, got {len(clean_bits)}")

        byte_values = [int(clean_bits[i:i + 8], 2) for i in range(0, 128, 8)]
        binary_bytes = bytes(byte_values)

        return {
            'binary_bytes': binary_bytes,
            'hex_hash': binary_bytes.hex().upper(),
            'raw_bits': clean_bits
        }

    def verify_post(self, username: str, caption: str, expected_hex: str) -> bool:
        try:
            expected_bytes = bytes.fromhex(expected_hex)
            test_result = self.hash_post(username, caption)
            return test_result.binary_bytes == expected_bytes
        except:
            return False


def main():
    hasher = Social128BitHasher()

    print("🔥 128-Bit Hashing Tool")
    print("======================")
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
        print(result)
        print(f"📏 Binary (grouped): {result.byte_bits}\n")



if __name__ == "__main__":
    main()