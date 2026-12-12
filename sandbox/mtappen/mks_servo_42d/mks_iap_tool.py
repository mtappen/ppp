#!/usr/bin/env python3
"""Pack / unpack MKS SERVO42D / SERVO57D CAN IAP firmware binaries.

Format details (reverse-engineered from IAP_S42&57D_20260822.bin):
  - Target MCU: Nations N32L403 / N32L406 (ARM Cortex-M4)
  - Application flash base: 0x08003000 (12 KB bootloader at 0x08000000..0x08002FFF)
  - Application partition size: 0x14800 bytes (83,968 bytes = 82 x 1024-byte blocks)
    (User parameters/calibration live at 0x08017800+)
  - Encryption: Every 1024-byte block is XORed with a fixed 1024-byte keystream.
  - Trailer (last 16 bytes, offsets -16..-1):
      [-16:-12]  4 bytes plaintext version, e.g. 00 01 00 09 (v1.0.9)
      [-12:-2]   10 bytes plaintext ASCII build date, e.g. b"2026-08-22"
      [-2:]      2 bytes encrypted padding (0xFF 0xFF XOR key[1022:1024] = 0x69 0xF8)
"""

import argparse
import datetime
import sys
import time

APP_BASE = 0x08003000
MAX_SIZE = 0x14800  # 83,968 bytes (82 KB)
BLOCK_SIZE = 1024

KEY1024 = bytes.fromhex(
    "9969d172a7fd1e16aa46dda2e3dd0e13"
    "2720e5fb9bca85d0bca9f0c4b4c61840"
    "77eb3ab312afa39075480ffaf1062dd1"
    "dbd32163a6b2e3c495797f6f674d86b8"
    "1a7044561990dc25ebda7ba117bbf353"
    "c7fc6c5dab17a18e43fd8e0738a9ff54"
    "e70b5a914023083f6008f061f8e0082d"
    "a3e95e94cc2de3789cd0cae9f13b07e6"
    "7f9f82a3043c1c9c39837ed38ef1ec2e"
    "e64aa09f1a8a2b05b4eb520a523a16a3"
    "d5b71b6803bcbeb48501b29585610ed6"
    "788aedd32911f183afb6b8c600e5085c"
    "5d3958eb8b937194f98ae3a1c5805464"
    "fc22b096151208d6fb0d2952c93cb5b2"
    "5f612bcc688e5ccc24c1b2f7108a50d4"
    "710d5b440417f88f3b81103bcc7a9bfc"
    "2012a65eb0d24c2df10abbf25d2317f1"
    "9fb78022d0195d1bda4ea3ffcdba10ef"
    "15b07714ceb41ff1f6eb8f854afc4b0e"
    "a1545b13b37a9469ac894eecdbc6b6d0"
    "ec592e46496a82615c78bbb99e5f29d7"
    "cdbe75314d8859b0ad4871fac24ac078"
    "164a96b30833de39b9c01ed5d4345d70"
    "cfc1eb8e03fcad9d773f543b155cf22b"
    "180c41f774289d715c3ddb8d5147e373"
    "91ce92b7fec878dbbcdc748c0fadf05d"
    "5c782febc72a057bc9b0b385a7aa355a"
    "998b9bf1c29c794a5a24f05938adf38d"
    "1b11aea79f129a812a6f09498aa8ac36"
    "52e1057dcdebcfa6340acf6074dc9eae"
    "e33422e68a443253aaa3b2124f885e9a"
    "8f73db30efccc9b0e231b9b3268ae878"
    "3dc5bfde5ae3c922ca1966891949763f"
    "fe3c0195cb1116bfb4463701c378a8ce"
    "489dbe963a807a1f470d42947f2c5dc4"
    "e2ff56a37605f3f25520e1b5788e3a49"
    "37f8ef434441742953d98ffd9623b93c"
    "25caf0afe65c68c20c582a75bea12917"
    "990585c76de5c856c9a0d4ff6a6e2dfb"
    "75cf1bf6edecc9a0c76eebfd2c32a96b"
    "4df0fcf445dc87ed447b85f1df70f49f"
    "64637ab3cf3e622ace4a8f512061052f"
    "2dda6c068627221c6b71907f5b9363cc"
    "282565748b87770597a7cf0aa03765b8"
    "b9b492d104208ba31dea6793ed2d3e8d"
    "1b57cd1fee5cdd5b55e8a4c0503eb266"
    "5dfa87b51f88e19e256d71cfb1a06038"
    "9d37b658abbe577943efba8e2a254530"
    "331139ccfb854cea5e399185b6ed7481"
    "57242aabf25f8b039c531dbe2d352e7b"
    "3aff82fdcb2bd0feab308160900823c6"
    "7fafc0b18a54ec707ff7599061b67de1"
    "3fdebee227c806ee848adb1258351124"
    "8bf2d5926824cde4c806842c462287a3"
    "497f84f7d4d0ed5202b6c3ed6082f060"
    "c06c1394f231258eb08cc7c60da9b56a"
    "e21c4aca3c1d9f94abe9dafeb732e9c8"
    "71bbb5366d31c5dd53952c13c401bed3"
    "02fc95287d12736e7455ba16ff607a79"
    "612e0fa69448e581bb8aeffebc47eee8"
    "1505c8645347473e9ce550b22493f234"
    "b1925a53fbc14b7529a83673084893b3"
    "7740a83e8f2f4fd0a74f3138de7cd35f"
    "6f09d89b7f564de4a5a3304d12a89607"
)
assert len(KEY1024) == BLOCK_SIZE


def xor_keystream(data: bytes) -> bytes:
    return bytes(b ^ KEY1024[i % BLOCK_SIZE] for i, b in enumerate(data))


def pack_firmware(
    raw_bin: bytes,
    version: tuple[int, int, int, int] = (0, 1, 0, 9),
    date_str: str | None = None,
    pad_to_full: bool = True,
) -> bytes:
    """Encrypt a raw ARM Cortex-M4 .bin (linked at 0x08003000) into MKS IAP format."""
    if date_str is None:
        date_str = datetime.date.today().strftime("%Y-%m-%d")
    date_bytes = date_str.encode("ascii")
    if len(date_bytes) != 10:
        raise ValueError(f"Date must be 10 ASCII chars (YYYY-MM-DD), got {date_str!r}")

    max_payload = MAX_SIZE - 16
    if len(raw_bin) == MAX_SIZE and raw_bin[-16:] == b"\xff" * 16:
        raw_bin = raw_bin[:-16]
    if len(raw_bin) > max_payload:
        raise ValueError(
            f"Firmware too large: {len(raw_bin)} bytes (max {max_payload} bytes to leave room for 16-byte trailer)"
        )

    if pad_to_full:
        target_size = MAX_SIZE
    else:
        # Round up to next multiple of 1024 bytes, leaving at least 16 bytes for trailer
        target_size = ((len(raw_bin) + 16 + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE

    padded = bytearray(raw_bin) + bytearray([0xFF] * (target_size - len(raw_bin)))
    encrypted = bytearray(xor_keystream(padded))

    # Stamp plaintext 14-byte version + date at [-16:-2]; last 2 bytes remain encrypted 0xFF 0xFF
    encrypted[-16:-12] = bytes(version)
    encrypted[-12:-2] = date_bytes
    return bytes(encrypted)


def unpack_firmware(iap_bin: bytes) -> tuple[bytes, tuple[int, int, int, int], str]:
    """Decrypt an MKS IAP .bin into a raw ARM binary (load address 0x08003000)."""
    if len(iap_bin) < 16:
        raise ValueError("Input too short")
    version = tuple(iap_bin[-16:-12])
    date_str = iap_bin[-12:-2].decode("ascii", errors="replace")
    dec = xor_keystream(iap_bin[:-16])
    return dec, version, date_str


def crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def flash_can(
    iap_bin: bytes,
    channel: str = "can0",
    interface: str = "socketcan",
    enter_boot_id: int | None = None,
    frame_delay_s: float = 0.002,
    block_delay_s: float = 0.060,
) -> None:
    """Flash a packed MKS IAP .bin over CAN using the exact MKS ServoD V1.0.9.2 protocol.

    Protocol (500 kbps, standard 11-bit CAN ID 0x000):
      1. (Optional) Send [0x50, 0x01, crc8] to enter_boot_id to enter IAP Mode 2.
      2. Wait 3.0 s.
      3. Send START [0xA3, 0xA4, 0xA5] (DLC=3) x3, 15 ms apart.
      4. Wait 3.0 s (bootloader erases application flash).
      5. For each 1024-byte block:
           - Send 128 frames of 8 bytes (DLC=8), 2 ms apart.
           - Send 2-byte CRC16-MODBUS little-endian (DLC=2).
           - Wait 60 ms (bootloader decrypts & programs block).
      6. Send END [0xB3, 0xB4, 0xB5] (DLC=3) x3, 15 ms apart.
      7. Wait 3.0 s for motor reboot.
    """
    try:
        import can
    except ImportError:
        raise RuntimeError("python-can is required for flashing: pip install python-can")

    if len(iap_bin) % BLOCK_SIZE != 0:
        raise ValueError(f"IAP binary size ({len(iap_bin)}) must be a multiple of {BLOCK_SIZE} bytes")

    def send_frame(bus: "can.BusABC", arb_id: int, payload: bytes) -> None:
        msg = can.Message(arbitration_id=arb_id, data=payload, is_extended_id=False)
        bus.send(msg)

    with can.Bus(interface=interface, channel=channel) as bus:
        if enter_boot_id is not None:
            crc8 = (enter_boot_id + 0x50 + 0x01) & 0xFF
            print(f"Sending IAP Mode 2 command (0x50 0x01) to CAN ID 0x{enter_boot_id:03x}...")
            send_frame(bus, enter_boot_id, bytes([0x50, 0x01, crc8]))

        print("Waiting 3.0s for bootloader...")
        time.sleep(3.0)

        print("Sending START sequence (A3 A4 A5 x3)...")
        for _ in range(3):
            send_frame(bus, 0x000, bytes([0xA3, 0xA4, 0xA5]))
            time.sleep(0.015)

        print("Waiting 3.0s for flash erase...")
        time.sleep(3.0)

        num_blocks = len(iap_bin) // BLOCK_SIZE
        for blk_idx in range(num_blocks):
            blk = iap_bin[blk_idx * BLOCK_SIZE : (blk_idx + 1) * BLOCK_SIZE]
            for off in range(0, BLOCK_SIZE, 8):
                send_frame(bus, 0x000, blk[off : off + 8])
                time.sleep(frame_delay_s)

            crc = crc16_modbus(blk)
            send_frame(bus, 0x000, bytes([crc & 0xFF, (crc >> 8) & 0xFF]))
            time.sleep(block_delay_s)

            pct = (blk_idx + 1) * 100 // num_blocks
            print(f"\rFlashing block {blk_idx + 1}/{num_blocks} ({pct}%)", end="", flush=True)
        print()

        print("Sending END sequence (B3 B4 B5 x3)...")
        for _ in range(3):
            send_frame(bus, 0x000, bytes([0xB3, 0xB4, 0xB5]))
            time.sleep(0.015)

        print("Waiting 3.0s for motor reboot...")
        time.sleep(3.0)
        print("Done!")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack/unpack/flash MKS SERVO42D/57D CAN IAP firmware")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Encrypt raw .bin (linked at 0x08003000) into MKS IAP .bin")
    p_pack.add_argument("input", help="Input raw .bin file")
    p_pack.add_argument("output", help="Output IAP .bin file")
    p_pack.add_argument("--version", default="0.1.0.9", help="4-byte version as A.B.C.D (default: 0.1.0.9)")
    p_pack.add_argument("--date", default=None, help="Build date YYYY-MM-DD (default: today)")
    p_pack.add_argument("--no-full-pad", action="store_true", help="Pad only to next 1024B boundary instead of 82KB")

    p_unpack = sub.add_parser("unpack", help="Decrypt MKS IAP .bin into raw ARM .bin")
    p_unpack.add_argument("input", help="Input IAP .bin file")
    p_unpack.add_argument("output", help="Output raw .bin file")

    p_flash = sub.add_parser("flash", help="Flash MKS IAP .bin (or raw .bin with --raw) over Linux SocketCAN")
    p_flash.add_argument("input", help="Input .bin file (packed IAP .bin, or raw ARM .bin if --raw is set)")
    p_flash.add_argument("--channel", default="can0", help="SocketCAN interface name (default: can0)")
    p_flash.add_argument("--interface", default="socketcan", help="python-can interface (default: socketcan)")
    p_flash.add_argument("--raw", action="store_true", help="Auto-pack raw ARM .bin (linked at 0x08003000) before flashing")
    p_flash.add_argument("--enter-boot", type=lambda x: int(x, 0), default=None,
                         help="Send CAN cmd 0x50 0x01 to this motor CAN ID first (e.g. 0x01). Omit if already in IAP Mode 1 (Menu+Power).")

    args = parser.parse_args()

    if args.cmd == "pack":
        ver = tuple(int(x) for x in args.version.split("."))
        if len(ver) != 4 or any(not (0 <= x <= 255) for x in ver):
            parser.error("--version must be 4 integers 0..255 separated by dots, e.g. 0.1.0.9")
        with open(args.input, "rb") as f:
            raw = f.read()
        out = pack_firmware(raw, version=ver, date_str=args.date, pad_to_full=not args.no_full_pad)
        with open(args.output, "wb") as f:
            f.write(out)
        print(f"Packed {len(raw)} bytes -> {len(out)} bytes ({args.output})")
    elif args.cmd == "unpack":
        with open(args.input, "rb") as f:
            iap = f.read()
        raw, ver, date_str = unpack_firmware(iap)
        with open(args.output, "wb") as f:
            f.write(raw)
        print(f"Unpacked {len(iap)} bytes -> {len(raw)} bytes (version={ver}, date={date_str!r})")
    elif args.cmd == "flash":
        with open(args.input, "rb") as f:
            fw = f.read()
        if args.raw:
            fw = pack_firmware(fw)
        flash_can(fw, channel=args.channel, interface=args.interface, enter_boot_id=args.enter_boot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
