# MKS SERVO42D / SERVO57D — CAN IAP Firmware Format, Decryption & Linux Flashing Guide

This directory contains [mks_iap_tool.py](./mks_iap_tool.py) for unpacking (decrypting), packing (encrypting), and flashing firmware over CAN to the **MKS SERVO42D** (`N32L403`) and **MKS SERVO57D** (`N32L406`) from Linux.

---

## 1. Firmware Binary Format & Encryption

Official MKS CAN IAP images (e.g., `IAP_S42&57D_20260822.bin`) are **not** cryptographically signed or encrypted with a block cipher. They use a **fixed 1024-byte repeating XOR keystream**:

- **Total size:** `83,968` bytes (`0x14800` = `82 × 1024` bytes), padded with `0xFF` before encryption.
- **Encryption / Decryption:**
  ```python
  out[i] = data[i] ^ KEY1024[i % 1024]
  ```
  The exact 1024-byte `KEY1024` table is embedded in `mks_iap_tool.py`.
- **16-byte Trailer (`0x147F0..0x147FF`, i.e., `file[-16:]`):**
  - `[-16:-12]` (4 bytes): **Plaintext** version bytes stamped over the encrypted buffer (e.g., `00 01 00 09` for `v1.0.9`).
  - `[-12:-2]` (10 bytes): **Plaintext** ASCII build date (e.g., `2026-08-22`).
  - `[-2:]` (2 bytes): **Not a CRC** — simply the final two `0xFF` padding bytes XORed with `KEY1024[1022:1024]` (`0x96 0x07` → `0x69 0xF8`).
- **Stock-app-only IRQ table obfuscation (`0x0040..0x0143`):** In the official MKS firmware, peripheral IRQ vectors 0–64 (`0x08003040..0x08003143`) are additionally XORed with a 260-byte table inside the app itself at `0x08013920` (file offset `0x10920`). At boot (`0x0800DB18`), the stock app copies its vector table to RAM (`0x20004000`), XORs `0x40..0x1FF` with `0x08013920`, and points `SCB->VTOR` to RAM. **The bootloader does not check or require this** — custom firmware can use a normal Cortex-M4 vector table at `0x08003000`.

### Decrypting (Unpacking) a Stock MKS IAP Binary

```bash
python3 mks_iap_tool.py unpack IAP_S42\&57D_20260822.bin stock_decrypted.bin
```

This strips the 16-byte trailer and XORs the `83,952`-byte payload (`0x147F0` bytes) with `KEY1024[i % 1024]`, producing a raw ARM Cortex-M4 binary whose load address is `0x08003000`.

To disassemble the decrypted image with `arm-none-eabi-objdump`:

```bash
arm-none-eabi-objdump -D -b binary -m arm -M force-thumb \
  --adjust-vma=0x08003000 stock_decrypted.bin | less
```

### Encrypting (Packing) Custom Firmware

```bash
python3 mks_iap_tool.py pack custom_fw.bin IAP_custom.bin --version 0.1.0.9 --date 2026-12-12
```

This pads `custom_fw.bin` with `0xFF` to `0x14800` bytes, XORs every 1024-byte block with `KEY1024`, and stamps the 14-byte plaintext version/date at `[-16:-2]`.

---

## 2. Memory Map & Custom Firmware Requirements

- **Target MCU:** Nationstech **N32L403** (SERVO42D, 64 MHz Cortex-M4F) / **N32L406** (SERVO57D, 144 MHz Cortex-M4F).
- **Flash Layout:**
  - `0x08000000 – 0x08002FFF` (12 KB): Resident MKS CAN IAP bootloader (**untouched by CAN IAP updates**).
    - `0x08002800`: Bootloader shared config/flag page.
  - `0x08003000 – 0x080177EF` (`0x147F0` bytes / ~82 KB): Application flash region.
  - `0x080177F0 – 0x080177FF` (16 bytes): IAP trailer area.
  - `0x08017800+`: Non-volatile user parameters & encoder calibration data.
- **Linker Script:** Set `FLASH` origin to **`0x08003000`** and max length to **`0x147F0`**.
- **Vector Table:** Set `SCB->VTOR = 0x08003000;` early in startup / `main()`.
- **Power:** The board is **not** powered over CAN. Supply **12V–24V DC** to `V+`/`GND` on the 6-pin terminal block and share a common `GND` with the CAN adapter.

---

## 3. Flashing from Linux (MKS CANable 2.0 / SocketCAN)

### Wire Protocol (extracted from `MKS_ServoD_Control V1.0.9.2 CAN.exe`)

All IAP transfer traffic uses **500 kbps** standard 11-bit frames on **CAN ID `0x000`**:

1. **Enter boot mode** (see Recovery / Boot Mode below), then wait `3.0 s`.
2. **Start:** Send `DLC=3`, `A3 A4 A5` **3 times** (`15 ms` apart), then wait `3.0 s` while the bootloader erases application flash.
3. **Stream 82 blocks of 1024 bytes:** For each 1024-byte encrypted block:
   - Send **128 frames** of 8 bytes (`DLC=8`) with `2 ms` delay between frames.
   - Send **1 frame** (`DLC=2`) with the **CRC-16/MODBUS** (`init=0xFFFF`, `poly=0xA001`) of the 1024-byte block in little-endian (`[crc_lo, crc_hi]`).
   - Wait `60 ms` for the bootloader to decrypt and program the block.
4. **End:** Send `DLC=3`, `B3 B4 B5` **3 times** (`15 ms` apart), then wait `3.0 s` for the motor to reboot.

*(Note: The Windows `MKS_ServoD_Control` GUI additionally checks that bytes `0..3` of the encrypted file equal `19 3B D1 52` — the stock encrypted initial stack pointer `0x20005280` — so custom firmware should be flashed with `mks_iap_tool.py` rather than the Windows GUI.)*

### Linux Setup & Commands

An **MKS CANable 2.0** (running CandleLight firmware) works natively on Linux via the built-in `gs_usb` SocketCAN driver:

```bash
# 1. Bring up the CAN interface at 500 kbps
sudo ip link set can0 up type can bitrate 500000

# 2. Install python-can (once)
pip install python-can

# 3a. Auto-pack and flash a raw custom ARM .bin (linked at 0x08003000):
python3 mks_iap_tool.py flash custom_fw.bin --raw --channel can0 --enter-boot 0x01

# 3b. Flash an already-packed IAP .bin (or restore stock firmware):
python3 mks_iap_tool.py flash IAP_S42\&57D_20260822.bin --channel can0
```

Omit `--enter-boot 0x01` if you already put the board into bootloader mode manually via the **Menu** button.

---

## 4. Recovery & Re-entering Bootloader Mode

See [NOTES.md](./NOTES.md) for full bare-metal bring-up notes, verified `N32L403KBQ7` pinout, and live flashing observations with the **DSD TECH SH-C31G** (`gs_usb`).

Because CAN IAP never touches `0x08000000..0x08002FFF`, you cannot brick the bootloader by flashing bad application firmware over CAN.

1. **IAP Mode 1 — Hardware Button (always works, even if custom firmware crashes):**
   - Power off the motor.
   - Hold the **Menu** button while applying 12V–24V power.
   - The resident bootloader stays in IAP mode before jumping to `0x08003000`.
   - Run `python3 mks_iap_tool.py flash <firmware.bin> --channel can0` (without `--enter-boot`) to flash new custom firmware or restore the stock `IAP_S42&57D_20260822.bin`.
   - *(Note: On our stock `v1.0.9` unit, `Menu`+Power booted the stock app, `Next`+Power triggered `reload ok reboot`, and `Enter`+Power blanked the screen without 500 kbps CAN ACK. Software CAN trigger via IAP Mode 2 worked reliably once calibrated.)*
2. **IAP Mode 2 — Software CAN Trigger (optional for buttonless updates):**
   - On stock firmware, sending CAN command `[0x50, 0x01, crc8]` to the motor's CAN ID (which `--enter-boot <id>` does automatically) erases the bootloader flag page at `0x08002800`, writes a boot flag (`!= 2`) at `0x08002800` (with CAN config at `0x08002810`), and calls `NVIC_SystemReset()`.
   - **Gotcha on stock `v1.0.9`:** `0x50 0x01` is acknowledged (`50 01 52`) but does **not** reboot into the bootloader while the motor is in `phase line error` (no stepper connected) or `not cal`. Plugging in a stepper and running CAN calibration (`[0x80, 0x00, 0x81]`) cleared `not cal` so `0x50 0x01` rebooted into IAP mode.
   - If you have multiple motors on the same CAN bus, broadcast `[0x50, 0x02, 0x52]` to CAN ID `0x000` to silence other motors first, and `[0x50, 0x03, 0x53]` afterward to wake them.
