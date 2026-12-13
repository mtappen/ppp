# MKS SERVO42D Bare-Metal Bring-Up & Hardware Notes

Verified hardware, flashing, and firmware findings for the **MKS SERVO42D_CAN V1.0** (`N32L403KBQ7`), based on `MKS SERVO42D_CAN V1.0_003 Schematic.pdf`, disassembly of stock `v1.0.9` (`IAP_S42&57D_20260822.bin`), and live hardware testing with a **DSD TECH SH-C31G** USB-to-CAN adapter.

---

## 1. Host Setup & CAN Adapter (`DSD TECH SH-C31G`)

- **USB Enumeration:** `1d50:606f OpenMoko, Inc. Geschwister Schneider CAN adapter` — binds natively to the Linux kernel `gs_usb` SocketCAN driver as `can0`.
- **Bring up `can0` at 500 kbps:**
  ```bash
  sudo ip link set can0 up type can bitrate 500000
  ```
  *(Note: `gs_usb` does **not** support `restart-ms 100` — `ip link` returns `Error: Device doesn't support restart from Bus Off.` If `can0` gets stuck in `ERROR-PASSIVE` from un-ACKed frames, reset it with `sudo ip link set can0 down && sudo ip link set can0 up type can bitrate 500000`.)*
- **Python Environment:** System Python lacks `python-can`; a local `.venv` with `python-can 4.6.1` is used:
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install python-can
  ```

---

## 2. Stock Firmware (`v1.0.9`) & CAN IAP Bootloader Findings

### Observed Bootloader & Button Behavior on `v1.0.9`
- **Stock query verification:** With the board powered (12V–24V DC on `V+`/`Gnd`), stock `v1.0.9` responds at 500 kbps on CAN ID `0x01`:
  - `0x30 0x31` → `30 <carry:4> <raw:2> <crc>` (encoder value)
  - `0x40 0x41` → `40 02 01 00 09 20 6d` (firmware `v1.0.9`)
  - `0x32 0x33` → `32 00 00 33` (speed)
  - `0x3A 0x3B` → `3a 00 3b` (status)
- **Hardware buttons at power-on (observed on our unit):**
  - Holding **`Menu`** at power-on booted straight into the stock app (`MKS` splash screen).
  - Holding **`Next`** at power-on triggered `reload ok reboot` (factory parameter reset).
  - Holding **`Enter`** at power-on kept the OLED blank (even after releasing `Enter`), **but** did not ACK 500 kbps CAN frames (`can0` hit `ERROR-PASSIVE`, `No buffer space available` / SocketCAN error `00 00 00 00 00 00 08 03`).
- **Software IAP Mode 2 (`0x50 0x01`):**
  - Stock `v1.0.9` acknowledged `[0x50, 0x01, 0x52]` (`50 01 52`) **without rebooting** while the board was in **`phase line error`** (no stepper plugged in) or **`not cal`** (stepper plugged in, uncalibrated).
  - Plugging in the stepper motor cleared `phase line error` → `not cal`.
  - Running CAN calibration (`[0x80, 0x00, 0x81]` → `80 00 81` ... ~10s ... `80 01 82`) cleared `not cal`.
  - Once calibrated, `make -C hello_oled flash` (`--enter-boot 0x01`) successfully rebooted into the CAN IAP bootloader, streamed all 82 × 1024-byte blocks, and booted custom firmware at `0x08003000`.
- **Important for custom firmware:** Because `hello_oled` does not yet implement CAN RX, include a `[0x50, 0x01, crc8]` → `0x08002800` + `NVIC_SystemReset()` handler in subsequent firmware builds for buttonless re-flashing.

### Disassembly Notes from `IAP_S42&57D_20260822.bin` (`v1.0.9`)
- **Bootloader flag page (`0x08002800`):** At `0x0800d030`, the main loop checks `*(uint8_t *)0x200022c6 != 2`, erases `0x08002800`, writes the flag byte to `0x08002800` and 48 config words to `0x08002810`, and calls `NVIC_SystemReset()` (`0x0800e71c`).
- **`0x50` CAN handler (`0x08009078`):** Requires `DLC == 3`, subcommand `< 4`, `*(uint8_t *)0x20000005 >= 32`, and `*(uint8_t *)0x20002e48 == 1`.

---

## 3. Verified `N32L403KBQ7` Pinout (`MKS SERVO42D_CAN V1.0_003 Schematic.pdf`)

| MCU Pin (`U13` `N32L403KBQ7`) | Schematic Net | Function |
| :--- | :--- | :--- |
| `PD14` / `PD15` (pins 2, 3) | `OSC_IN` / `OSC_OUT` | 8 MHz HSE crystal (`X1`) |
| `PA0` (pin 6) | `nSTP` | Opto-isolated Step input |
| `PA1` (pin 7) | `currentB` | Phase B current sense (`U5B` `GS8632`, `0.05 Ω` shunt, `6.65×` gain) |
| `PA2` (pin 8) | `currentA` | Phase A current sense (`U5A` `GS8632`, `0.05 Ω` shunt, `6.65×` gain) |
| `PA3` (pin 9) | `vBus` | `VM` bus voltage divider (`15.4 kΩ` / `1 kΩ`) |
| `PA4` (pin 10) | `SCL` | OLED I2C clock (`4.7 kΩ` pull-up `RXX1`) — **bit-banged** |
| `PA5` (pin 11) | `SDA` | OLED I2C data (`4.7 kΩ` pull-up `RXX2`) — **bit-banged** |
| `PA6` (pin 12) | `phaseA1` | Phase A+ gate driver (`EG3013`) |
| `PA7` (pin 13) | `phaseA2` | Phase A- gate driver (`EG3013`) |
| `PB0` (pin 14) | `phaseB1` | Phase B+ gate driver (`EG3013`) |
| `PB1` (pin 15) | `phaseB2` | Phase B- gate driver (`EG3013`) |
| `PA8` (pin 18) | `nDIR` | Opto-isolated Dir input |
| `PA9` (pin 19) | `lcdRES` | OLED hardware reset |
| `PA10` (pin 20) | `M_IN` | Opto-isolated `Com` / `M_IN` |
| `PA11` (pin 21) | `CAN_RX` | CAN RX (`U9` `TJA1051T/3`, `GPIO_AF1_CAN`) |
| `PA12` (pin 22) | `CAN_TX` | CAN TX (`U9` `TJA1051T/3`, `GPIO_AF1_CAN`) |
| `PA13` (pin 23) | `SWDIO/KEY_NEXT` | SWD DIO / `Next1` button (active LOW) |
| `PA14` (pin 24) | `SWCLK/KEY_MENU` | SWD CLK / `Menu1` button (active LOW) |
| `PA15` (pin 25) | `KEY_ENTER` | `Enter1` button (active LOW) |
| `PB3` (pin 26) | `SPI_CLK` | `MT6816CT-ACD` (`U7`) SPI clock |
| `PB4` (pin 27) | `SPI_MISO` | `MT6816CT-ACD` (`U7`) SPI MISO |
| `PB5` (pin 28) | `SPI_MOSI` | `MT6816CT-ACD` (`U7`) SPI MOSI |
| `PB6` (pin 29) | `SPI_CS` | `MT6816CT-ACD` (`U7`) chip select (`10 kΩ` pull-up) |
| `PB7` (pin 30) | `nEN` | Opto-isolated Enable input |
| `PD0` (pin 31) | `LED` | Blue status LED `D4` (active HIGH via `1 kΩ` `R23`; also `BOOT0`) |

---

## 4. OLED Driver (`hello_oled/`)

- **Why bit-banged I2C:** `N32L403` does not map hardware `I2C1` to `PA4`/`PA5`. Disassembly of stock `v1.0.9` confirms **zero** references to `I2C1` (`0x40005400`) or `I2C2` (`0x40005800`); instead, the stock firmware bit-bangs `GPIOA->PBSC` (`0x40010818`) and `GPIOA->PBC` (`0x40010828`) on `PA4`/`PA5` (at `0x080061e0..0x08006296`).
- **Display:** Same 0.42" **72×40** SSD1306 panel as SERVO42C (`0x3C` / `0x78` write, column offset `28` = `0x0C, 0x11`, multiplex `0xA8 0x27`, internal IREF `0xAD 0x30`, 1-byte `0x00` command transactions).
- **Bare-metal build (`hello_oled/`):**
  - Cortex-M4 (`-mcpu=cortex-m4 -mthumb -Os -nostdlib`), `FLASH` at `0x08003000` (`0x147F0` max), `RAM` at `0x20000000` (32 KB, `_estack = 0x20008000`).
  - Sets `SCB->VTOR = 0x08003000` in `Reset_Handler`.
  - Verified on hardware: displays **`Peter Piper`** / **`SERVO42D`** and blinks blue LED `D4`.

---

## 5. Clocking, PWM, ADC, Encoder & Closed-Loop Motor Control (`pwm_current_test/`, `motor_ctrl/`)

### Critical `N32L403` Bring-Up Gotchas Discovered
1. **Clear `NVIC` on entry:** The CAN IAP bootloader leaves `CAN` RX0 interrupt enabled in `NVIC->ISER` / `CAN_INTE` when jumping to `0x08003000`. Clear `NVIC->ICER[0..1]` and `ICPR[0..1]` in `Reset_Handler` and reset `CAN` via `RCC_APB1PRST` bit 25.
2. **Clocking (`64 MHz` PLL):** `RCC_CFG_SCLKSW_PLL` is **`0x3`** (not `0x2`), `APB1PRES_DIV4` is **`5 << 8`** (16 MHz `PCLK1`), and `APB2PRES_DIV2` is **`4 << 11`** (32 MHz `PCLK2`). Always preserve `SCLKSW = HSI (0x1)` when writing `RCC_CFG` before switching to PLL, and fall back to `HSI (16 MHz) × 4` if `HSE` doesn't lock.
3. **`ADC` 12-bit & `ADC1MCLK`:** `N32L403` requires `ADC1MCLK = HSI/16` (`RCC_CFG2 |= 0xF000`) for `ADC_FLAG_RDY` / calibration, and **`ADC_CTRL3` `RES[1:0] = 3`** for 12-bit (`0` is 6-bit!).
4. **`SPI1` (`MT6816CT-ACD`) AF Split:** `PB3` (`SCK`) and `PB4` (`MISO`) use **`AF1`**, while `PB5` (`MOSI`) uses **`AF0`** (`PB6` = GPIO CS).
5. **Phase Current Polarity:** `PA2` (`ADC_CH_3` `IA`) is negative-going for `+PWM_A`, while `PA1` (`ADC_CH_2` `IB`) is positive-going for `+PWM_B`; `PA3` (`ADC_CH_4` `Vbus`) uses the `16.4×` divider (`15.4 kΩ / 1 kΩ`).

### Firmware Projects in This Directory
- `hello_oled/` — Minimal bare-metal OLED `"Peter Piper"` + `D4` LED blink.
- `pwm_current_test/` — 64 MHz bring-up, 25 kHz unipolar `TIM3` PWM, low-side-synced 12-bit `ADC` (`IA`, `IB`, `Vbus`), 50 Hz CAN telemetry (`0x100`), and `0x50 0x01` buttonless bootloader jump.
- `motor_ctrl/` — Adds `SPI1` `MT6816` 14-bit encoder (`0x101` telemetry), `0x20` electrical-zero/direction calibration (`327` counts/cycle), and `0x21` 4 kHz closed-loop FOC velocity control (`±60 RPM`, `+120 RPM` verified).
