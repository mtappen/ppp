CC      = arm-none-eabi-gcc
OBJCOPY = arm-none-eabi-objcopy
SIZE    = arm-none-eabi-size
PYTHON  = ../.venv/bin/python

CFLAGS  = -mcpu=cortex-m4 -mthumb -Os -Wall -Wextra -ffreestanding -fno-builtin \
          -fno-tree-loop-distribute-patterns -ffunction-sections -fdata-sections -nostdlib
LDFLAGS = -T linker.ld -Wl,--gc-sections -nostdlib

TARGET  = pwm_current_test

all: $(TARGET).bin

$(TARGET).elf: main.c linker.ld
	$(CC) $(CFLAGS) $(LDFLAGS) main.c -o $@
	$(SIZE) $@

$(TARGET).bin: $(TARGET).elf
	$(OBJCOPY) -O binary $< $@

flash: $(TARGET).bin
	$(PYTHON) ../mks_iap_tool.py flash $(TARGET).bin --raw --channel can0 --enter-boot 0x01

flash-boot: $(TARGET).bin
	$(PYTHON) ../mks_iap_tool.py flash $(TARGET).bin --raw --channel can0

clean:
	rm -f $(TARGET).elf $(TARGET).bin

.PHONY: all flash flash-boot clean
