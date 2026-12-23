#include <stdint.h>

/* =========================================================================
 * N32L403KBQ7 minimal register definitions (MKS SERVO42D_CAN V1.0)
 * ========================================================================= */
#define SCB_VTOR            (*(volatile uint32_t *)0xE000ED08u)

#define RCC_APB2PCLKEN      (*(volatile uint32_t *)0x40021018u)
#define RCC_APB2_GPIOA      (1u << 2)
#define RCC_APB2_GPIOB      (1u << 3)
#define RCC_APB2_GPIOD      (1u << 5)

#define GPIOA_BASE          0x40010800u
#define GPIOB_BASE          0x40010C00u
#define GPIOD_BASE          0x40011400u

#define GPIO_PMODE(base)    (*(volatile uint32_t *)((base) + 0x00u))
#define GPIO_POTYPE(base)   (*(volatile uint32_t *)((base) + 0x04u))
#define GPIO_SR(base)       (*(volatile uint32_t *)((base) + 0x08u))
#define GPIO_PUPD(base)     (*(volatile uint32_t *)((base) + 0x0Cu))
#define GPIO_PBSC(base)     (*(volatile uint32_t *)((base) + 0x18u))
#define GPIO_PBC(base)      (*(volatile uint32_t *)((base) + 0x28u))

/* MKS SERVO42D_CAN V1.0 pinout (verified from schematic):
 *   OLED_SCL = PA4  (external 4.7k pull-up RXX1)
 *   OLED_SDA = PA5  (external 4.7k pull-up RXX2)
 *   OLED_RES = PA9  (lcdRES)
 *   LED D4   = PD0  (active HIGH via R23 1k)
 */
#define OLED_SCL_PORT       GPIOA_BASE
#define OLED_SCL_PIN        4u
#define OLED_SDA_PORT       GPIOA_BASE
#define OLED_SDA_PIN        5u
#define OLED_RES_PORT       GPIOA_BASE
#define OLED_RES_PIN        9u
#define LED_PORT            GPIOD_BASE
#define LED_PIN             0u

#define OLED_I2C_ADDR       0x78u /* 7-bit 0x3C << 1 */
#define OLED_WIDTH          72u
#define OLED_PAGES          5u    /* 72x40 panel (5 pages x 8px) */

static void delay_cycles(volatile uint32_t n) {
    while (n--) {
        __asm__ volatile ("nop");
    }
}

/* Rough ms delay (works whether SYSCLK is 16 MHz HSI or 64 MHz PLL) */
static void delay_ms(uint32_t ms) {
    while (ms--) {
        delay_cycles(4000u);
    }
}

static void gpio_config_output(uint32_t port, uint32_t pin, int open_drain, int pull_up) {
    uint32_t shift2 = pin * 2u;
    uint32_t mask1 = (1u << pin);
    uint32_t mask2 = (3u << shift2);

    /* PMODE = 01 (general purpose output) */
    GPIO_PMODE(port) = (GPIO_PMODE(port) & ~mask2) | (1u << shift2);

    /* POTYPE: 0 = push-pull, 1 = open-drain */
    if (open_drain) {
        GPIO_POTYPE(port) |= mask1;
    } else {
        GPIO_POTYPE(port) &= ~mask1;
    }

    /* Slew rate: fast (0) */
    GPIO_SR(port) &= ~mask1;

    /* PUPD: 00 = none, 01 = pull-up */
    GPIO_PUPD(port) = (GPIO_PUPD(port) & ~mask2) | (pull_up ? (1u << shift2) : 0u);
}

/* =========================================================================
 * Bit-banged I2C on PA4 (SCL) / PA5 (SDA)
 * ========================================================================= */
static inline void i2c_delay(void) {
    delay_cycles(40u);
}

static inline void sda_high(void) { GPIO_PBSC(OLED_SDA_PORT) = (1u << OLED_SDA_PIN); }
static inline void sda_low(void)  { GPIO_PBC(OLED_SDA_PORT)  = (1u << OLED_SDA_PIN); }
static inline void scl_high(void) { GPIO_PBSC(OLED_SCL_PORT) = (1u << OLED_SCL_PIN); }
static inline void scl_low(void)  { GPIO_PBC(OLED_SCL_PORT)  = (1u << OLED_SCL_PIN); }

static void i2c_start(void) {
    sda_high();
    scl_high();
    i2c_delay();
    sda_low();
    i2c_delay();
    scl_low();
    i2c_delay();
}

static void i2c_stop(void) {
    sda_low();
    i2c_delay();
    scl_high();
    i2c_delay();
    sda_high();
    i2c_delay();
}

static void i2c_write_byte(uint8_t b) {
    for (int i = 0; i < 8; i++) {
        if (b & 0x80u) {
            sda_high();
        } else {
            sda_low();
        }
        i2c_delay();
        scl_high();
        i2c_delay();
        scl_low();
        b <<= 1;
    }
    /* 9th clock: release SDA for ACK */
    sda_high();
    i2c_delay();
    scl_high();
    i2c_delay();
    scl_low();
    i2c_delay();
}

/* =========================================================================
 * 0.42" 72x40 SSD1306 OLED driver (1-byte command transactions)
 * ========================================================================= */
static void oled_cmd(uint8_t c) {
    i2c_start();
    i2c_write_byte(OLED_I2C_ADDR);
    i2c_write_byte(0x00u);
    i2c_write_byte(c);
    i2c_stop();
}

static void oled_init(void) {
    /* Hardware reset on PA9 */
    GPIO_PBC(OLED_RES_PORT) = (1u << OLED_RES_PIN);
    delay_ms(50u);
    GPIO_PBSC(OLED_RES_PORT) = (1u << OLED_RES_PIN);
    delay_ms(50u);

    static const uint8_t init_seq[] = {
        0xAEu,        /* Display OFF */
        0xD5u, 0xF0u, /* Clock divide / oscillator freq */
        0xA8u, 0x27u, /* Multiplex ratio = 40 (72x40 panel) */
        0xD3u, 0x00u, /* Display offset = 0 */
        0x40u,        /* Start line = 0 */
        0x8Du, 0x14u, /* Charge pump ON */
        0x20u, 0x02u, /* Page addressing mode */
        0xA1u,        /* Segment remap */
        0xC8u,        /* COM scan dec */
        0xDAu, 0x12u, /* COM pins hardware config */
        0xADu, 0x30u, /* Internal IREF (0.42" panel) */
        0x81u, 0xCFu, /* Contrast (bright) */
        0xD9u, 0x22u, /* Pre-charge period */
        0xDBu, 0x20u, /* VCOMH deselect */
        0xA4u,        /* Resume from RAM */
        0xA6u,        /* Normal display */
        0x0Cu, 0x11u, /* Column start = 28 (0x1C) */
        0xAFu         /* Display ON */
    };

    for (uint32_t i = 0; i < sizeof(init_seq); i++) {
        oled_cmd(init_seq[i]);
    }
}

static uint8_t fb[OLED_PAGES][OLED_WIDTH];

static void oled_flush(void) {
    for (uint8_t page = 0; page < OLED_PAGES; page++) {
        oled_cmd((uint8_t)(0xB0u | page));
        oled_cmd(0x0Cu); /* col low nibble:  28 & 0x0F = 0x0C */
        oled_cmd(0x11u); /* col high nibble: 28 >> 4   = 0x01 */
        i2c_start();
        i2c_write_byte(OLED_I2C_ADDR);
        i2c_write_byte(0x40u);
        for (uint8_t x = 0; x < OLED_WIDTH; x++) {
            i2c_write_byte(fb[page][x]);
        }
        i2c_stop();
    }
}

static void fb_set_pixel(int x, int y) {
    if (x < 0 || x >= (int)OLED_WIDTH || y < 0 || y >= (int)(OLED_PAGES * 8u)) {
        return;
    }
    fb[y >> 3][x] |= (uint8_t)(1u << (y & 7));
}

/* Crisp 5x7 ASCII glyphs (bit 0 = top row, bit 6 = bottom row) */
static const uint8_t *get_glyph(char c) {
    static const uint8_t g_space[5] = { 0x00, 0x00, 0x00, 0x00, 0x00 };
    static const uint8_t g_2[5]     = { 0x42, 0x61, 0x51, 0x49, 0x46 };
    static const uint8_t g_4[5]     = { 0x18, 0x14, 0x12, 0x7F, 0x10 };
    static const uint8_t g_D[5]     = { 0x7F, 0x41, 0x41, 0x22, 0x1C };
    static const uint8_t g_E[5]     = { 0x7F, 0x49, 0x49, 0x49, 0x41 };
    static const uint8_t g_O[5]     = { 0x3E, 0x41, 0x41, 0x41, 0x3E };
    static const uint8_t g_P[5]     = { 0x7F, 0x09, 0x09, 0x09, 0x06 };
    static const uint8_t g_R[5]     = { 0x7F, 0x09, 0x19, 0x29, 0x46 };
    static const uint8_t g_S[5]     = { 0x46, 0x49, 0x49, 0x49, 0x31 };
    static const uint8_t g_V[5]     = { 0x1F, 0x20, 0x40, 0x20, 0x1F };
    static const uint8_t g_e[5]     = { 0x38, 0x54, 0x54, 0x54, 0x18 };
    static const uint8_t g_i[5]     = { 0x00, 0x44, 0x7D, 0x40, 0x00 };
    static const uint8_t g_p[5]     = { 0x7C, 0x14, 0x14, 0x14, 0x08 };
    static const uint8_t g_r[5]     = { 0x7C, 0x08, 0x04, 0x04, 0x08 };
    static const uint8_t g_t[5]     = { 0x04, 0x3F, 0x44, 0x40, 0x20 };

    switch (c) {
        case '2': return g_2;
        case '4': return g_4;
        case 'D': return g_D;
        case 'E': return g_E;
        case 'O': return g_O;
        case 'P': return g_P;
        case 'R': return g_R;
        case 'S': return g_S;
        case 'V': return g_V;
        case 'e': return g_e;
        case 'i': return g_i;
        case 'p': return g_p;
        case 'r': return g_r;
        case 't': return g_t;
        default:  return g_space;
    }
}

static void draw_text_centered(const char *s, int y0) {
    int len = 0;
    while (s[len]) len++;
    int total_w = len * 6 - 1;
    int x0 = ((int)OLED_WIDTH - total_w) / 2;

    for (int i = 0; i < len; i++) {
        const uint8_t *g = get_glyph(s[i]);
        for (int col = 0; col < 5; col++) {
            uint8_t bits = g[col];
            for (int row = 0; row < 7; row++) {
                if (bits & (1u << row)) {
                    fb_set_pixel(x0 + i * 6 + col, y0 + row);
                }
            }
        }
    }
}

static void draw_banner(void) {
    for (uint8_t p = 0; p < OLED_PAGES; p++) {
        for (uint8_t x = 0; x < OLED_WIDTH; x++) {
            fb[p][x] = 0u;
        }
    }

    for (int x = 0; x < (int)OLED_WIDTH; x++) {
        fb_set_pixel(x, 0);
        fb_set_pixel(x, 39);
    }
    for (int y = 0; y < 40; y++) {
        fb_set_pixel(0, y);
        fb_set_pixel(71, y);
    }

    draw_text_centered("Peter Piper", 9);
    draw_text_centered("SERVO42D",    23);
    oled_flush();
}

int main(void) {
    /* Enable GPIOA and GPIOD peripheral clocks */
    RCC_APB2PCLKEN |= (RCC_APB2_GPIOA | RCC_APB2_GPIOD);

    gpio_config_output(LED_PORT, LED_PIN, 0, 0);
    gpio_config_output(OLED_RES_PORT, OLED_RES_PIN, 0, 0);

    sda_high();
    scl_high();
    gpio_config_output(OLED_SDA_PORT, OLED_SDA_PIN, 1, 1);
    gpio_config_output(OLED_SCL_PORT, OLED_SCL_PIN, 1, 1);

    GPIO_PBSC(LED_PORT) = (1u << LED_PIN);
    oled_init();
    draw_banner();

    /* Blink D4 blue LED as a live heartbeat */
    while (1) {
        GPIO_PBSC(LED_PORT) = (1u << LED_PIN);
        delay_ms(500u);
        GPIO_PBC(LED_PORT) = (1u << LED_PIN);
        delay_ms(500u);
    }
}

/* =========================================================================
 * Minimal Cortex-M4 Reset_Handler & Vector Table (VTOR = 0x08003000)
 * ========================================================================= */
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;

void Reset_Handler(void) {
    SCB_VTOR = 0x08003000u;

    uint32_t *src = &_sidata;
    uint32_t *dst = &_sdata;
    while (dst < &_edata) {
        *dst++ = *src++;
    }
    dst = &_sbss;
    while (dst < &_ebss) {
        *dst++ = 0u;
    }
    main();
    while (1) {}
}

void Default_Handler(void) {
    while (1) {}
}

__attribute__((section(".isr_vector")))
const uint32_t vectors[16] = {
    (uint32_t)&_estack,
    (uint32_t)Reset_Handler,
    (uint32_t)Default_Handler, /* NMI */
    (uint32_t)Default_Handler, /* HardFault */
    (uint32_t)Default_Handler, /* MemManage */
    (uint32_t)Default_Handler, /* BusFault */
    (uint32_t)Default_Handler, /* UsageFault */
    0u, 0u, 0u, 0u,
    (uint32_t)Default_Handler, /* SVCall */
    (uint32_t)Default_Handler, /* DebugMon */
    0u,
    (uint32_t)Default_Handler, /* PendSV */
    (uint32_t)Default_Handler, /* SysTick */
};
