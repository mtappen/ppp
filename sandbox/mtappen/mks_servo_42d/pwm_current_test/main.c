#include <stdint.h>

/* =========================================================================
 * N32L403KBQ7 Register Definitions (MKS SERVO42D_CAN V1.0)
 * ========================================================================= */
#define SCB_VTOR            (*(volatile uint32_t *)0xE000ED08u)
#define SCB_AIRCR           (*(volatile uint32_t *)0xE000ED0Cu)
#define SYST_CSR            (*(volatile uint32_t *)0xE000E010u)
#define SYST_RVR            (*(volatile uint32_t *)0xE000E014u)
#define SYST_CVR            (*(volatile uint32_t *)0xE000E018u)

/* Flash */
#define FLASH_AC            (*(volatile uint32_t *)0x40022000u)
#define FLASH_KEY           (*(volatile uint32_t *)0x40022004u)
#define FLASH_STS           (*(volatile uint32_t *)0x4002200Cu)
#define FLASH_CTRL          (*(volatile uint32_t *)0x40022010u)
#define FLASH_ADD           (*(volatile uint32_t *)0x40022014u)

/* RCC (0x40021000) */
#define RCC_CTRL            (*(volatile uint32_t *)0x40021000u)
#define RCC_CFG             (*(volatile uint32_t *)0x40021004u)
#define RCC_APB1PRST        (*(volatile uint32_t *)0x40021010u)
#define RCC_AHBPCLKEN       (*(volatile uint32_t *)0x40021014u)
#define RCC_APB2PCLKEN      (*(volatile uint32_t *)0x40021018u)
#define RCC_APB1PCLKEN      (*(volatile uint32_t *)0x4002101Cu)
#define RCC_CFG2            (*(volatile uint32_t *)0x4002102Cu)
#define RCC_PLLHSIPRE       (*(volatile uint32_t *)0x40021040u)

/* GPIO */
#define GPIOA_BASE          0x40010800u
#define GPIOB_BASE          0x40010C00u
#define GPIOD_BASE          0x40011400u
#define GPIO_PMODE(b)       (*(volatile uint32_t *)((b) + 0x00u))
#define GPIO_POTYPE(b)      (*(volatile uint32_t *)((b) + 0x04u))
#define GPIO_SR(b)          (*(volatile uint32_t *)((b) + 0x08u))
#define GPIO_PUPD(b)        (*(volatile uint32_t *)((b) + 0x0Cu))
#define GPIO_PBSC(b)        (*(volatile uint32_t *)((b) + 0x18u))
#define GPIO_AFL(b)         (*(volatile uint32_t *)((b) + 0x20u))
#define GPIO_AFH(b)         (*(volatile uint32_t *)((b) + 0x24u))
#define GPIO_PBC(b)         (*(volatile uint32_t *)((b) + 0x28u))

/* TIM3 (0x40000400) */
#define TIM3_CTRL1          (*(volatile uint32_t *)0x40000400u)
#define TIM3_CCMOD1         (*(volatile uint16_t *)0x40000418u)
#define TIM3_CCMOD2         (*(volatile uint16_t *)0x4000041Cu)
#define TIM3_CCEN           (*(volatile uint32_t *)0x40000420u)
#define TIM3_CNT            (*(volatile uint16_t *)0x40000424u)
#define TIM3_PSC            (*(volatile uint16_t *)0x40000428u)
#define TIM3_AR             (*(volatile uint16_t *)0x4000042Cu)
#define TIM3_CCDAT1         (*(volatile uint16_t *)0x40000434u)
#define TIM3_CCDAT2         (*(volatile uint16_t *)0x40000438u)
#define TIM3_CCDAT3         (*(volatile uint16_t *)0x4000043Cu)
#define TIM3_CCDAT4         (*(volatile uint16_t *)0x40000440u)

/* ADC (0x40020800) */
#define ADC_STS             (*(volatile uint32_t *)0x40020800u)
#define ADC_CTRL1           (*(volatile uint32_t *)0x40020804u)
#define ADC_CTRL2           (*(volatile uint32_t *)0x40020808u)
#define ADC_SAMPT2          (*(volatile uint32_t *)0x40020810u)
#define ADC_JSEQ            (*(volatile uint32_t *)0x40020838u)
#define ADC_JDAT1           (*(volatile uint32_t *)0x4002083Cu)
#define ADC_JDAT2           (*(volatile uint32_t *)0x40020840u)
#define ADC_JDAT3           (*(volatile uint32_t *)0x40020844u)
#define ADC_CTRL3           (*(volatile uint32_t *)0x40020858u)

/* CAN (0x40006400) */
#define CAN_MCTRL           (*(volatile uint32_t *)0x40006400u)
#define CAN_MSTS            (*(volatile uint32_t *)0x40006404u)
#define CAN_TSTS            (*(volatile uint32_t *)0x40006408u)
#define CAN_RFF0            (*(volatile uint32_t *)0x4000640Cu)
#define CAN_INTE            (*(volatile uint32_t *)0x40006414u)
#define CAN_BTIM            (*(volatile uint32_t *)0x4000641Cu)
#define CAN_TX0_TMI         (*(volatile uint32_t *)0x40006580u)
#define CAN_TX0_TMDT        (*(volatile uint32_t *)0x40006584u)
#define CAN_TX0_TMDL        (*(volatile uint32_t *)0x40006588u)
#define CAN_TX0_TMDH        (*(volatile uint32_t *)0x4000658Cu)
#define CAN_RX0_RMI         (*(volatile uint32_t *)0x400065B0u)
#define CAN_RX0_RMDT        (*(volatile uint32_t *)0x400065B4u)
#define CAN_RX0_RMDL        (*(volatile uint32_t *)0x400065B8u)
#define CAN_RX0_RMDH        (*(volatile uint32_t *)0x400065BCu)
#define CAN_FMC             (*(volatile uint32_t *)0x40006600u)
#define CAN_FM1             (*(volatile uint32_t *)0x40006604u)
#define CAN_FS1             (*(volatile uint32_t *)0x4000660Cu)
#define CAN_FFA1            (*(volatile uint32_t *)0x40006614u)
#define CAN_FA1             (*(volatile uint32_t *)0x4000661Cu)
#define CAN_F0_FR1          (*(volatile uint32_t *)0x40006640u)
#define CAN_F0_FR2          (*(volatile uint32_t *)0x40006644u)

/* =========================================================================
 * Board Constants & Pinout (MKS SERVO42D_CAN V1.0)
 * ========================================================================= */
#define OLED_SCL_PORT       GPIOA_BASE
#define OLED_SCL_PIN        4u
#define OLED_SDA_PORT       GPIOA_BASE
#define OLED_SDA_PIN        5u
#define OLED_RES_PORT       GPIOA_BASE
#define OLED_RES_PIN        9u
#define LED_PORT            GPIOD_BASE
#define LED_PIN             0u

#define OLED_I2C_ADDR       0x78u
#define OLED_WIDTH          72u
#define OLED_PAGES          5u

#define PWM_ARR             640u /* 32 MHz TIM3CLK / (2 * 640) = 25.000 kHz */
#define PWM_MAX_DELTA       160  /* +/-25% max duty for safe testing */

/* =========================================================================
 * 256-entry Quadrature Sine LUT (amplitude = 128)
 * ========================================================================= */
static const int8_t sin256[256] = {
       0,    3,    6,    9,   13,   16,   19,   22,   25,   28,   31,   34,   37,   40,   43,   46,
      49,   52,   55,   58,   60,   63,   66,   68,   71,   74,   76,   79,   81,   84,   86,   88,
      91,   93,   95,   97,   99,  101,  103,  105,  106,  108,  110,  111,  113,  114,  116,  117,
     118,  119,  120,  121,  122,  123,  124,  125,  126,  126,  127,  127,  127,  127,  127,  127,
     127,  127,  127,  127,  127,  127,  127,  126,  126,  125,  124,  123,  122,  121,  120,  119,
     118,  117,  116,  114,  113,  111,  110,  108,  106,  105,  103,  101,   99,   97,   95,   93,
      91,   88,   86,   84,   81,   79,   76,   74,   71,   68,   66,   63,   60,   58,   55,   52,
      49,   46,   43,   40,   37,   34,   31,   28,   25,   22,   19,   16,   13,    9,    6,    3,
       0,   -3,   -6,   -9,  -13,  -16,  -19,  -22,  -25,  -28,  -31,  -34,  -37,  -40,  -43,  -46,
     -49,  -52,  -55,  -58,  -60,  -63,  -66,  -68,  -71,  -74,  -76,  -79,  -81,  -84,  -86,  -88,
     -91,  -93,  -95,  -97,  -99, -101, -103, -105, -106, -108, -110, -111, -113, -114, -116, -117,
    -118, -119, -120, -121, -122, -123, -124, -125, -126, -126, -127, -127, -127, -127, -127, -127,
    -127, -127, -127, -127, -127, -127, -127, -126, -126, -125, -124, -123, -122, -121, -120, -119,
    -118, -117, -116, -114, -113, -111, -110, -108, -106, -105, -103, -101,  -99,  -97,  -95,  -93,
     -91,  -88,  -86,  -84,  -81,  -79,  -76,  -74,  -71,  -68,  -66,  -63,  -60,  -58,  -55,  -52,
     -49,  -46,  -43,  -40,  -37,  -34,  -31,  -28,  -25,  -22,  -19,  -16,  -13,   -9,   -6,   -3
};

/* =========================================================================
 * System Clock: 64 MHz PLL from 8 MHz HSE (AHB=64M, APB2=32M, APB1=16M)
 * ========================================================================= */
static void clock_init_64mhz(void) {
    /* Switch SYSCLK to HSI (16 MHz, SCLKSW=1, SCLKSTS=4) */
    RCC_CTRL |= (1u << 0); /* HSIEN */
    for (uint32_t t = 100000u; t && ((RCC_CTRL & (1u << 1)) == 0u); t--) {}
    RCC_CFG = (RCC_CFG & ~0x3u) | 0x1u; /* SCLKSW = HSI */
    for (uint32_t t = 100000u; t && ((RCC_CFG & 0xCu) != 0x4u); t--) {}

    RCC_CTRL &= ~(1u << 24); /* PLLEN = 0 */
    for (uint32_t t = 100000u; t && (RCC_CTRL & (1u << 25)); t--) {}

    /* Try 8 MHz HSE; fall back to 16 MHz HSI if X1 is absent/slow */
    RCC_CTRL |= (1u << 16); /* HSEEN */
    uint32_t hse_t = 200000u;
    while (hse_t && ((RCC_CTRL & (1u << 17)) == 0u)) { hse_t--; }
    int use_hse = (hse_t > 0u);

    /* 1 Flash wait state for 64 MHz */
    FLASH_AC = (FLASH_AC & ~0x7u) | 1u;

    /* AHB=/1 (64M), APB1=/4 (16M -> 5<<8), APB2=/2 (32M -> 4<<11), keep SCLKSW=HSI (1) */
    RCC_PLLHSIPRE &= ~0x3u;
    if (use_hse) {
        RCC_CFG = (5u << 8) | (4u << 11) | (1u << 16) | (6u << 18) | 0x1u; /* HSE 8M * 8 = 64M */
    } else {
        RCC_CFG = (5u << 8) | (4u << 11) | (0u << 16) | (2u << 18) | 0x1u; /* HSI 16M * 4 = 64M */
    }

    RCC_CTRL |= (1u << 24); /* PLLEN = 1 */
    for (uint32_t t = 100000u; t && ((RCC_CTRL & (1u << 25)) == 0u); t--) {}

    /* Select PLL as SYSCLK (SCLKSW=3, SCLKSTS=0xC) */
    RCC_CFG = (RCC_CFG & ~0x3u) | 0x3u;
    for (uint32_t t = 100000u; t && ((RCC_CFG & 0xCu) != 0xCu); t--) {}
}

/* =========================================================================
 * Timing & GPIO Helpers
 * ========================================================================= */
static volatile uint32_t tick_ms = 0u;

static void delay_cycles(volatile uint32_t n) {
    while (n--) {
        __asm__ volatile ("nop");
    }
}

static void gpio_config_output(uint32_t port, uint32_t pin, int open_drain, int pull_up) {
    uint32_t s2 = pin * 2u;
    GPIO_PMODE(port) = (GPIO_PMODE(port) & ~(3u << s2)) | (1u << s2);
    if (open_drain) GPIO_POTYPE(port) |= (1u << pin);
    else            GPIO_POTYPE(port) &= ~(1u << pin);
    GPIO_SR(port) &= ~(1u << pin);
    GPIO_PUPD(port) = (GPIO_PUPD(port) & ~(3u << s2)) | (pull_up ? (1u << s2) : 0u);
}

static void gpio_config_af(uint32_t port, uint32_t pin, uint32_t af, int pull_up) {
    uint32_t s2 = pin * 2u;
    GPIO_PMODE(port) = (GPIO_PMODE(port) & ~(3u << s2)) | (2u << s2);
    GPIO_POTYPE(port) &= ~(1u << pin);
    GPIO_SR(port) &= ~(1u << pin);
    GPIO_PUPD(port) = (GPIO_PUPD(port) & ~(3u << s2)) | (pull_up ? (1u << s2) : 0u);
    if (pin < 8u) {
        uint32_t s4 = pin * 4u;
        GPIO_AFL(port) = (GPIO_AFL(port) & ~(0xFu << s4)) | ((af & 0xFu) << s4);
    } else {
        uint32_t s4 = (pin - 8u) * 4u;
        GPIO_AFH(port) = (GPIO_AFH(port) & ~(0xFu << s4)) | ((af & 0xFu) << s4);
    }
}

static void gpio_config_analog(uint32_t port, uint32_t pin) {
    uint32_t s2 = pin * 2u;
    GPIO_PMODE(port) |= (3u << s2);
    GPIO_PUPD(port) &= ~(3u << s2);
}

/* =========================================================================
 * Bit-banged I2C + 72x40 SSD1306 OLED
 * ========================================================================= */
static inline void i2c_delay(void) { delay_cycles(30u); }
static inline void sda_high(void) { GPIO_PBSC(OLED_SDA_PORT) = (1u << OLED_SDA_PIN); }
static inline void sda_low(void)  { GPIO_PBC(OLED_SDA_PORT)  = (1u << OLED_SDA_PIN); }
static inline void scl_high(void) { GPIO_PBSC(OLED_SCL_PORT) = (1u << OLED_SCL_PIN); }
static inline void scl_low(void)  { GPIO_PBC(OLED_SCL_PORT)  = (1u << OLED_SCL_PIN); }

static void i2c_start(void) {
    sda_high(); scl_high(); i2c_delay();
    sda_low();  i2c_delay();
    scl_low();  i2c_delay();
}

static void i2c_stop(void) {
    sda_low();  i2c_delay();
    scl_high(); i2c_delay();
    sda_high(); i2c_delay();
}

static void i2c_write_byte(uint8_t b) {
    for (int i = 0; i < 8; i++) {
        if (b & 0x80u) sda_high(); else sda_low();
        i2c_delay(); scl_high(); i2c_delay(); scl_low();
        b <<= 1;
    }
    sda_high(); i2c_delay(); scl_high(); i2c_delay(); scl_low(); i2c_delay();
}

static void oled_cmd(uint8_t c) {
    i2c_start();
    i2c_write_byte(OLED_I2C_ADDR);
    i2c_write_byte(0x00u);
    i2c_write_byte(c);
    i2c_stop();
}

static uint8_t fb[OLED_PAGES][OLED_WIDTH];

static void oled_init(void) {
    GPIO_PBC(OLED_RES_PORT) = (1u << OLED_RES_PIN);
    delay_cycles(200000u);
    GPIO_PBSC(OLED_RES_PORT) = (1u << OLED_RES_PIN);
    delay_cycles(200000u);

    static const uint8_t init_seq[] = {
        0xAEu, 0xD5u, 0xF0u, 0xA8u, 0x27u, 0xD3u, 0x00u, 0x40u,
        0x8Du, 0x14u, 0x20u, 0x02u, 0xA1u, 0xC8u, 0xDAu, 0x12u,
        0xADu, 0x30u, 0x81u, 0xCFu, 0xD9u, 0x22u, 0xDBu, 0x20u,
        0xA4u, 0xA6u, 0x0Cu, 0x11u, 0xAFu
    };
    for (uint32_t i = 0; i < sizeof(init_seq); i++) oled_cmd(init_seq[i]);
}

static void oled_flush(void) {
    for (uint8_t page = 0; page < OLED_PAGES; page++) {
        oled_cmd((uint8_t)(0xB0u | page));
        oled_cmd(0x0Cu);
        oled_cmd(0x11u);
        i2c_start();
        i2c_write_byte(OLED_I2C_ADDR);
        i2c_write_byte(0x40u);
        for (uint8_t x = 0; x < OLED_WIDTH; x++) i2c_write_byte(fb[page][x]);
        i2c_stop();
    }
}

static void fb_clear(void) {
    for (uint8_t p = 0; p < OLED_PAGES; p++)
        for (uint8_t x = 0; x < OLED_WIDTH; x++)
            fb[p][x] = 0u;
}

static void fb_set_pixel(int x, int y) {
    if (x >= 0 && x < (int)OLED_WIDTH && y >= 0 && y < 40)
        fb[y >> 3][x] |= (uint8_t)(1u << (y & 7));
}

static const uint8_t *get_glyph(char c) {
    static const uint8_t g_sp[5] = {0x00,0x00,0x00,0x00,0x00};
    static const uint8_t g_mn[5] = {0x08,0x08,0x08,0x08,0x08};
    static const uint8_t g_dt[5] = {0x00,0x60,0x60,0x00,0x00};
    static const uint8_t g_eq[5] = {0x14,0x14,0x14,0x14,0x14};
    static const uint8_t g_0[5]  = {0x3E,0x51,0x49,0x45,0x3E};
    static const uint8_t g_1[5]  = {0x00,0x42,0x7F,0x40,0x00};
    static const uint8_t g_2[5]  = {0x42,0x61,0x51,0x49,0x46};
    static const uint8_t g_3[5]  = {0x21,0x41,0x45,0x4B,0x31};
    static const uint8_t g_4[5]  = {0x18,0x14,0x12,0x7F,0x10};
    static const uint8_t g_5[5]  = {0x27,0x45,0x45,0x45,0x39};
    static const uint8_t g_6[5]  = {0x3C,0x4A,0x49,0x49,0x30};
    static const uint8_t g_7[5]  = {0x01,0x71,0x09,0x05,0x03};
    static const uint8_t g_8[5]  = {0x36,0x49,0x49,0x49,0x36};
    static const uint8_t g_9[5]  = {0x06,0x49,0x49,0x29,0x1E};
    static const uint8_t g_A[5]  = {0x7E,0x11,0x11,0x11,0x7E};
    static const uint8_t g_B[5]  = {0x7F,0x49,0x49,0x49,0x36};
    static const uint8_t g_D[5]  = {0x7F,0x41,0x41,0x22,0x1C};
    static const uint8_t g_F[5]  = {0x7F,0x09,0x09,0x09,0x01};
    static const uint8_t g_H[5]  = {0x7F,0x08,0x08,0x08,0x7F};
    static const uint8_t g_I[5]  = {0x00,0x41,0x7F,0x41,0x00};
    static const uint8_t g_L[5]  = {0x7F,0x40,0x40,0x40,0x40};
    static const uint8_t g_M[5]  = {0x7F,0x02,0x0C,0x02,0x7F};
    static const uint8_t g_N[5]  = {0x7F,0x04,0x08,0x10,0x7F};
    static const uint8_t g_O[5]  = {0x3E,0x41,0x41,0x41,0x3E};
    static const uint8_t g_P[5]  = {0x7F,0x09,0x09,0x09,0x06};
    static const uint8_t g_S[5]  = {0x46,0x49,0x49,0x49,0x31};
    static const uint8_t g_V[5]  = {0x1F,0x20,0x40,0x20,0x1F};
    static const uint8_t g_m[5]  = {0x7C,0x04,0x18,0x04,0x78};

    switch (c) {
        case '-': return g_mn; case '.': return g_dt; case '=': return g_eq;
        case '0': return g_0;  case '1': return g_1;  case '2': return g_2;
        case '3': return g_3;  case '4': return g_4;  case '5': return g_5;
        case '6': return g_6;  case '7': return g_7;  case '8': return g_8;
        case '9': return g_9;  case 'A': return g_A;  case 'B': return g_B;
        case 'D': return g_D;  case 'F': return g_F;  case 'H': return g_H;
        case 'I': return g_I;  case 'L': return g_L;  case 'M': return g_M;
        case 'N': return g_N;  case 'O': return g_O;  case 'P': return g_P;
        case 'S': return g_S;  case 'V': return g_V;  case 'm': return g_m;
        default:  return g_sp;
    }
}

static void draw_str(const char *s, int x0, int y0) {
    for (int i = 0; s[i]; i++) {
        const uint8_t *g = get_glyph(s[i]);
        for (int col = 0; col < 5; col++) {
            uint8_t bits = g[col];
            for (int row = 0; row < 7; row++) {
                if (bits & (1u << row)) fb_set_pixel(x0 + i * 6 + col, y0 + row);
            }
        }
    }
}

static void fmt_int(char *buf, int val, int width) {
    int neg = 0;
    if (val < 0) { neg = 1; val = -val; }
    int pos = width;
    buf[pos] = '\0';
    for (int i = width - 1; i >= 0; i--) {
        if (val > 0 || i == width - 1) {
            buf[i] = (char)('0' + (val % 10));
            val /= 10;
        } else if (neg) {
            buf[i] = '-';
            neg = 0;
        } else {
            buf[i] = ' ';
        }
    }
}

/* =========================================================================
 * TIM3 25 kHz Unipolar Low-Side-Decay PWM
 * ========================================================================= */
static volatile int16_t cur_pwm_a = 0;
static volatile int16_t cur_pwm_b = 0;

static void pwm_set_phases(int16_t da, int16_t db) {
    if (da >  PWM_MAX_DELTA) da =  PWM_MAX_DELTA;
    if (da < -PWM_MAX_DELTA) da = -PWM_MAX_DELTA;
    if (db >  PWM_MAX_DELTA) db =  PWM_MAX_DELTA;
    if (db < -PWM_MAX_DELTA) db = -PWM_MAX_DELTA;
    cur_pwm_a = da;
    cur_pwm_b = db;

    /* Unipolar low-side decay: OCM=7 (PWM2) -> CCR=ARR is 0V (low-side ON) */
    if (da >= 0) {
        TIM3_CCDAT1 = (uint16_t)(PWM_ARR - da);
        TIM3_CCDAT2 = (uint16_t)PWM_ARR;
    } else {
        TIM3_CCDAT1 = (uint16_t)PWM_ARR;
        TIM3_CCDAT2 = (uint16_t)(PWM_ARR + da);
    }
    if (db >= 0) {
        TIM3_CCDAT3 = (uint16_t)(PWM_ARR - db);
        TIM3_CCDAT4 = (uint16_t)PWM_ARR;
    } else {
        TIM3_CCDAT3 = (uint16_t)PWM_ARR;
        TIM3_CCDAT4 = (uint16_t)(PWM_ARR + db);
    }
}

static void pwm_init(void) {
    RCC_APB1PCLKEN |= (1u << 1); /* TIM3EN */

    gpio_config_af(GPIOA_BASE, 6u, 2u, 0); /* PA6 = TIM3_CH1 (phaseA1) */
    gpio_config_af(GPIOA_BASE, 7u, 2u, 0); /* PA7 = TIM3_CH2 (phaseA2) */
    gpio_config_af(GPIOB_BASE, 0u, 2u, 0); /* PB0 = TIM3_CH3 (phaseB1) */
    gpio_config_af(GPIOB_BASE, 1u, 2u, 0); /* PB1 = TIM3_CH4 (phaseB2) */

    TIM3_CTRL1 = 0u;
    TIM3_PSC   = 0u;
    TIM3_AR    = PWM_ARR;

    /* OCM = 111 (PWM mode 2, 0x70) + OCxPE (0x08) on CH1..CH4 */
    TIM3_CCMOD1 = 0x7878u;
    TIM3_CCMOD2 = 0x7878u;
    TIM3_CCEN   = (1u << 0) | (1u << 4) | (1u << 8) | (1u << 12);

    pwm_set_phases(0, 0);

    /* Center-aligned mode 1 (CMS=01 -> 1<<5), ARPEN (1<<7), CNTEN (1<<0) */
    TIM3_CTRL1 = (1u << 7) | (1u << 5) | (1u << 0);
}

/* =========================================================================
 * ADC: PA2 (CH3 currentA), PA1 (CH2 currentB), PA3 (CH4 vBus)
 * ========================================================================= */
static uint16_t zero_a = 2048u;
static uint16_t zero_b = 2048u;

static void adc_init(void) {
    RCC_AHBPCLKEN |= (1u << 12); /* ADCEN */
    /* ADC1MCLK = HSI/16 (1 MHz -> 0xF000), ADCHCLK = HCLK/8 (8 MHz -> 4) */
    RCC_CFG2 = (RCC_CFG2 & ~0x0001F1FFu) | 0x0000F004u;

    gpio_config_analog(GPIOA_BASE, 1u); /* PA1 = CH2 currentB */
    gpio_config_analog(GPIOA_BASE, 2u); /* PA2 = CH3 currentA */
    gpio_config_analog(GPIOA_BASE, 3u); /* PA3 = CH4 vBus */

    ADC_CTRL3 = 3u; /* AHB clock mode, 12-bit (RES=3) */
    ADC_CTRL1 = (1u << 8); /* SCANMD = 1 */
    /* JEXTSEL = 111 (JSWSTART, bits 14:12), JEXTTRIG = 1 (bit 15), ON = 1 (bit 0) */
    ADC_CTRL2 = (1u << 15) | (7u << 12) | (1u << 0);

    /* Sample time: 13.5 cycles (2) for CH2, CH3, CH4 */
    ADC_SAMPT2 = (2u << (3u * 2u)) | (2u << (3u * 3u)) | (2u << (3u * 4u));

    /* JSEQ: 3 injected channels (JL=2 -> 2<<20): rank1=CH3(IA), rank2=CH2(IB), rank3=CH4(Vbus) */
    ADC_JSEQ = (2u << 20) | (3u << 5) | (2u << 10) | (4u << 15);

    /* Wait for ADC RDY (bit 5 of CTRL3) */
    for (uint32_t t = 200000u; t && ((ADC_CTRL3 & (1u << 5)) == 0u); t--) {}

    /* Calibrate ADC */
    ADC_CTRL2 |= (1u << 2); /* CAL = 1 */
    for (uint32_t t = 200000u; t && (ADC_CTRL2 & (1u << 2)); t--) {}
}

static void adc_read_lowside_synced(uint16_t *ra, uint16_t *rb, uint16_t *rv) {
    /* Wait for TIM3 CNT near bottom-of-triangle (0V window for GS8632 recovery) */
    uint32_t guard = 20000u;
    while (TIM3_CNT < 460u && --guard) {}
    guard = 20000u;
    while (TIM3_CNT > 60u && --guard) {}

    ADC_STS &= ~(1u << 2); /* Clear JENDC */
    ADC_CTRL2 |= (1u << 21); /* JSWSTART */
    while ((ADC_STS & (1u << 2)) == 0u) {}

    *ra = (uint16_t)(ADC_JDAT1 & 0x0FFFu);
    *rb = (uint16_t)(ADC_JDAT2 & 0x0FFFu);
    *rv = (uint16_t)(ADC_JDAT3 & 0x0FFFu);
}

/* =========================================================================
 * CAN (500 kbps on PA11/PA12 AF1) + Bootloader Jump (0x50 0x01)
 * ========================================================================= */
static void enter_bootloader_iap(void) {
    pwm_set_phases(0, 0);
    /* Unlock Flash */
    FLASH_KEY = 0x45670123u;
    FLASH_KEY = 0xCDEF89ABu;
    while (FLASH_STS & 1u) {}
    /* Erase page 0x08002800 */
    FLASH_CTRL |= (1u << 1); /* PER */
    FLASH_ADD = 0x08002800u;
    FLASH_CTRL |= (1u << 6); /* START */
    while (FLASH_STS & 1u) {}
    FLASH_CTRL &= ~(1u << 1);
    /* Program 0x00000001 at 0x08002800 */
    FLASH_CTRL |= (1u << 0); /* PG */
    *(volatile uint32_t *)0x08002800u = 0x00000001u;
    while (FLASH_STS & 1u) {}
    FLASH_CTRL &= ~(1u << 0);
    /* NVIC_SystemReset() */
    __asm__ volatile ("dsb");
    SCB_AIRCR = 0x05FA0004u;
    while (1) {}
}

static void can_init_500k(void) {
    RCC_APB2PCLKEN |= (1u << 0) | (1u << 2); /* AFIO + GPIOA */
    RCC_APB1PCLKEN |= (1u << 25);            /* CANEN */
    RCC_APB1PRST   |= (1u << 25);
    RCC_APB1PRST   &= ~(1u << 25);

    /* PA11 = CAN_RX (AF1, pull-up), PA12 = CAN_TX (AF1) */
    gpio_config_af(GPIOA_BASE, 11u, 1u, 1);
    gpio_config_af(GPIOA_BASE, 12u, 1u, 0);

    CAN_INTE = 0u; /* Ensure no CAN IRQs enabled from bootloader */

    /* Request init mode (INRQ=1), exit sleep (SLEEP=0) */
    CAN_MCTRL = (1u << 0);
    while ((CAN_MSTS & (1u << 0)) == 0u) {}

    /* ABOM=1 (bit 6), TXFP=1 (bit 2), INRQ=1 (bit 0) */
    CAN_MCTRL = (1u << 6) | (1u << 2) | (1u << 0);

    /* PCLK1 = 16 MHz -> BRP=2 (1), SJW=1tq (0), BS1=10tq (9), BS2=5tq (4) -> 500 kbps */
    CAN_BTIM = (0u << 24) | (4u << 20) | (9u << 16) | 1u;

    /* Leave init mode */
    CAN_MCTRL &= ~(1u << 0);
    while (CAN_MSTS & (1u << 0)) {}

    /* Filter 0: accept all standard frames into FIFO0 */
    CAN_FMC  |= (1u << 0); /* FINIT */
    CAN_FS1  |= (1u << 0); /* 32-bit scale */
    CAN_FM1  &= ~(1u << 0); /* Mask mode */
    CAN_FFA1 &= ~(1u << 0); /* FIFO 0 */
    CAN_F0_FR1 = 0u;
    CAN_F0_FR2 = 0u;
    CAN_FA1  |= (1u << 0); /* Activate filter 0 */
    CAN_FMC  &= ~(1u << 0);
}

static void can_send_std(uint16_t std_id, const uint8_t *data, uint8_t len) {
    if ((CAN_TSTS & (1u << 26)) == 0u) return; /* TX mailbox 0 busy */
    uint32_t lo = 0u, hi = 0u;
    for (uint8_t i = 0; i < len && i < 4u; i++) lo |= ((uint32_t)data[i] << (i * 8u));
    for (uint8_t i = 4; i < len && i < 8u; i++) hi |= ((uint32_t)data[i] << ((i - 4u) * 8u));
    CAN_TX0_TMDL = lo;
    CAN_TX0_TMDH = hi;
    CAN_TX0_TMDT = (uint32_t)(len & 0xFu);
    CAN_TX0_TMI  = ((uint32_t)std_id << 21) | 1u; /* TXRQ */
}

/* =========================================================================
 * Control State & SysTick (4 kHz)
 * ========================================================================= */
static volatile uint8_t  ctrl_mode = 0u; /* 0=OFF, 1=HOLD_A, 2=HOLD_B, 3=SPIN */
static volatile int16_t  ctrl_arg  = 0;
static volatile uint16_t spin_phase = 0u;

static void can_poll_rx(void) {
    int limit = 8;
    while ((CAN_RFF0 & 0x3u) && limit--) {
        uint32_t rmi  = CAN_RX0_RMI;
        uint32_t rmdt = CAN_RX0_RMDT;
        uint32_t rmdl = CAN_RX0_RMDL;
        uint16_t id   = (uint16_t)(rmi >> 21);
        uint8_t  dlc  = (uint8_t)(rmdt & 0xFu);
        uint8_t  b0   = (uint8_t)(rmdl & 0xFFu);
        uint8_t  b1   = (uint8_t)((rmdl >> 8) & 0xFFu);
        uint8_t  b2   = (uint8_t)((rmdl >> 16) & 0xFFu);
        uint8_t  b3   = (uint8_t)((rmdl >> 24) & 0xFFu);
        CAN_RFF0 |= (1u << 5); /* Release FIFO 0 */

        if (id == 0x01u && dlc >= 2u && b0 == 0x50u && b1 == 0x01u) {
            uint8_t reply[3] = {0x50u, 0x01u, (uint8_t)(0x01u + 0x50u + 0x01u)};
            can_send_std(0x01u, reply, 3u);
            delay_cycles(200000u);
            enter_bootloader_iap();
        } else if (id == 0x01u && dlc >= 4u && b0 == 0x10u) {
            ctrl_mode = b1;
            ctrl_arg  = (int16_t)(((uint16_t)b2 << 8) | b3);
        }
    }
}

void SysTick_Handler(void) {
    static uint8_t ms_div = 0u;
    if (++ms_div >= 4u) {
        ms_div = 0u;
        tick_ms++;
    }

    if (ctrl_mode == 0u) {
        pwm_set_phases(0, 0);
    } else if (ctrl_mode == 1u) {
        pwm_set_phases(ctrl_arg, 0);
    } else if (ctrl_mode == 2u) {
        pwm_set_phases(0, ctrl_arg);
    } else if (ctrl_mode == 3u) {
        int16_t amp = ctrl_arg;
        if (amp > PWM_MAX_DELTA) amp = PWM_MAX_DELTA;
        if (amp < 0) amp = 0;
        uint8_t idx = (uint8_t)(spin_phase >> 4);
        int16_t da = (int16_t)(((int32_t)sin256[idx] * amp) >> 7);
        int16_t db = (int16_t)(((int32_t)sin256[(uint8_t)(idx + 64u)] * amp) >> 7);
        pwm_set_phases(da, db);
        spin_phase = (uint16_t)(spin_phase + 1u);
    }
}

int main(void) {
    RCC_APB2PCLKEN |= (1u << 2) | (1u << 3) | (1u << 5); /* GPIOA, GPIOB, GPIOD */

    gpio_config_output(LED_PORT, LED_PIN, 0, 0);
    GPIO_PBSC(LED_PORT) = (1u << LED_PIN);
    gpio_config_output(OLED_RES_PORT, OLED_RES_PIN, 0, 0);
    sda_high(); scl_high();
    gpio_config_output(OLED_SDA_PORT, OLED_SDA_PIN, 1, 1);
    gpio_config_output(OLED_SCL_PORT, OLED_SCL_PIN, 1, 1);

    oled_init();
    fb_clear(); draw_str("0:BOOT", 2, 2); oled_flush();

    clock_init_64mhz();
    fb_clear(); draw_str("1:CLK", 2, 2); oled_flush();

    pwm_init();
    fb_clear(); draw_str("2:PWM", 2, 2); oled_flush();

    adc_init();
    fb_clear(); draw_str("3:ADC", 2, 2); oled_flush();

    can_init_500k();
    fb_clear(); draw_str("4:CAN", 2, 2); oled_flush();

    /* Calibrate zero-current ADC offsets at 0 V */
    uint32_t sum_a = 0u, sum_b = 0u;
    for (int i = 0; i < 64; i++) {
        uint16_t ra, rb, rv;
        adc_read_lowside_synced(&ra, &rb, &rv);
        sum_a += ra;
        sum_b += rb;
    }
    zero_a = (uint16_t)(sum_a >> 6);
    zero_b = (uint16_t)(sum_b >> 6);

    /* 4 kHz SysTick @ 64 MHz (16000 - 1) */
    SYST_RVR = 16000u - 1u;
    SYST_CVR = 0u;
    SYST_CSR = 0x7u;

    uint32_t last_can_tx  = 0u;
    uint32_t last_oled_tx = 0u;
    uint32_t last_led_tx  = 0u;
    uint8_t  led_state    = 0u;

    while (1) {
        can_poll_rx();

        uint16_t ra, rb, rv;
        adc_read_lowside_synced(&ra, &rb, &rv);

        /* Current scale: 0.05 ohm * 6.65 = 0.3325 V/A; 3.3V/4096 -> 2.423 mA/count */
        int32_t ia_ma = -((int32_t)ra - (int32_t)zero_a) * 2423 / 1000;
        int32_t ib_ma =  ((int32_t)rb - (int32_t)zero_b) * 2423 / 1000;
        /* Vbus divider: 15.4k / 1k = 16.4x -> Vbus_mV = rv * 3300 * 164 / 40960 */
        uint16_t vbus_mv = (uint16_t)((((uint32_t)rv * 541200u) >> 12) / 10u);

        uint32_t now = tick_ms;
        if ((uint32_t)(now - last_can_tx) >= 20u) {
            last_can_tx = now;
            uint8_t pkt[8];
            pkt[0] = (uint8_t)(ia_ma & 0xFF);
            pkt[1] = (uint8_t)((ia_ma >> 8) & 0xFF);
            pkt[2] = (uint8_t)(ib_ma & 0xFF);
            pkt[3] = (uint8_t)((ib_ma >> 8) & 0xFF);
            pkt[4] = (uint8_t)(vbus_mv & 0xFF);
            pkt[5] = (uint8_t)((vbus_mv >> 8) & 0xFF);
            pkt[6] = (uint8_t)(int8_t)((cur_pwm_a * 100) / (int)PWM_ARR);
            pkt[7] = (uint8_t)(int8_t)((cur_pwm_b * 100) / (int)PWM_ARR);
            can_send_std(0x100u, pkt, 8u);
        }

        if ((uint32_t)(now - last_oled_tx) >= 150u) {
            last_oled_tx = now;
            char line[16];
            fb_clear();

            /* Line 1: V=xx.x */
            uint32_t v_d10 = vbus_mv / 100u;
            line[0]='V'; line[1]='=';
            line[2]=(char)('0' + ((v_d10 / 100u) % 10u));
            line[3]=(char)('0' + ((v_d10 / 10u) % 10u));
            line[4]='.';
            line[5]=(char)('0' + (v_d10 % 10u));
            line[6]=' ';
            line[7]='M';
            line[8]=(char)('0' + (ctrl_mode % 10u));
            line[9]='\0';
            draw_str(line, 2, 2);

            /* Line 2: IA=xxxx */
            line[0]='I'; line[1]='A'; line[2]='=';
            fmt_int(&line[3], (int)ia_ma, 5);
            draw_str(line, 2, 14);

            /* Line 3: IB=xxxx */
            line[0]='I'; line[1]='B'; line[2]='=';
            fmt_int(&line[3], (int)ib_ma, 5);
            draw_str(line, 2, 26);

            oled_flush();
        }

        if ((uint32_t)(now - last_led_tx) >= 250u) {
            last_led_tx = now;
            led_state ^= 1u;
            if (led_state) GPIO_PBSC(LED_PORT) = (1u << LED_PIN);
            else           GPIO_PBC(LED_PORT)  = (1u << LED_PIN);
        }
    }
}

/* =========================================================================
 * Vector Table (VTOR = 0x08003000)
 * ========================================================================= */
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;

void Reset_Handler(void) {
    /* Clear all NVIC enables/pending flags left over from bootloader */
    *(volatile uint32_t *)0xE000E180u = 0xFFFFFFFFu;
    *(volatile uint32_t *)0xE000E184u = 0xFFFFFFFFu;
    *(volatile uint32_t *)0xE000E280u = 0xFFFFFFFFu;
    *(volatile uint32_t *)0xE000E284u = 0xFFFFFFFFu;
    SCB_VTOR = 0x08003000u;
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;
    dst = &_sbss;
    while (dst < &_ebss) *dst++ = 0u;
    main();
    while (1) {}
}

void Default_Handler(void) {
    while (1) {
        GPIO_PBSC(LED_PORT) = (1u << LED_PIN);
        delay_cycles(400000u);
        GPIO_PBC(LED_PORT)  = (1u << LED_PIN);
        delay_cycles(400000u);
    }
}

__attribute__((section(".isr_vector")))
const uint32_t vectors[16] = {
    (uint32_t)&_estack,
    (uint32_t)Reset_Handler,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    0u, 0u, 0u, 0u,
    (uint32_t)Default_Handler,
    (uint32_t)Default_Handler,
    0u,
    (uint32_t)Default_Handler,
    (uint32_t)SysTick_Handler,
};
