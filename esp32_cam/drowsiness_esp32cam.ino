/*
 * Driver Drowsiness Detection System — ESP32-CAM Optimal Edition (v2.1)
 * Target: AI-Thinker ESP32-CAM (OV2640) + Optional ILI9341 320x240 SPI TFT
 * Compatible with: Velxio ESP32-CAM Simulator (PSRAM=0) & Real Hardware
 *
 * Ultra-Low-RAM Optimizations for ESP32-CAM:
 *   - Drops mouth/yawn (MAR) and 3D head-pose (solvePnP) to maximize FPS.
 *   - Zero duplicate luma buffer! Computes BT.601 luminance + gamma LUT
 *     on-the-fly directly from RGB565 (saves 19.2 KB internal DRAM).
 *   - Initializes OV2640 camera FIRST so cam_hal gets the largest contiguous
 *     DMA buffer block (critical when PSRAM is absent, e.g., Velxio simulator).
 *   - Uses CAMERA_FB_IN_PSRAM when PSRAM exists, else CAMERA_FB_IN_DRAM safely.
 *   - Allocates the single 38.4 KB RGB565 frame buffer ONCE in setup()
 *     (ps_malloc if PSRAM present, else malloc) — zero heap churn in loop().
 *   - Embedded Eye-Openness Score (EOS) fuses dark pupil/iris density and
 *     horizontal eyelid edge energy |Gy| inside dual eye ROIs.
 *   - Trimmed-mean auto-calibration (30 active frames), hysteresis blink
 *     filtering (rejects 1-frame glitches), 120-byte PERCLOS ring buffer, and
 *     highest-first escalation: NORMAL -> WARNING -> ALARM -> EMERGENCY.
 *
 * Pinout (matches Velxio ESP32-CAM + ILI9341 example):
 *   OV2640:  PWDN=32, RESET=-1, XCLK=0, SIOD=26, SIOC=27,
 *            Y9..Y2=35,34,39,36,21,19,18,5, VSYNC=25, HREF=23, PCLK=22
 *   ILI9341: CS=15, DC=14, RST=2, MOSI=13, SCK=12 (VSPI)
 *   Alerts:  Flash LED=4, Optional Buzzer=16
 */

#include <Arduino.h>
#include <SPI.h>
#include "esp_camera.h"
#include "img_converters.h"
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>

// ---------------- Pin Configuration (AI-Thinker ESP32-CAM) ----------------
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ILI9341 320x240 SPI TFT (matches Velxio pre-wired circuit)
#define TFT_CS            15
#define TFT_DC            14
#define TFT_RST            2
#define TFT_MOSI          13
#define TFT_SCK           12

// Alert peripherals (non-conflicting GPIOs)
#define ALERT_LED_PIN      4   // Onboard flash LED
#define BUZZER_PIN        16   // Free broken-out pin for optional buzzer
#define ENABLE_FLASH_ALERT 1   // Set 0 on real hardware if flash is too bright

// ---------------- Frame & Algorithm Constants ----------------
static const int FRAME_W = 160;
static const int FRAME_H = 120;
static const int NUM_PIXELS = FRAME_W * FRAME_H;

static const uint8_t  LOW_LIGHT_LUMA_THR   = 68;     // Enable gamma LUT below this
static const uint8_t  MIN_FACE_CONTRAST    = 14;     // Skip flat/blank scenes
static const int      CALIBRATION_SAMPLES  = 30;     // Trimmed-mean baseline frames
static const uint32_t BLINK_MIN_MS         = 60;
static const uint32_t BLINK_MAX_MS         = 500;
static const int      BLINK_MIN_FRAMES     = 2;      // Reject single-frame glitches
static const uint32_t WARN_CLOSED_MS       = 800;    // 0.8s -> WARNING
static const uint32_t ALARM_CLOSED_MS      = 1500;   // 1.5s -> ALARM
static const uint32_t EMERG_CLOSED_MS      = 2500;   // 2.5s -> EMERGENCY
static const int      PERCLOS_WIN_SAMPLES  = 120;    // 120-byte ring buffer
static const int      PERCLOS_MIN_SAMPLES  = 25;     // Warm-up guard before PERCLOS alerts
static const int      PERCLOS_WARN_PCT     = 15;
static const int      PERCLOS_ALARM_PCT    = 25;

// Display geometry (320x240 landscape)
static const int DISP_W = 320;
static const int DISP_H = 240;
static const int PREV_X = 8;
static const int PREV_Y = 30;
static const int GRAPH_X = 8;
static const int GRAPH_Y = 162;
static const int GRAPH_W = 160;
static const int GRAPH_H = 50;

// RGB565 colors
static const uint16_t COL_BG      = 0x0861;
static const uint16_t COL_PANEL   = 0x18E4;
static const uint16_t COL_BORDER  = 0x31A7;
static const uint16_t COL_NORMAL  = 0x2E6D;
static const uint16_t COL_WARNING = 0xFFE0;
static const uint16_t COL_ALARM   = 0xFD20;
static const uint16_t COL_EMERG   = 0xF800;
static const uint16_t COL_CYAN    = 0x06FF;
static const uint16_t COL_WHITE   = 0xFFFF;
static const uint16_t COL_MUTED   = 0x9CD3;

enum DrowsinessLevel : uint8_t {
  LVL_NORMAL    = 0,
  LVL_WARNING   = 1,
  LVL_ALARM     = 2,
  LVL_EMERGENCY = 3
};

// ---------------- Minimal Static State (< 1 KB DRAM) ----------------
static SPIClass tftSPI(VSPI);
static Adafruit_ILI9341 tft = Adafruit_ILI9341(&tftSPI, TFT_DC, TFT_CS, TFT_RST);

// Allocated ONCE after esp_camera_init() so cam_hal gets contiguous DMA RAM
static uint16_t* rgb565_buf = nullptr;

static uint8_t gamma_lut[256];
static uint8_t eos_hist[GRAPH_W];
static int     eos_hist_idx = 0;

static uint8_t perclos_ring[PERCLOS_WIN_SAMPLES];
static int     perclos_idx = 0;
static int     perclos_count = 0;
static int     perclos_closed_sum = 0;

static bool     cam_ready = false;
static bool     calibrated = false;
static int      cal_count = 0;
static uint16_t cal_vals[CALIBRATION_SAMPLES];
static float    open_baseline = 0.0f;
static float    eos_threshold = 22.0f;
static float    eos_hysteresis = 3.0f;
static float    eos_smoothed = 0.0f;
static bool     low_light_active = false;

static bool     eyes_closed = false;
static uint32_t closed_since_ms = 0;
static uint32_t closed_dur_ms = 0;
static int      closed_frames = 0;

static uint32_t blink_count = 0;
static uint32_t blink_ts_ring[32];
static int      blink_ts_idx = 0;
static int      blink_ts_count = 0;

static uint32_t warn_episodes = 0;
static uint32_t alarm_episodes = 0;
static uint32_t emerg_episodes = 0;
static DrowsinessLevel current_level = LVL_NORMAL;
static DrowsinessLevel prev_level = LVL_NORMAL;

// Dynamic eye ROI coordinates (within 160x120 frame)
static int left_eye_x = 44, right_eye_x = 96, eye_y = 42;
static const int EYE_W = 24, EYE_H = 18;

static uint32_t frame_counter = 0;
static uint32_t fps_frames = 0;
static uint32_t fps_timer_ms = 0;
static float    current_fps = 0.0f;
static uint32_t last_alert_toggle_ms = 0;
static bool     alert_pin_state = false;
static uint32_t last_serial_ms = 0;

// ---------------- Inline Zero-Buffer Luminance ----------------
static inline uint8_t rgb565ToLuma(uint16_t p) {
  uint8_t r = ((p >> 11) & 0x1F) << 3;
  uint8_t g = ((p >> 5)  & 0x3F) << 2;
  uint8_t b = (p & 0x1F) << 3;
  return (uint8_t)((77U * r + 150U * g + 29U * b) >> 8);
}

static inline uint8_t pixelLuma(int x, int y) {
  uint8_t yv = rgb565ToLuma(rgb565_buf[y * FRAME_W + x]);
  return low_light_active ? gamma_lut[yv] : yv;
}

static inline const char* levelName(DrowsinessLevel lvl) {
  switch (lvl) {
    case LVL_WARNING:   return "WARNING";
    case LVL_ALARM:     return "ALARM";
    case LVL_EMERGENCY: return "EMERG";
    default:            return "NORMAL";
  }
}

static inline uint16_t levelColor(DrowsinessLevel lvl) {
  switch (lvl) {
    case LVL_WARNING:   return COL_WARNING;
    case LVL_ALARM:     return COL_ALARM;
    case LVL_EMERGENCY: return COL_EMERG;
    default:            return COL_NORMAL;
  }
}

static void initGammaLUT() {
  for (int i = 0; i < 256; i++) {
    float v = powf((float)i / 255.0f, 0.58f) * 255.0f;
    gamma_lut[i] = (uint8_t)(v > 255.0f ? 255.0f : v);
  }
}

static bool initCamera() {
  camera_config_t config;
  memset(&config, 0, sizeof(config));
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_QQVGA; // 160x120 — optimal for ESP32-CAM
  config.jpeg_quality = psramFound() ? 12 : 20;
  config.fb_count     = 1;
  config.fb_location  = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[ERR] esp_camera_init failed: 0x%x (free_heap=%lu)\n",
                  err, (unsigned long)ESP.getFreeHeap());
    return false;
  }
  return true;
}

// Fast subsampled mean luminance + contrast check directly on RGB565
static void analyzeScene(uint8_t &out_mean, uint8_t &out_contrast) {
  uint32_t sum = 0;
  uint32_t sq = 0;
  uint32_t n = 0;
  for (int i = 0; i < NUM_PIXELS; i += 8) {
    uint8_t y = rgb565ToLuma(rgb565_buf[i]);
    sum += y;
    sq += (uint32_t)y * y;
    n++;
  }
  uint32_t mean = sum / (n ? n : 1);
  low_light_active = (mean < LOW_LIGHT_LUMA_THR);
  out_mean = low_light_active ? gamma_lut[mean] : (uint8_t)mean;

  int32_t var = (int32_t)(sq / (n ? n : 1)) - (int32_t)(mean * mean);
  if (var < 0) var = 0;
  out_contrast = (uint8_t)sqrtf((float)var);
}

// Embedded Eye-Openness Score (EOS) directly from RGB565 (no luma_buf needed)
static float computeEyeOpenness(int rx, int ry, int rw, int rh) {
  if (rx < 1) rx = 1;
  if (ry < 1) ry = 1;
  if (rx + rw >= FRAME_W - 1) rw = FRAME_W - rx - 2;
  if (ry + rh >= FRAME_H - 1) rh = FRAME_H - ry - 2;
  if (rw <= 2 || rh <= 2) return 0.0f;

  uint32_t sum = 0;
  uint32_t edge_y = 0;
  int count = rw * rh;

  for (int y = ry; y < ry + rh; y++) {
    for (int x = rx; x < rx + rw; x++) {
      sum += pixelLuma(x, y);
      int gy = abs((int)pixelLuma(x, y + 1) - (int)pixelLuma(x, y - 1));
      edge_y += (uint32_t)gy;
    }
  }

  int dark_thr = (int)(sum / count) - 18;
  if (dark_thr < 10) dark_thr = 10;

  uint32_t dark_hits = 0;
  for (int y = ry; y < ry + rh; y++) {
    for (int x = rx; x < rx + rw; x++) {
      if ((int)pixelLuma(x, y) < dark_thr) dark_hits++;
    }
  }

  float mean_edge = (float)edge_y / (float)count;
  float dark_pct  = (float)dark_hits * 100.0f / (float)count;
  return 0.65f * mean_edge + 0.35f * dark_pct;
}

static void updateEyeBandROI() {
  int best_y = 42;
  uint32_t best_energy = 0;
  for (int y = 26; y <= 60; y += 2) {
    uint32_t row_e = 0;
    for (int x = 32; x < 128; x += 2) {
      row_e += (uint32_t)abs((int)pixelLuma(x, y + 1) - (int)pixelLuma(x, y - 1));
    }
    if (row_e > best_energy) {
      best_energy = row_e;
      best_y = y;
    }
  }
  int target_y = best_y - (EYE_H / 2);
  if (target_y < 12) target_y = 12;
  if (target_y > 76) target_y = 76;
  eye_y = (eye_y * 3 + target_y) / 4;
}

static void addCalibrationSample(float eos) {
  if (cal_count >= CALIBRATION_SAMPLES) return;
  float scaled = eos * 100.0f;
  if (scaled > 65000.0f) scaled = 65000.0f;
  cal_vals[cal_count++] = (uint16_t)scaled;
  if (cal_count < CALIBRATION_SAMPLES) return;

  for (int i = 1; i < CALIBRATION_SAMPLES; i++) {
    uint16_t key = cal_vals[i];
    int j = i - 1;
    while (j >= 0 && cal_vals[j] > key) {
      cal_vals[j + 1] = cal_vals[j];
      j--;
    }
    cal_vals[j + 1] = key;
  }

  int start = CALIBRATION_SAMPLES / 5;
  int end   = (CALIBRATION_SAMPLES * 9) / 10;
  uint32_t acc = 0;
  for (int i = start; i < end; i++) acc += cal_vals[i];
  open_baseline = ((float)acc / (float)(end - start)) / 100.0f;
  if (open_baseline < 8.0f) open_baseline = 8.0f;

  eos_threshold  = open_baseline * 0.68f;
  eos_hysteresis = open_baseline * 0.08f;
  calibrated = true;
  Serial.printf("[CAL] Done: baseline=%.2f thr=%.2f hyst=%.2f\n",
                open_baseline, eos_threshold, eos_hysteresis);
}

static int updatePerclos(bool closed) {
  if (perclos_count < PERCLOS_WIN_SAMPLES) {
    perclos_ring[perclos_idx] = closed ? 1 : 0;
    perclos_closed_sum += closed ? 1 : 0;
    perclos_count++;
  } else {
    perclos_closed_sum -= perclos_ring[perclos_idx];
    perclos_ring[perclos_idx] = closed ? 1 : 0;
    perclos_closed_sum += closed ? 1 : 0;
  }
  perclos_idx = (perclos_idx + 1) % PERCLOS_WIN_SAMPLES;
  return (perclos_count > 0) ? (perclos_closed_sum * 100 / perclos_count) : 0;
}

static float computeBlinkRate(uint32_t now_ms) {
  int valid = 0;
  uint32_t oldest = now_ms;
  for (int i = 0; i < blink_ts_count; i++) {
    uint32_t t = blink_ts_ring[i];
    if ((uint32_t)(now_ms - t) <= 60000UL) {
      valid++;
      if (t < oldest) oldest = t;
    }
  }
  if (valid < 2) return 0.0f;
  float span_s = (float)(now_ms - oldest) / 1000.0f;
  return (float)(valid - 1) * 60.0f / (span_s < 1.0f ? 1.0f : span_s);
}

static void drawRectOverlay(int rx, int ry, int rw, int rh, uint16_t color) {
  if (rx < 0) rx = 0;
  if (ry < 0) ry = 0;
  if (rx + rw >= FRAME_W) rw = FRAME_W - rx - 1;
  if (ry + rh >= FRAME_H) rh = FRAME_H - ry - 1;
  for (int x = rx; x <= rx + rw; x++) {
    rgb565_buf[ry * FRAME_W + x] = color;
    rgb565_buf[(ry + rh) * FRAME_W + x] = color;
  }
  for (int y = ry; y <= ry + rh; y++) {
    rgb565_buf[y * FRAME_W + rx] = color;
    rgb565_buf[y * FRAME_W + rx + rw] = color;
  }
}

static void updateAlertOutputs(DrowsinessLevel lvl, uint32_t now_ms) {
  if (lvl == LVL_NORMAL) {
    alert_pin_state = false;
#if ENABLE_FLASH_ALERT
    digitalWrite(ALERT_LED_PIN, LOW);
#endif
    digitalWrite(BUZZER_PIN, LOW);
    return;
  }
  uint32_t period_ms = (lvl == LVL_EMERGENCY) ? 120 : (lvl == LVL_ALARM ? 260 : 600);
  if (now_ms - last_alert_toggle_ms >= period_ms) {
    last_alert_toggle_ms = now_ms;
    alert_pin_state = !alert_pin_state;
#if ENABLE_FLASH_ALERT
    digitalWrite(ALERT_LED_PIN, alert_pin_state ? HIGH : LOW);
#endif
    digitalWrite(BUZZER_PIN, alert_pin_state ? HIGH : LOW);
  }
}

static void drawStaticUI() {
  tft.fillScreen(COL_BG);
  tft.fillRect(0, 0, DISP_W, 24, COL_PANEL);
  tft.setTextColor(COL_CYAN, COL_PANEL);
  tft.setTextSize(1);
  tft.setCursor(8, 8);
  tft.print("ESP32-CAM DROWSINESS MONITOR v2.1");

  tft.drawRect(PREV_X - 1, PREV_Y - 1, FRAME_W + 2, FRAME_H + 2, COL_BORDER);
  tft.drawRect(GRAPH_X - 1, GRAPH_Y - 1, GRAPH_W + 2, GRAPH_H + 2, COL_BORDER);
  tft.fillRoundRect(178, 29, 134, 183, 4, COL_PANEL);
  tft.drawRoundRect(178, 29, 134, 183, 4, COL_BORDER);
}

static void renderGraph() {
  tft.fillRect(GRAPH_X, GRAPH_Y, GRAPH_W, GRAPH_H, 0x0841);
  float scale_max = (open_baseline > 10.0f) ? open_baseline * 1.45f : 50.0f;

  int ty = GRAPH_Y + GRAPH_H - 1 - (int)((eos_threshold / scale_max) * (GRAPH_H - 2));
  if (ty < GRAPH_Y) ty = GRAPH_Y;
  if (ty >= GRAPH_Y + GRAPH_H) ty = GRAPH_Y + GRAPH_H - 1;
  for (int x = GRAPH_X; x < GRAPH_X + GRAPH_W; x += 4) {
    tft.drawPixel(x, ty, COL_WARNING);
  }

  uint16_t line_col = eyes_closed ? COL_EMERG : COL_CYAN;
  for (int i = 1; i < GRAPH_W; i++) {
    int idx0 = (eos_hist_idx + i - 1) % GRAPH_W;
    int idx1 = (eos_hist_idx + i) % GRAPH_W;
    int y0 = GRAPH_Y + GRAPH_H - 1 - (int)(((float)eos_hist[idx0] * 0.25f / scale_max) * (GRAPH_H - 2));
    int y1 = GRAPH_Y + GRAPH_H - 1 - (int)(((float)eos_hist[idx1] * 0.25f / scale_max) * (GRAPH_H - 2));
    if (y0 < GRAPH_Y) y0 = GRAPH_Y;
    if (y0 >= GRAPH_Y + GRAPH_H) y0 = GRAPH_Y + GRAPH_H - 1;
    if (y1 < GRAPH_Y) y1 = GRAPH_Y;
    if (y1 >= GRAPH_Y + GRAPH_H) y1 = GRAPH_Y + GRAPH_H - 1;
    tft.drawLine(GRAPH_X + i - 1, y0, GRAPH_X + i, y1, line_col);
  }
}

static void renderTelemetry(bool active_scene, int perclos_pct, float blink_rate, uint8_t luma) {
  uint16_t st_col = active_scene ? levelColor(current_level) : COL_MUTED;
  const char* st_txt = !active_scene ? "WAIT" : (!calibrated ? "CALIB" : levelName(current_level));

  tft.fillRect(184, 35, 122, 24, (current_level == LVL_EMERGENCY && active_scene) ? COL_EMERG : COL_BG);
  tft.setTextSize(2);
  tft.setTextColor((current_level == LVL_EMERGENCY && active_scene) ? COL_WHITE : st_col);
  tft.setCursor(192, 40);
  tft.print(st_txt);

  tft.setTextSize(1);
  tft.fillRect(184, 66, 122, 138, COL_PANEL);
  tft.setTextColor(COL_MUTED, COL_PANEL);
  tft.setCursor(186, 68);
  tft.print("EOS  : ");
  tft.setTextColor(COL_WHITE, COL_PANEL);
  tft.printf("%.1f/%.1f", eos_smoothed, eos_threshold);

  tft.setTextColor(COL_MUTED, COL_PANEL);
  tft.setCursor(186, 84);
  tft.print("PERCL: ");
  tft.setTextColor(perclos_pct >= PERCLOS_ALARM_PCT ? COL_EMERG :
                   (perclos_pct >= PERCLOS_WARN_PCT ? COL_WARNING : COL_NORMAL), COL_PANEL);
  tft.printf("%d%%", perclos_pct);

  tft.fillRect(186, 98, 116, 8, COL_BG);
  int pw = (perclos_pct * 116) / 60;
  if (pw > 116) pw = 116;
  tft.fillRect(186, 98, pw, 8, perclos_pct >= PERCLOS_ALARM_PCT ? COL_EMERG :
               (perclos_pct >= PERCLOS_WARN_PCT ? COL_WARNING : COL_NORMAL));

  tft.setTextColor(COL_MUTED, COL_PANEL);
  tft.setCursor(186, 114);
  tft.printf("BLINK: %lu (%.0f/m)", (unsigned long)blink_count, blink_rate);
  tft.setCursor(186, 130);
  tft.printf("CLOSE: %.2fs", (float)closed_dur_ms / 1000.0f);
  tft.setCursor(186, 146);
  tft.printf("W/A/E: %lu/%lu/%lu",
             (unsigned long)warn_episodes,
             (unsigned long)alarm_episodes,
             (unsigned long)emerg_episodes);
  tft.setCursor(186, 162);
  tft.printf("LUMA : %u %s", luma, low_light_active ? "GAMMA" : "OK   ");
  tft.setCursor(186, 178);
  tft.printf("FPS  : %.1f", current_fps);
  tft.setCursor(186, 194);
  tft.printf("HEAP : %lu KB", (unsigned long)(ESP.getFreeHeap() / 1024));

  tft.fillRect(0, 220, DISP_W, 20, COL_PANEL);
  tft.setTextColor(COL_MUTED, COL_PANEL);
  tft.setCursor(8, 226);
  if (!calibrated) {
    tft.printf("Calibrating %d/%d  (look at camera)", cal_count, CALIBRATION_SAMPLES);
  } else if (current_level == LVL_EMERGENCY) {
    tft.setTextColor(COL_EMERG, COL_PANEL);
    tft.print("WAKE UP! Sustained eye closure detected");
  } else {
    tft.printf("QQVGA 160x120 | #%lu | %s",
               (unsigned long)frame_counter,
               low_light_active ? "LOW-LIGHT BOOST" : "DAYLIGHT");
  }
}

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\n=== ESP32-CAM Drowsiness Detection v2.1 (Ultra-Low-RAM) ===");
  Serial.printf("Free heap (boot): %lu B | PSRAM: %lu B\n",
                (unsigned long)ESP.getFreeHeap(),
                (unsigned long)ESP.getFreePsram());

  pinMode(ALERT_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(ALERT_LED_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);

  initGammaLUT();
  memset(eos_hist, 0, sizeof(eos_hist));
  memset(perclos_ring, 0, sizeof(perclos_ring));

  // CRITICAL: Initialize OV2640 FIRST so DMA gets the largest contiguous block
  cam_ready = initCamera();

  // Allocate single RGB565 working buffer ONCE (PSRAM preferred, else DRAM)
  if (cam_ready) {
    if (psramFound()) {
      rgb565_buf = (uint16_t*)ps_malloc(NUM_PIXELS * sizeof(uint16_t));
    }
    if (!rgb565_buf) {
      rgb565_buf = (uint16_t*)malloc(NUM_PIXELS * sizeof(uint16_t));
    }
    if (!rgb565_buf) {
      Serial.printf("[ERR] rgb565_buf alloc failed (free_heap=%lu)\n",
                    (unsigned long)ESP.getFreeHeap());
      cam_ready = false;
    } else {
      Serial.printf("[OK] Camera + RGB565 buf ready | free_heap=%lu B\n",
                    (unsigned long)ESP.getFreeHeap());
    }
  }

  tftSPI.begin(TFT_SCK, -1, TFT_MOSI, TFT_CS);
  tft.begin();
  tft.setRotation(1);
  drawStaticUI();

  if (!cam_ready) {
    tft.setTextColor(COL_EMERG, COL_BG);
    tft.setCursor(16, 80);
    tft.print("CAMERA INIT FAILED");
  }

  fps_timer_ms = millis();
  last_serial_ms = millis();
}

void loop() {
  if (!cam_ready || !rgb565_buf) {
    delay(500);
    return;
  }

  uint32_t now_ms = millis();
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    delay(10);
    return;
  }

  bool ok = jpg2rgb565(fb->buf, fb->len, (uint8_t*)rgb565_buf, JPG_SCALE_NONE);
  esp_camera_fb_return(fb);
  if (!ok) {
    delay(5);
    return;
  }

  frame_counter++;
  fps_frames++;
  if (now_ms - fps_timer_ms >= 1000) {
    current_fps = (float)fps_frames * 1000.0f / (float)(now_ms - fps_timer_ms);
    fps_frames = 0;
    fps_timer_ms = now_ms;
  }

  uint8_t mean_luma = 0;
  uint8_t contrast = 0;
  analyzeScene(mean_luma, contrast);
  bool active_scene = (contrast >= MIN_FACE_CONTRAST) && (mean_luma >= 8);

  int perclos_pct = 0;
  float blink_rate = computeBlinkRate(now_ms);

  if (active_scene) {
    updateEyeBandROI();
    float left_eos  = computeEyeOpenness(left_eye_x,  eye_y, EYE_W, EYE_H);
    float right_eos = computeEyeOpenness(right_eye_x, eye_y, EYE_W, EYE_H);
    float raw_eos   = 0.5f * (left_eos + right_eos);

    if (eos_smoothed <= 0.01f) eos_smoothed = raw_eos;
    else eos_smoothed = 0.45f * raw_eos + 0.55f * eos_smoothed;

    int scaled = (int)(eos_smoothed * 4.0f);
    if (scaled < 0) scaled = 0;
    if (scaled > 255) scaled = 255;
    eos_hist[eos_hist_idx] = (uint8_t)scaled;
    eos_hist_idx = (eos_hist_idx + 1) % GRAPH_W;

    if (!calibrated) {
      addCalibrationSample(raw_eos);
      current_level = LVL_NORMAL;
    } else {
      if (!eyes_closed) {
        if (raw_eos < eos_threshold) {
          eyes_closed = true;
          closed_since_ms = now_ms;
          closed_dur_ms = 0;
          closed_frames = 1;
        }
      } else {
        if (raw_eos > (eos_threshold + eos_hysteresis)) {
          uint32_t dur = now_ms - closed_since_ms;
          if (closed_frames >= BLINK_MIN_FRAMES && dur >= BLINK_MIN_MS && dur <= BLINK_MAX_MS) {
            blink_count++;
            blink_ts_ring[blink_ts_idx] = now_ms;
            blink_ts_idx = (blink_ts_idx + 1) % 32;
            if (blink_ts_count < 32) blink_ts_count++;
          }
          eyes_closed = false;
          closed_dur_ms = 0;
          closed_frames = 0;
        } else {
          closed_dur_ms = now_ms - closed_since_ms;
          closed_frames++;
        }
      }

      perclos_pct = updatePerclos(eyes_closed);
      blink_rate = computeBlinkRate(now_ms);

      DrowsinessLevel lvl = LVL_NORMAL;
      if (closed_dur_ms >= EMERG_CLOSED_MS) lvl = LVL_EMERGENCY;
      else if (closed_dur_ms >= ALARM_CLOSED_MS) lvl = LVL_ALARM;
      else if (closed_dur_ms >= WARN_CLOSED_MS) lvl = LVL_WARNING;

      if (perclos_count >= PERCLOS_MIN_SAMPLES) {
        if (perclos_pct >= PERCLOS_ALARM_PCT && lvl < LVL_ALARM) lvl = LVL_ALARM;
        else if (perclos_pct >= PERCLOS_WARN_PCT && lvl < LVL_WARNING) lvl = LVL_WARNING;
      }

      if (lvl > prev_level) {
        if (lvl == LVL_WARNING) warn_episodes++;
        else if (lvl == LVL_ALARM) alarm_episodes++;
        else if (lvl == LVL_EMERGENCY) emerg_episodes++;
      }
      prev_level = current_level;
      current_level = lvl;
    }
  } else {
    current_level = LVL_NORMAL;
    eyes_closed = false;
    closed_dur_ms = 0;
    closed_frames = 0;
  }

  updateAlertOutputs(current_level, now_ms);

  uint16_t roi_col = active_scene ? (eyes_closed ? COL_EMERG : COL_CYAN) : COL_MUTED;
  drawRectOverlay(left_eye_x,  eye_y, EYE_W, EYE_H, roi_col);
  drawRectOverlay(right_eye_x, eye_y, EYE_W, EYE_H, roi_col);

  tft.drawRGBBitmap(PREV_X, PREV_Y, rgb565_buf, FRAME_W, FRAME_H);
  renderGraph();
  renderTelemetry(active_scene, perclos_pct, blink_rate, mean_luma);

  if (now_ms - last_serial_ms >= 500) {
    last_serial_ms = now_ms;
    Serial.printf(
      "[EOS] frame=%lu active=%d cal=%d state=%s eos=%.1f thr=%.1f perclos=%d%% blinks=%lu closed=%.2fs luma=%u contrast=%u fps=%.1f heap=%lu\n",
      (unsigned long)frame_counter,
      active_scene ? 1 : 0,
      calibrated ? 1 : 0,
      levelName(current_level),
      eos_smoothed,
      eos_threshold,
      perclos_pct,
      (unsigned long)blink_count,
      (float)closed_dur_ms / 1000.0f,
      mean_luma,
      contrast,
      current_fps,
      (unsigned long)ESP.getFreeHeap()
    );
  }
}
