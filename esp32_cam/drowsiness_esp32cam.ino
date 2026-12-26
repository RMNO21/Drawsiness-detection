/*
 * Driver Drowsiness Detection System — ESP32-CAM v3.0 (YCbCr + Eye-Aperture EAR Proxy)
 * Target: AI-Thinker ESP32-CAM (OV2640) + ILI9341 320x240 SPI TFT
 *
 * Completely redesigned detection algorithm (replacing weak fixed-box edge heuristic):
 *   1. YCbCr Skin-Color Face Tracking (80x60 subsampled, lighting-robust):
 *      Tracks actual face bounding box (fx, fy, fw, fh) across position & scale.
 *   2. Anatomy-Guided Dual-Eye / Pupil Localization (eyebrow-resistant):
 *      Searches upper-face left/right halves using dark-pupil surrounded by
 *      brighter sclera/skin, locking onto actual eye centers (not eyebrows!).
 *   3. Multi-Feature Embedded EAR Proxy (0..100 Openness Score):
 *      - Vertical/Horizontal dark iris aperture ratio (v_span / h_span)
 *      - Adaptive dark-iris pixel ratio relative to local bright percentile
 *      - Local eye-box luma contrast (high when white sclera + dark pupil visible)
 *      Uses bilateral fusion (0.6 * avg + 0.4 * min) for stability.
 *   4. Differential TFT Rendering:
 *      Updates only the new sparkline column + throttled telemetry text
 *      for dramatically higher FPS and fewer SPI stalls.
 *   5. Ultra-Low-RAM:
 *      Static state < 2 KB; single RGB565 buffer allocated once after cam init
 *      (works reliably even with PSRAM = 0 B in Velxio simulator).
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

// ILI9341 320x240 SPI TFT (Velxio pre-wired VSPI)
#define TFT_CS            15
#define TFT_DC            14
#define TFT_RST            2
#define TFT_MOSI          13
#define TFT_SCK           12

// Alert outputs
#define ALERT_LED_PIN      4   // Onboard flash LED
#define BUZZER_PIN        16   // Optional buzzer on free broken-out pin
#define ENABLE_FLASH_ALERT 1

// ---------------- Constants ----------------
static const int FRAME_W = 160;
static const int FRAME_H = 120;
static const int NUM_PIXELS = FRAME_W * FRAME_H;

// Tuned for responsive real-world + simulator testing
static const int      MIN_SKIN_PIXELS      = 120;    // on 80x60 grid (4800 total)
static const int      CALIBRATION_SAMPLES  = 15;     // Fast robust trimmed-mean cal
static const uint32_t BLINK_MIN_MS         = 60;
static const uint32_t BLINK_MAX_MS         = 550;
static const int      BLINK_MIN_FRAMES     = 2;
static const uint32_t WARN_CLOSED_MS       = 800;
static const uint32_t ALARM_CLOSED_MS      = 1500;
static const uint32_t EMERG_CLOSED_MS      = 2500;
static const int      PERCLOS_WIN_SAMPLES  = 120;
static const int      PERCLOS_MIN_SAMPLES  = 20;
static const int      PERCLOS_WARN_PCT     = 15;
static const int      PERCLOS_ALARM_PCT    = 25;

// Threshold ratios relative to calibrated open-eye baseline
static const float    THR_RATIO            = 0.62f;  // < 62% of open baseline = closed
static const float    HYST_RATIO           = 0.10f;  // reopen hysteresis band

// TFT layout (320x240 landscape)
static const int DISP_W  = 320;
static const int PREV_X  = 8;
static const int PREV_Y  = 30;
static const int GRAPH_X = 8;
static const int GRAPH_Y = 162;
static const int GRAPH_W = 160;
static const int GRAPH_H = 50;

// Colors (RGB565)
static const uint16_t COL_BG      = 0x0861;
static const uint16_t COL_PANEL   = 0x18E4;
static const uint16_t COL_BORDER  = 0x31A7;
static const uint16_t COL_FACE    = 0x2E6D;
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

struct FaceBox {
  bool valid;
  int x, y, w, h;
};

struct EyePoint {
  int cx, cy;
  int rw, rh;
};

struct EyeScore {
  float total;       // 0..100 fused openness
  float ear_proxy;   // v_span / h_span
  float dark_ratio;  // fraction of dark iris/pupil pixels
  float contrast;    // local stddev proxy
};

// ---------------- Static State (< 2 KB DRAM) ----------------
static SPIClass tftSPI(VSPI);
static Adafruit_ILI9341 tft = Adafruit_ILI9341(&tftSPI, TFT_DC, TFT_CS, TFT_RST);
static uint16_t* rgb565_buf = nullptr;

// Face tracking EMA state
static bool  face_locked = false;
static float sm_fx = 36, sm_fy = 16, sm_fw = 88, sm_fh = 92;

// Eye tracking EMA state
static int sm_lx = 58, sm_ly = 48, sm_rx = 102, sm_ry = 48;

// Histogram buffers for 80x60 YCbCr skin segmentation (280 B total)
static uint8_t skin_col[80];
static uint8_t skin_row[60];

// Calibration & eye state
static bool     cam_ready = false;
static bool     calibrated = false;
static int      cal_count = 0;
static float    cal_vals[CALIBRATION_SAMPLES];
static float    open_baseline = 55.0f;
static float    open_thr = 34.0f;
static float    open_hyst = 5.5f;
static float    score_smooth = 0.0f;
static float    last_ear_l = 0.0f, last_ear_r = 0.0f;

static bool     eyes_closed = false;
static uint32_t closed_since_ms = 0;
static uint32_t closed_dur_ms = 0;
static int      closed_frames = 0;

static uint32_t blink_count = 0;
static uint32_t blink_ts_ring[32];
static int      blink_ts_idx = 0;
static int      blink_ts_count = 0;

static uint8_t  perclos_ring[PERCLOS_WIN_SAMPLES];
static int      perclos_idx = 0;
static int      perclos_count = 0;
static int      perclos_closed_sum = 0;

static uint32_t warn_episodes = 0;
static uint32_t alarm_episodes = 0;
static uint32_t emerg_episodes = 0;
static DrowsinessLevel current_level = LVL_NORMAL;
static DrowsinessLevel prev_level = LVL_NORMAL;

// Differential sparkline cursor
static int      graph_x = 0;
static uint32_t last_hud_ms = 0;
static uint32_t last_serial_ms = 0;
static uint32_t frame_counter = 0;
static uint32_t fps_frames = 0;
static uint32_t fps_timer_ms = 0;
static float    current_fps = 0.0f;
static uint32_t last_alert_toggle_ms = 0;
static bool     alert_pin_state = false;

// ---------------- Fast Pixel Conversion Helpers ----------------
static inline void rgb565ToRGB(uint16_t p, int &r, int &g, int &b) {
  r = ((p >> 11) & 0x1F) << 3;
  g = ((p >> 5)  & 0x3F) << 2;
  b = (p & 0x1F) << 3;
}

static inline uint8_t pixelLuma(int x, int y) {
  if (x < 0) x = 0; else if (x >= FRAME_W) x = FRAME_W - 1;
  if (y < 0) y = 0; else if (y >= FRAME_H) y = FRAME_H - 1;
  int r, g, b;
  rgb565ToRGB(rgb565_buf[y * FRAME_W + x], r, g, b);
  return (uint8_t)((77 * r + 150 * g + 29 * b) >> 8);
}

static inline bool isSkinPixel(uint16_t p) {
  int r, g, b;
  rgb565ToRGB(p, r, g, b);
  // Fast integer BT.601 YCbCr
  int y  = (77 * r + 150 * g + 29 * b) >> 8;
  if (y < 40 || y > 245) return false;
  int cb = 128 + ((-43 * r - 85 * g + 128 * b) >> 8);
  int cr = 128 + ((128 * r - 107 * g - 21 * b) >> 8);
  // Inclusive skin cluster across lighting & skin tones
  return (cb >= 75 && cb <= 130 && cr >= 131 && cr <= 178);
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

// ---------------- Stage 1: YCbCr Face Bounding Box Tracker ----------------
static FaceBox detectFace() {
  memset(skin_col, 0, sizeof(skin_col));
  memset(skin_row, 0, sizeof(skin_row));

  int total_skin = 0;
  for (int gy = 0; gy < 60; gy++) {
    int row_base = (gy * 2) * FRAME_W;
    for (int gx = 0; gx < 80; gx++) {
      if (isSkinPixel(rgb565_buf[row_base + gx * 2])) {
        skin_col[gx]++;
        skin_row[gy]++;
        total_skin++;
      }
    }
  }

  FaceBox fb = {false, 0, 0, 0, 0};
  if (total_skin < MIN_SKIN_PIXELS) {
    return fb;
  }

  // Find peak column & row density to reject small background patches
  int max_c = 0, max_r = 0;
  for (int gx = 0; gx < 80; gx++) if (skin_col[gx] > max_c) max_c = skin_col[gx];
  for (int gy = 0; gy < 60; gy++) if (skin_row[gy] > max_r) max_r = skin_row[gy];

  int c_thr = (max_c * 28) / 100;
  int r_thr = (max_r * 28) / 100;
  if (c_thr < 4) c_thr = 4;
  if (r_thr < 4) r_thr = 4;

  // Find longest contiguous run exceeding threshold (isolates main face blob)
  int best_cs = 0, best_ce = 0, cur_s = -1;
  for (int gx = 0; gx < 80; gx++) {
    if (skin_col[gx] >= c_thr) {
      if (cur_s < 0) cur_s = gx;
      if (gx - cur_s > best_ce - best_cs) { best_cs = cur_s; best_ce = gx; }
    } else {
      cur_s = -1;
    }
  }

  int best_rs = 0, best_re = 0;
  cur_s = -1;
  for (int gy = 0; gy < 60; gy++) {
    if (skin_row[gy] >= r_thr) {
      if (cur_s < 0) cur_s = gy;
      if (gy - cur_s > best_re - best_rs) { best_rs = cur_s; best_re = gy; }
    } else {
      cur_s = -1;
    }
  }

  int x = best_cs * 2;
  int y = best_rs * 2;
  int w = (best_ce - best_cs + 1) * 2;
  int h = (best_re - best_rs + 1) * 2;

  if (w < 36 || h < 42) return fb;

  // Clamp aspect ratio to plausible human face bounds (avoid neck/chest bloat)
  int max_h = (w * 155) / 100;
  if (h > max_h) h = max_h;

  // Smooth tracking
  if (!face_locked) {
    sm_fx = x; sm_fy = y; sm_fw = w; sm_fh = h;
    face_locked = true;
  } else {
    sm_fx = 0.70f * sm_fx + 0.30f * x;
    sm_fy = 0.70f * sm_fy + 0.30f * y;
    sm_fw = 0.75f * sm_fw + 0.25f * w;
    sm_fh = 0.75f * sm_fh + 0.25f * h;
  }

  fb.valid = true;
  fb.x = (int)sm_fx;
  fb.y = (int)sm_fy;
  fb.w = (int)sm_fw;
  fb.h = (int)sm_fh;
  return fb;
}

// ---------------- Stage 2: Eyebrow-Resistant Eye Center Locator ----------------
// Finds the dark pupil/eye valley inside an anatomical eye search box by
// scoring dark center pixels flanked horizontally by brighter sclera/skin.
static EyePoint locateEyeCenter(int sx, int sy, int sw, int sh, int prev_cx, int prev_cy) {
  int rw = (sw * 60) / 100;
  int rh = (sh * 62) / 100;
  if (rw < 14) rw = 14; if (rw > 34) rw = 34;
  if (rh < 10) rh = 10; if (rh > 22) rh = 22;

  int best_x = prev_cx;
  int best_y = prev_cy;
  float best_score = -1e9f;

  int x0 = sx + 3, x1 = sx + sw - 4;
  int y0 = sy + 2, y1 = sy + sh - 3;
  if (x0 < 4) x0 = 4;
  if (x1 >= FRAME_W - 4) x1 = FRAME_W - 5;
  if (y0 < 4) y0 = 4;
  if (y1 >= FRAME_H - 4) y1 = FRAME_H - 5;

  for (int y = y0; y <= y1; y += 2) {
    for (int x = x0; x <= x1; x += 2) {
      // Dark pupil core (3x3 average approximation via 5-tap cross)
      int core = (pixelLuma(x, y) * 2 + pixelLuma(x - 1, y) + pixelLuma(x + 1, y) +
                  pixelLuma(x, y - 1) + pixelLuma(x, y + 1)) / 6;
      // Left & right flank (bright sclera / cheek / nose bridge)
      int flank = (pixelLuma(x - 5, y) + pixelLuma(x + 5, y)) / 2;
      // Lower skin cheek reference (distinguishes eye from eyebrow higher up)
      int below = pixelLuma(x, y + 5);
      // Slight penalty near very top border to suppress eyebrow attraction
      int top_pen = (y - y0 < 3) ? 10 : 0;

      float sc = (float)(flank - core) * 1.3f + (float)(below - core) * 0.7f - (float)top_pen;
      if (sc > best_score) {
        best_score = sc;
        best_x = x;
        best_y = y;
      }
    }
  }

  // Smooth eye anchor so tracking stays rock steady
  int cx = (prev_cx * 2 + best_x) / 3;
  int cy = (prev_cy * 2 + best_y) / 3;
  // Keep inside search box
  if (cx < x0) cx = x0; if (cx > x1) cx = x1;
  if (cy < y0) cy = y0; if (cy > y1) cy = y1;
  return {cx, cy, rw, rh};
}

// ---------------- Stage 3: Multi-Feature Embedded EAR Proxy ----------------
static EyeScore scoreEye(const EyePoint &ep) {
  int x0 = ep.cx - ep.rw / 2;
  int y0 = ep.cy - ep.rh / 2;
  int x1 = x0 + ep.rw;
  int y1 = y0 + ep.rh;
  if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
  if (x1 >= FRAME_W) x1 = FRAME_W - 1;
  if (y1 >= FRAME_H) y1 = FRAME_H - 1;

  int w = x1 - x0 + 1;
  int h = y1 - y0 + 1;
  if (w < 6 || h < 6) return {0.0f, 0.0f, 0.0f, 0.0f};

  // Compute local luminance histogram (16 bins) to find adaptive dark threshold
  // Relative to bright percentile (sclera/skin), lighting-invariant!
  uint16_t hist[16] = {0};
  uint32_t sum = 0, sq = 0;
  int count = w * h;
  for (int y = y0; y <= y1; y++) {
    for (int x = x0; x <= x1; x++) {
      uint8_t lv = pixelLuma(x, y);
      hist[lv >> 4]++;
      sum += lv;
      sq += (uint32_t)lv * lv;
    }
  }

  // Approximate 75th percentile (skin/sclera brightness inside eye box)
  int target75 = (count * 3) / 4;
  int acc = 0, p75 = 160;
  for (int b = 0; b < 16; b++) {
    acc += hist[b];
    if (acc >= target75) { p75 = (b << 4) + 8; break; }
  }
  int mean = (int)(sum / count);
  int var  = (int)(sq / count) - mean * mean;
  if (var < 0) var = 0;
  float std_luma = sqrtf((float)var);

  // Dark iris/pupil threshold: significantly below local bright skin/sclera
  int dark_thr = p75 - (int)max(18.0f, std_luma * 0.90f);
  if (dark_thr < 15) dark_thr = 15;

  // Measure dark pixel count AND true vertical/horizontal dark span (EAR proxy!)
  int dark_cnt = 0;
  int min_dx = w, max_dx = -1, min_dy = h, max_dy = -1;
  for (int y = y0; y <= y1; y++) {
    for (int x = x0; x <= x1; x++) {
      if ((int)pixelLuma(x, y) < dark_thr) {
        dark_cnt++;
        int rx = x - x0, ry = y - y0;
        if (rx < min_dx) min_dx = rx;
        if (rx > max_dx) max_dx = rx;
        if (ry < min_dy) min_dy = ry;
        if (ry > max_dy) max_dy = ry;
      }
    }
  }

  float dark_ratio = (float)dark_cnt / (float)count;
  float ear_proxy = 0.0f;
  if (dark_cnt >= 4 && max_dx > min_dx) {
    float v_span = (float)(max_dy - min_dy + 1);
    float h_span = (float)(max_dx - min_dx + 1);
    ear_proxy = v_span / h_span;
    if (ear_proxy > 1.2f) ear_proxy = 1.2f;
  }

  // Normalize each orthogonal signal to 0..100
  float ear_norm  = min(100.0f, ear_proxy * 110.0f);
  float dark_norm = min(100.0f, dark_ratio * 260.0f);
  float var_norm  = min(100.0f, std_luma * 2.2f);

  float total = 0.45f * ear_norm + 0.35f * dark_norm + 0.20f * var_norm;
  return {total, ear_proxy, dark_ratio, std_luma};
}

// ---------------- Calibration & Metrics ----------------
static void addCalibrationSample(float sc) {
  if (cal_count >= CALIBRATION_SAMPLES) return;
  cal_vals[cal_count++] = sc;
  if (cal_count < CALIBRATION_SAMPLES) return;

  for (int i = 1; i < CALIBRATION_SAMPLES; i++) {
    float key = cal_vals[i];
    int j = i - 1;
    while (j >= 0 && cal_vals[j] > key) { cal_vals[j + 1] = cal_vals[j]; j--; }
    cal_vals[j + 1] = key;
  }
  // Trimmed mean over [20%..90%] rejects blink dips
  int s = CALIBRATION_SAMPLES / 5;
  int e = (CALIBRATION_SAMPLES * 9) / 10;
  float acc = 0.0f;
  for (int i = s; i < e; i++) acc += cal_vals[i];
  open_baseline = acc / (float)(e - s);
  if (open_baseline < 20.0f) open_baseline = 20.0f;

  open_thr  = open_baseline * THR_RATIO;
  open_hyst = open_baseline * HYST_RATIO;
  calibrated = true;
  Serial.printf("[CAL] Done: baseline=%.1f thr=%.1f hyst=%.1f\n",
                open_baseline, open_thr, open_hyst);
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

// ---------------- Overlay Drawing ----------------
static void drawBox(int x, int y, int w, int h, uint16_t color) {
  if (x < 0) x = 0; if (y < 0) y = 0;
  if (x + w >= FRAME_W) w = FRAME_W - x - 1;
  if (y + h >= FRAME_H) h = FRAME_H - y - 1;
  if (w < 2 || h < 2) return;
  for (int i = x; i <= x + w; i++) {
    rgb565_buf[y * FRAME_W + i] = color;
    rgb565_buf[(y + h) * FRAME_W + i] = color;
  }
  for (int j = y; j <= y + h; j++) {
    rgb565_buf[j * FRAME_W + x] = color;
    rgb565_buf[j * FRAME_W + x + w] = color;
  }
}

static void drawCrosshair(int cx, int cy, uint16_t color) {
  for (int d = -3; d <= 3; d++) {
    if (cx + d >= 0 && cx + d < FRAME_W) rgb565_buf[cy * FRAME_W + cx + d] = color;
    if (cy + d >= 0 && cy + d < FRAME_H) rgb565_buf[(cy + d) * FRAME_W + cx] = color;
  }
}

// ---------------- Hardware Alert Outputs ----------------
static void updateAlertOutputs(DrowsinessLevel lvl, uint32_t now_ms) {
  if (lvl == LVL_NORMAL) {
    alert_pin_state = false;
#if ENABLE_FLASH_ALERT
    digitalWrite(ALERT_LED_PIN, LOW);
#endif
    digitalWrite(BUZZER_PIN, LOW);
    return;
  }
  uint32_t period_ms = (lvl == LVL_EMERGENCY) ? 120 : (lvl == LVL_ALARM ? 250 : 600);
  if (now_ms - last_alert_toggle_ms >= period_ms) {
    last_alert_toggle_ms = now_ms;
    alert_pin_state = !alert_pin_state;
#if ENABLE_FLASH_ALERT
    digitalWrite(ALERT_LED_PIN, alert_pin_state ? HIGH : LOW);
#endif
    digitalWrite(BUZZER_PIN, alert_pin_state ? HIGH : LOW);
  }
}

// ---------------- Fast Differential TFT Rendering ----------------
static void drawStaticUI() {
  tft.fillScreen(COL_BG);
  tft.fillRect(0, 0, DISP_W, 24, COL_PANEL);
  tft.setTextColor(COL_CYAN, COL_PANEL);
  tft.setTextSize(1);
  tft.setCursor(8, 8);
  tft.print("ESP32-CAM DROWSINESS v3.0 (YCbCr + EAR)");

  tft.drawRect(PREV_X - 1, PREV_Y - 1, FRAME_W + 2, FRAME_H + 2, COL_BORDER);
  tft.drawRect(GRAPH_X - 1, GRAPH_Y - 1, GRAPH_W + 2, GRAPH_H + 2, COL_BORDER);
  tft.fillRect(GRAPH_X, GRAPH_Y, GRAPH_W, GRAPH_H, 0x0841);

  tft.fillRoundRect(178, 29, 134, 183, 4, COL_PANEL);
  tft.drawRoundRect(178, 29, 134, 183, 4, COL_BORDER);
}

// Draw only ONE vertical column per frame -> ~100x faster than full graph redraw!
static void pushGraphSample(float score) {
  int col_x = GRAPH_X + graph_x;
  tft.drawFastVLine(col_x, GRAPH_Y, GRAPH_H, 0x0841);

  // Threshold pixel
  int ty = GRAPH_Y + GRAPH_H - 1 - (int)(open_thr * (GRAPH_H - 2) / 100.0f);
  if (ty < GRAPH_Y) ty = GRAPH_Y;
  if (ty >= GRAPH_Y + GRAPH_H) ty = GRAPH_Y + GRAPH_H - 1;
  if ((graph_x & 3) == 0) tft.drawPixel(col_x, ty, COL_WARNING);

  // Score pixel
  int sy = GRAPH_Y + GRAPH_H - 1 - (int)(score * (GRAPH_H - 2) / 100.0f);
  if (sy < GRAPH_Y) sy = GRAPH_Y;
  if (sy >= GRAPH_Y + GRAPH_H) sy = GRAPH_Y + GRAPH_H - 1;
  tft.fillRect(col_x, max(GRAPH_Y, sy - 1), 1, 2, eyes_closed ? COL_EMERG : COL_CYAN);

  // Sweep cursor
  int next_x = (graph_x + 1) % GRAPH_W;
  tft.drawFastVLine(GRAPH_X + next_x, GRAPH_Y, GRAPH_H, COL_BORDER);
  graph_x = next_x;
}

static void renderTelemetry(bool face_ok, int perclos_pct, float blink_rate) {
  uint16_t st_col = !face_ok ? COL_MUTED : (!calibrated ? COL_CYAN : levelColor(current_level));
  const char* st_txt = !face_ok ? "NOFACE" : (!calibrated ? "CALIB" : levelName(current_level));

  tft.fillRect(184, 35, 122, 22, (current_level == LVL_EMERGENCY && face_ok) ? COL_EMERG : COL_BG);
  tft.setTextSize(2);
  tft.setTextColor((current_level == LVL_EMERGENCY && face_ok) ? COL_WHITE : st_col);
  tft.setCursor(190, 39);
  tft.print(st_txt);

  tft.setTextSize(1);
  tft.setTextColor(COL_WHITE, COL_PANEL);
  tft.setCursor(186, 68);
  tft.printf("SCORE:%4.1f / %4.1f ", score_smooth, open_thr);
  tft.setCursor(186, 84);
  tft.printf("EAR  :%.2f / %.2f  ", last_ear_l, last_ear_r);
  tft.setCursor(186, 100);
  tft.printf("PERCL:%3d%%         ", perclos_pct);

  tft.fillRect(186, 112, 116, 7, COL_BG);
  int pw = (perclos_pct * 116) / 60;
  if (pw > 116) pw = 116;
  tft.fillRect(186, 112, pw, 7, perclos_pct >= PERCLOS_ALARM_PCT ? COL_EMERG :
               (perclos_pct >= PERCLOS_WARN_PCT ? COL_WARNING : COL_NORMAL));

  tft.setTextColor(COL_MUTED, COL_PANEL);
  tft.setCursor(186, 126);
  tft.printf("BLINK:%lu (%.0f/m)   ", (unsigned long)blink_count, blink_rate);
  tft.setCursor(186, 142);
  tft.printf("CLOSE:%.2fs        ", (float)closed_dur_ms / 1000.0f);
  tft.setCursor(186, 158);
  tft.printf("W/A/E:%lu/%lu/%lu   ",
             (unsigned long)warn_episodes,
             (unsigned long)alarm_episodes,
             (unsigned long)emerg_episodes);
  tft.setCursor(186, 174);
  tft.printf("FPS  :%.1f         ", current_fps);
  tft.setCursor(186, 190);
  tft.printf("HEAP :%lu KB       ", (unsigned long)(ESP.getFreeHeap() / 1024));

  tft.fillRect(0, 220, DISP_W, 20, COL_PANEL);
  tft.setCursor(8, 226);
  if (!face_ok) {
    tft.setTextColor(COL_WARNING, COL_PANEL);
    tft.print("Move face into camera view...");
  } else if (!calibrated) {
    tft.setTextColor(COL_CYAN, COL_PANEL);
    tft.printf("Calibrating %d/%d (keep eyes open)", cal_count, CALIBRATION_SAMPLES);
  } else if (current_level == LVL_EMERGENCY) {
    tft.setTextColor(COL_EMERG, COL_PANEL);
    tft.print("WAKE UP! Sustained eye closure!");
  } else {
    tft.setTextColor(COL_NORMAL, COL_PANEL);
    tft.printf("Face OK | %s | Frame #%lu",
               eyes_closed ? "EYES CLOSED" : "EYES OPEN",
               (unsigned long)frame_counter);
  }
}

// ---------------- Camera Init ----------------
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
  config.frame_size   = FRAMESIZE_QQVGA;
  config.jpeg_quality = psramFound() ? 12 : 20;
  config.fb_count     = 1;
  config.fb_location  = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[ERR] esp_camera_init failed: 0x%x\n", err);
    return false;
  }
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\n=== ESP32-CAM Drowsiness v3.0 (YCbCr Face + Eye-Aperture EAR) ===");
  Serial.printf("Free heap (boot): %lu B | PSRAM: %lu B\n",
                (unsigned long)ESP.getFreeHeap(),
                (unsigned long)ESP.getFreePsram());

  pinMode(ALERT_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(ALERT_LED_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);
  memset(perclos_ring, 0, sizeof(perclos_ring));

  cam_ready = initCamera();
  if (cam_ready) {
    if (psramFound()) rgb565_buf = (uint16_t*)ps_malloc(NUM_PIXELS * sizeof(uint16_t));
    if (!rgb565_buf)  rgb565_buf = (uint16_t*)malloc(NUM_PIXELS * sizeof(uint16_t));
    if (!rgb565_buf) {
      Serial.println("[ERR] rgb565_buf alloc failed");
      cam_ready = false;
    } else {
      Serial.printf("[OK] Ready | free_heap=%lu B\n", (unsigned long)ESP.getFreeHeap());
    }
  }

  tftSPI.begin(TFT_SCK, -1, TFT_MOSI, TFT_CS);
  tft.begin(40000000);
  tft.setRotation(1);
  drawStaticUI();

  if (!cam_ready) {
    tft.setTextColor(COL_EMERG, COL_BG);
    tft.setCursor(16, 80);
    tft.print("CAMERA INIT FAILED");
  }

  fps_timer_ms = millis();
  last_hud_ms = millis();
  last_serial_ms = millis();
}

void loop() {
  if (!cam_ready || !rgb565_buf) {
    delay(500);
    return;
  }

  uint32_t now_ms = millis();
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { delay(5); return; }

  bool ok = jpg2rgb565(fb->buf, fb->len, (uint8_t*)rgb565_buf, JPG_SCALE_NONE);
  esp_camera_fb_return(fb);
  if (!ok) { delay(5); return; }

  frame_counter++;
  fps_frames++;
  if (now_ms - fps_timer_ms >= 1000) {
    current_fps = (float)fps_frames * 1000.0f / (float)(now_ms - fps_timer_ms);
    fps_frames = 0;
    fps_timer_ms = now_ms;
  }

  FaceBox face = detectFace();
  int perclos_pct = 0;
  float blink_rate = computeBlinkRate(now_ms);
  EyePoint le = {sm_lx, sm_ly, 22, 16};
  EyePoint re = {sm_rx, sm_ry, 22, 16};

  if (face.valid) {
    // Anatomical eye search zones inside tracked face bounding box
    int ey_top = face.y + (face.h * 26) / 100;
    int ey_h   = (face.h * 26) / 100;
    int lx_s   = face.x + (face.w * 12) / 100;
    int rx_s   = face.x + (face.w * 52) / 100;
    int half_w = (face.w * 36) / 100;

    le = locateEyeCenter(lx_s, ey_top, half_w, ey_h, sm_lx, sm_ly);
    re = locateEyeCenter(rx_s, ey_top, half_w, ey_h, sm_rx, sm_ry);
    sm_lx = le.cx; sm_ly = le.cy;
    sm_rx = re.cx; sm_ry = re.cy;

    EyeScore sl = scoreEye(le);
    EyeScore sr = scoreEye(re);
    last_ear_l = sl.ear_proxy;
    last_ear_r = sr.ear_proxy;

    // Bilateral fusion: resists single-eye shadow while catching symmetric closure
    float avg_s = 0.5f * (sl.total + sr.total);
    float min_s = min(sl.total, sr.total);
    float raw_score = 0.60f * avg_s + 0.40f * min_s;

    if (score_smooth <= 0.1f) score_smooth = raw_score;
    else score_smooth = 0.55f * raw_score + 0.45f * score_smooth;

    pushGraphSample(score_smooth);

    if (!calibrated) {
      addCalibrationSample(raw_score);
      current_level = LVL_NORMAL;
    } else {
      if (!eyes_closed) {
        if (raw_score < open_thr) {
          eyes_closed = true;
          closed_since_ms = now_ms;
          closed_dur_ms = 0;
          closed_frames = 1;
        }
      } else {
        if (raw_score > open_thr + open_hyst) {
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

    // Draw tracked face box + tight pupil crosshairs & eye ROIs
    drawBox(face.x, face.y, face.w, face.h, COL_FACE);
    uint16_t ec = eyes_closed ? COL_EMERG : COL_CYAN;
    drawBox(le.cx - le.rw / 2, le.cy - le.rh / 2, le.rw, le.rh, ec);
    drawBox(re.cx - re.rw / 2, re.cy - re.rh / 2, re.rw, re.rh, ec);
    drawCrosshair(le.cx, le.cy, COL_WARNING);
    drawCrosshair(re.cx, re.cy, COL_WARNING);
  } else {
    current_level = LVL_NORMAL;
    eyes_closed = false;
    closed_dur_ms = 0;
    closed_frames = 0;
  }

  updateAlertOutputs(current_level, now_ms);

  // Blit camera preview every frame
  tft.drawRGBBitmap(PREV_X, PREV_Y, rgb565_buf, FRAME_W, FRAME_H);

  // Throttle text telemetry panel updates (4 Hz) to maximize FPS
  if (now_ms - last_hud_ms >= 250) {
    last_hud_ms = now_ms;
    renderTelemetry(face.valid, perclos_pct, blink_rate);
  }

  // Serial telemetry (2 Hz)
  if (now_ms - last_serial_ms >= 500) {
    last_serial_ms = now_ms;
    Serial.printf(
      "[V3] f=%lu face=%d(%d,%d,%dx%d) cal=%d st=%s sc=%.1f thr=%.1f earL=%.2f earR=%.2f percl=%d%% blk=%lu cl=%.2fs fps=%.1f\n",
      (unsigned long)frame_counter,
      face.valid ? 1 : 0, face.x, face.y, face.w, face.h,
      calibrated ? 1 : 0,
      levelName(current_level),
      score_smooth, open_thr,
      last_ear_l, last_ear_r,
      perclos_pct,
      (unsigned long)blink_count,
      (float)closed_dur_ms / 1000.0f,
      current_fps
    );
  }
}
