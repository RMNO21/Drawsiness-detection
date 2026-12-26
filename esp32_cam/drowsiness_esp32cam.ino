/*
 * Driver Drowsiness Detection System — ESP32-CAM v4.0
 * (Open-Eye Reference Lock + Fixed-Threshold Pupil/Sclera Ratio)
 *
 * Why v4.0 fixes closed-eye detection completely vs v3.0:
 *   - BUG FIXED #1 (Self-defeating adaptive threshold):
 *     v3.0 recomputed `dark_thr` from the CLOSED eyelid's own `std_luma`,
 *     so closing your eyes shrunk `std_luma` and still counted lash shadows
 *     as "open pupil pixels". v4.0 locks `fixed_pupil_thr`, `ref_range`,
 *     and `ref_dark_frac` during OPEN-eye calibration and compares every
 *     subsequent frame directly against that frozen open-eye reference!
 *   - BUG FIXED #2 (Eyebrow jumping when eyes close):
 *     When eyes close, dark pupils vanish. v3.0 re-ran `locateEyeCenter()`
 *     every frame and jumped UP onto eyebrows. v4.0 FREEZES eye anchors
 *     whenever eyes are below 88% of open baseline!
 *   - BUG FIXED #3 (Low-FPS blink/ratio calibration):
 *     Displays live `OPEN RATIO %` relative to calibrated open eyes
 *     (100% = open, drops sharply below 78% when eyelids close), with
 *     clean hysteresis (reopen > 86%) and FPS-aware blink gating.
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

#define TFT_CS            15
#define TFT_DC            14
#define TFT_RST            2
#define TFT_MOSI          13
#define TFT_SCK           12

#define ALERT_LED_PIN      4
#define BUZZER_PIN        16
#define ENABLE_FLASH_ALERT 1

// ---------------- Constants ----------------
static const int FRAME_W = 160;
static const int FRAME_H = 120;
static const int NUM_PIXELS = FRAME_W * FRAME_H;

static const int      MIN_SKIN_PIXELS      = 90;
static const int      CALIBRATION_SAMPLES  = 12;     // Fast open-eye baseline lock

// Intuitive % thresholds relative to YOUR calibrated open eyes (100% = open)
static const float    CLOSED_THR_PCT       = 78.0f;  // Below 78% -> CLOSED
static const float    REOPEN_THR_PCT       = 86.0f;  // Above 86% -> OPEN (hysteresis)
static const float    TRACK_UNLOCK_PCT     = 88.0f;  // Only drift eye box when clearly open

static const uint32_t BLINK_MIN_MS         = 60;
static const uint32_t BLINK_MAX_MS         = 900;
static const uint32_t WARN_CLOSED_MS       = 800;
static const uint32_t ALARM_CLOSED_MS      = 1500;
static const uint32_t EMERG_CLOSED_MS      = 2500;
static const int      PERCLOS_WIN_SAMPLES  = 120;
static const int      PERCLOS_MIN_SAMPLES  = 16;
static const int      PERCLOS_WARN_PCT     = 15;
static const int      PERCLOS_ALARM_PCT    = 25;

// TFT layout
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

struct EyeRef {
  int   cx, cy;           // Anchored pupil center
  int   rw, rh;           // Tight inner eye box size
  float fixed_pupil_thr;  // Frozen open-eye dark threshold (NEVER shifts on closure!)
  float ref_dark_frac;    // Open-eye dark pixel fraction
  float ref_range;        // Open-eye dynamic range (p90 - p10)
  float ref_contrast;     // Open-eye cheek-minus-pupil darkness drop
};

struct EyeRaw {
  float dark_frac;        // Fraction below fixed_pupil_thr
  float range;            // p90 - p10
  float darkness;         // cheek_luma - p10
  float p10;
  float p90;
};

// ---------------- Static State (< 2 KB DRAM) ----------------
static SPIClass tftSPI(VSPI);
static Adafruit_ILI9341 tft = Adafruit_ILI9341(&tftSPI, TFT_DC, TFT_CS, TFT_RST);
static uint16_t* rgb565_buf = nullptr;

static bool  face_locked = false;
static float sm_fx = 36, sm_fy = 16, sm_fw = 88, sm_fh = 92;
static uint8_t skin_col[80];
static uint8_t skin_row[60];

static EyeRef eyeL = {58, 48, 18, 12, 60.0f, 0.30f, 60.0f, 40.0f};
static EyeRef eyeR = {102, 48, 18, 12, 60.0f, 0.30f, 60.0f, 40.0f};

// Calibration accumulators
static bool  cam_ready = false;
static bool  calibrated = false;
static int   cal_count = 0;
static float cal_l_rg = 0, cal_l_dk = 0, cal_l_p10 = 0, cal_l_p90 = 0;
static float cal_r_rg = 0, cal_r_dk = 0, cal_r_p10 = 0, cal_r_p90 = 0;
static float cal_cheek = 0;

// Live ratios (0..140%, 100% = open eyes)
static float ratio_l_pct = 100.0f;
static float ratio_r_pct = 100.0f;
static float ratio_pct   = 100.0f;
static float ratio_smooth = 100.0f;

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

static int      graph_x = 0;
static uint32_t last_hud_ms = 0;
static uint32_t last_serial_ms = 0;
static uint32_t frame_counter = 0;
static uint32_t fps_frames = 0;
static uint32_t fps_timer_ms = 0;
static float    current_fps = 2.0f;
static uint32_t last_alert_toggle_ms = 0;
static bool     alert_pin_state = false;

// ---------------- Pixel Helpers ----------------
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
  int y = (77 * r + 150 * g + 29 * b) >> 8;
  if (y < 45 || y > 240) return false;
  int cb = 128 + ((-43 * r - 85 * g + 128 * b) >> 8);
  int cr = 128 + ((128 * r - 107 * g - 21 * b) >> 8);
  // Tighter Cr reduces warm-wall leakage while covering natural skin tones
  return (cb >= 77 && cb <= 127 && cr >= 135 && cr <= 173);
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

// ---------------- Stage 1: YCbCr Face Box ----------------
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
  if (total_skin < MIN_SKIN_PIXELS) return fb;

  int max_c = 0, max_r = 0;
  for (int gx = 0; gx < 80; gx++) if (skin_col[gx] > max_c) max_c = skin_col[gx];
  for (int gy = 0; gy < 60; gy++) if (skin_row[gy] > max_r) max_r = skin_row[gy];

  int c_thr = max(4, (max_c * 35) / 100);
  int r_thr = max(4, (max_r * 35) / 100);

  int best_cs = 0, best_ce = 0, cur_s = -1;
  for (int gx = 0; gx < 80; gx++) {
    if (skin_col[gx] >= c_thr) {
      if (cur_s < 0) cur_s = gx;
      if (gx - cur_s > best_ce - best_cs) { best_cs = cur_s; best_ce = gx; }
    } else cur_s = -1;
  }
  int best_rs = 0, best_re = 0;
  cur_s = -1;
  for (int gy = 0; gy < 60; gy++) {
    if (skin_row[gy] >= r_thr) {
      if (cur_s < 0) cur_s = gy;
      if (gy - cur_s > best_re - best_rs) { best_rs = cur_s; best_re = gy; }
    } else cur_s = -1;
  }

  int x = best_cs * 2, y = best_rs * 2;
  int w = (best_ce - best_cs + 1) * 2;
  int h = (best_re - best_rs + 1) * 2;
  if (w < 34 || h < 40) return fb;
  int max_h = (w * 150) / 100;
  if (h > max_h) h = max_h;

  if (!face_locked) {
    sm_fx = x; sm_fy = y; sm_fw = w; sm_fh = h;
    face_locked = true;
  } else {
    sm_fx = 0.72f * sm_fx + 0.28f * x;
    sm_fy = 0.72f * sm_fy + 0.28f * y;
    sm_fw = 0.78f * sm_fw + 0.22f * w;
    sm_fh = 0.78f * sm_fh + 0.22f * h;
  }

  fb = {true, (int)sm_fx, (int)sm_fy, (int)sm_fw, (int)sm_fh};
  return fb;
}

// ---------------- Stage 2: Pupil Center Finder (Only Runs When Open!) ----------------
static void locateEyeCenter(const FaceBox &face, bool is_left, EyeRef &ref) {
  int sy = face.y + (face.h * 28) / 100;
  int sh = (face.h * 24) / 100;
  int sx = face.x + (is_left ? (face.w * 14) / 100 : (face.w * 52) / 100);
  int sw = (face.w * 34) / 100;

  int x0 = max(5, sx + 2), x1 = min(FRAME_W - 6, sx + sw - 2);
  int y0 = max(5, sy + 2), y1 = min(FRAME_H - 6, sy + sh - 2);

  int best_x = ref.cx, best_y = ref.cy;
  float best_sc = -1e9f;

  for (int y = y0; y <= y1; y += 2) {
    for (int x = x0; x <= x1; x += 2) {
      int core = (pixelLuma(x, y) * 2 + pixelLuma(x - 1, y) + pixelLuma(x + 1, y) +
                  pixelLuma(x, y - 1) + pixelLuma(x, y + 1)) / 6;
      int flank = (pixelLuma(x - 5, y) + pixelLuma(x + 5, y)) / 2;
      int below = pixelLuma(x, y + 6);
      int top_pen = (y - y0 < 3) ? 12 : 0;
      float sc = (float)(flank - core) * 1.4f + (float)(below - core) * 0.8f - (float)top_pen;
      if (sc > best_sc) { best_sc = sc; best_x = x; best_y = y; }
    }
  }

  // Smooth slowly during open-eye calibration/tracking
  ref.cx = (ref.cx * 2 + best_x) / 3;
  ref.cy = (ref.cy * 2 + best_y) / 3;
  ref.rw = max(14, min(26, (sw * 52) / 100));
  ref.rh = max(10, min(16, (sh * 58) / 100));
}

// Reference skin luminance sampled cleanly from cheek/nose bridge below eyes
static float sampleCheekLuma(const FaceBox &face) {
  int cy = min(FRAME_H - 5, face.y + (face.h * 60) / 100);
  int cx = max(8, min(FRAME_W - 9, face.x + face.w / 2));
  uint32_t sum = 0;
  int n = 0;
  for (int y = cy - 4; y <= cy + 4; y += 2) {
    for (int x = cx - 10; x <= cx + 10; x += 2) {
      sum += pixelLuma(x, y);
      n++;
    }
  }
  return n > 0 ? (float)sum / (float)n : 140.0f;
}

// ---------------- Stage 3: Fixed-Reference Eye Measurement ----------------
static EyeRaw measureEye(const EyeRef &ref, float cheek_luma, float dark_thr_override) {
  int x0 = max(0, ref.cx - ref.rw / 2);
  int y0 = max(0, ref.cy - ref.rh / 2);
  int x1 = min(FRAME_W - 1, x0 + ref.rw - 1);
  int y1 = min(FRAME_H - 1, y0 + ref.rh - 1);

  uint16_t hist[32] = {0};
  int count = 0;
  int dark_cnt = 0;

  for (int y = y0; y <= y1; y++) {
    for (int x = x0; x <= x1; x++) {
      uint8_t lv = pixelLuma(x, y);
      hist[lv >> 3]++;
      count++;
      if ((float)lv < dark_thr_override) dark_cnt++;
    }
  }

  if (count < 16) return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  int t10 = count / 10;
  int t90 = (count * 9) / 10;
  int acc = 0;
  float p10 = 0.0f, p90 = 255.0f;
  bool got10 = false, got90 = false;
  for (int b = 0; b < 32; b++) {
    acc += hist[b];
    if (!got10 && acc >= t10) { p10 = (float)(b * 8 + 4); got10 = true; }
    if (!got90 && acc >= t90) { p90 = (float)(b * 8 + 4); got90 = true; break; }
  }

  float range = max(0.0f, p90 - p10);
  float darkness = max(0.0f, cheek_luma - p10);
  float dark_frac = (float)dark_cnt / (float)count;
  return {dark_frac, range, darkness, p10, p90};
}

// Compute % openness relative to frozen open-eye reference (100% = open!)
static float computeOpenRatioPct(const EyeRef &ref, const EyeRaw &raw) {
  float r_dark  = raw.dark_frac / max(0.06f, ref.ref_dark_frac);
  float r_range = raw.range     / max(18.0f, ref.ref_range);
  float r_drop  = raw.darkness  / max(16.0f, ref.ref_contrast);

  // Clamp each sub-ratio so highlights don't mask a closed eye
  r_dark  = min(1.25f, max(0.0f, r_dark));
  r_range = min(1.25f, max(0.0f, r_range));
  r_drop  = min(1.25f, max(0.0f, r_drop));

  // Fixed-threshold dark pupil fraction carries highest weight (collapses on closure!)
  float fused = 0.50f * r_dark + 0.30f * r_range + 0.20f * r_drop;
  return fused * 100.0f;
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
  return (float)(valid - 1) * 60.0f / max(1.0f, span_s);
}

// ---------------- Drawing & Alerts ----------------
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
  for (int d = -2; d <= 2; d++) {
    if (cx + d >= 0 && cx + d < FRAME_W) rgb565_buf[cy * FRAME_W + cx + d] = color;
    if (cy + d >= 0 && cy + d < FRAME_H) rgb565_buf[(cy + d) * FRAME_W + cx] = color;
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

static void drawStaticUI() {
  tft.fillScreen(COL_BG);
  tft.fillRect(0, 0, DISP_W, 24, COL_PANEL);
  tft.setTextColor(COL_CYAN, COL_PANEL);
  tft.setTextSize(1);
  tft.setCursor(8, 8);
  tft.print("ESP32-CAM DROWSINESS v4.0 (REF LOCK)");

  tft.drawRect(PREV_X - 1, PREV_Y - 1, FRAME_W + 2, FRAME_H + 2, COL_BORDER);
  tft.drawRect(GRAPH_X - 1, GRAPH_Y - 1, GRAPH_W + 2, GRAPH_H + 2, COL_BORDER);
  tft.fillRect(GRAPH_X, GRAPH_Y, GRAPH_W, GRAPH_H, 0x0841);

  tft.fillRoundRect(178, 29, 134, 183, 4, COL_PANEL);
  tft.drawRoundRect(178, 29, 134, 183, 4, COL_BORDER);
}

static void pushGraphSample(float pct) {
  int col_x = GRAPH_X + graph_x;
  tft.drawFastVLine(col_x, GRAPH_Y, GRAPH_H, 0x0841);

  // Map 0..130% vertically
  int ty = GRAPH_Y + GRAPH_H - 1 - (int)((CLOSED_THR_PCT / 130.0f) * (GRAPH_H - 2));
  if ((graph_x & 3) == 0) tft.drawPixel(col_x, max(GRAPH_Y, min(GRAPH_Y + GRAPH_H - 1, ty)), COL_WARNING);

  int sy = GRAPH_Y + GRAPH_H - 1 - (int)((min(130.0f, max(0.0f, pct)) / 130.0f) * (GRAPH_H - 2));
  sy = max(GRAPH_Y, min(GRAPH_Y + GRAPH_H - 1, sy));
  tft.fillRect(col_x, max(GRAPH_Y, sy - 1), 1, 2, eyes_closed ? COL_EMERG : COL_CYAN);

  int next_x = (graph_x + 1) % GRAPH_W;
  tft.drawFastVLine(GRAPH_X + next_x, GRAPH_Y, GRAPH_H, COL_BORDER);
  graph_x = next_x;
}

static void renderTelemetry(bool face_ok, int perclos_pct, float blink_rate) {
  uint16_t st_col = !face_ok ? COL_MUTED : (!calibrated ? COL_CYAN : levelColor(current_level));
  const char* st_txt = !face_ok ? "NOFACE" : (!calibrated ? "CALIB" : (eyes_closed && current_level == LVL_NORMAL ? "CLOSED" : levelName(current_level)));

  tft.fillRect(184, 35, 122, 22, (current_level == LVL_EMERGENCY && face_ok) ? COL_EMERG : COL_BG);
  tft.setTextSize(2);
  tft.setTextColor((current_level == LVL_EMERGENCY && face_ok) ? COL_WHITE : st_col);
  tft.setCursor(190, 39);
  tft.print(st_txt);

  tft.setTextSize(1);
  tft.setTextColor(eyes_closed ? COL_EMERG : COL_WHITE, COL_PANEL);
  tft.setCursor(186, 68);
  tft.printf("OPEN :%4.0f%% (t%2.0f%%)", ratio_smooth, CLOSED_THR_PCT);
  tft.setTextColor(COL_WHITE, COL_PANEL);
  tft.setCursor(186, 84);
  tft.printf("L / R:%4.0f%%/%4.0f%%", ratio_l_pct, ratio_r_pct);
  tft.setCursor(186, 100);
  tft.printf("PERCL:%3d%%         ", perclos_pct);

  tft.fillRect(186, 112, 116, 7, COL_BG);
  int pw = min(116, (perclos_pct * 116) / 60);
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
    tft.printf("Calibrating %d/%d — keep eyes OPEN", cal_count, CALIBRATION_SAMPLES);
  } else if (current_level == LVL_EMERGENCY) {
    tft.setTextColor(COL_EMERG, COL_PANEL);
    tft.print("WAKE UP! Sustained eye closure!");
  } else if (eyes_closed) {
    tft.setTextColor(COL_EMERG, COL_PANEL);
    tft.printf("EYES CLOSED (%.0f%%) | %.2fs", ratio_smooth, (float)closed_dur_ms / 1000.0f);
  } else {
    tft.setTextColor(COL_NORMAL, COL_PANEL);
    tft.printf("EYES OPEN (%.0f%%) | #%lu", ratio_smooth, (unsigned long)frame_counter);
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
  Serial.println("\n=== ESP32-CAM Drowsiness v4.0 (Open-Eye Reference Lock) ===");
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
  if (!cam_ready || !rgb565_buf) { delay(500); return; }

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

  if (face.valid) {
    float cheek_luma = sampleCheekLuma(face);

    if (!calibrated) {
      // During calibration, locate open eyes and accumulate fixed reference stats
      locateEyeCenter(face, true, eyeL);
      locateEyeCenter(face, false, eyeR);

      // Compute midpoint threshold from cheek luma & open eye p10
      EyeRaw rl = measureEye(eyeL, cheek_luma, cheek_luma * 0.72f);
      EyeRaw rr = measureEye(eyeR, cheek_luma, cheek_luma * 0.72f);

      cal_l_p10 += rl.p10; cal_l_p90 += rl.p90; cal_l_rg += rl.range; cal_l_dk += rl.darkness;
      cal_r_p10 += rr.p10; cal_r_p90 += rr.p90; cal_r_rg += rr.range; cal_r_dk += rr.darkness;
      cal_cheek += cheek_luma;
      cal_count++;

      if (cal_count >= CALIBRATION_SAMPLES) {
        float n = (float)cal_count;
        float avg_cheek = cal_cheek / n;

        // Lock FIXED pupil threshold halfway between pupil dark (p10) and skin/sclera (p90)
        float lp10 = cal_l_p10 / n, lp90 = cal_l_p90 / n;
        float rp10 = cal_r_p10 / n, rp90 = cal_r_p90 / n;
        eyeL.fixed_pupil_thr = lp10 + (lp90 - lp10) * 0.42f;
        eyeR.fixed_pupil_thr = rp10 + (rp90 - rp10) * 0.42f;

        // Measure dark fraction cleanly with the newly locked fixed threshold
        EyeRaw rl2 = measureEye(eyeL, avg_cheek, eyeL.fixed_pupil_thr);
        EyeRaw rr2 = measureEye(eyeR, avg_cheek, eyeR.fixed_pupil_thr);

        eyeL.ref_dark_frac = max(0.08f, rl2.dark_frac);
        eyeL.ref_range     = max(20.0f, cal_l_rg / n);
        eyeL.ref_contrast  = max(18.0f, cal_l_dk / n);

        eyeR.ref_dark_frac = max(0.08f, rr2.dark_frac);
        eyeR.ref_range     = max(20.0f, cal_r_rg / n);
        eyeR.ref_contrast  = max(18.0f, cal_r_dk / n);

        calibrated = true;
        Serial.printf(
          "[CAL] LOCKED! L(thr=%.0f df=%.2f rg=%.0f) R(thr=%.0f df=%.2f rg=%.0f)\n",
          eyeL.fixed_pupil_thr, eyeL.ref_dark_frac, eyeL.ref_range,
          eyeR.fixed_pupil_thr, eyeR.ref_dark_frac, eyeR.ref_range
        );
      }
      pushGraphSample(100.0f);
    } else {
      // ONLY allow eye anchors to drift slowly when eyes are clearly OPEN
      if (!eyes_closed && ratio_smooth >= TRACK_UNLOCK_PCT) {
        locateEyeCenter(face, true, eyeL);
        locateEyeCenter(face, false, eyeR);
      }

      // Measure against FROZEN open-eye references (never adapts to closed eyelids!)
      EyeRaw rl = measureEye(eyeL, cheek_luma, eyeL.fixed_pupil_thr);
      EyeRaw rr = measureEye(eyeR, cheek_luma, eyeR.fixed_pupil_thr);
      ratio_l_pct = computeOpenRatioPct(eyeL, rl);
      ratio_r_pct = computeOpenRatioPct(eyeR, rr);

      // Bilateral fusion weighted toward the lower eye so genuine closure drops sharply
      float avg_r = 0.5f * (ratio_l_pct + ratio_r_pct);
      float min_r = min(ratio_l_pct, ratio_r_pct);
      ratio_pct = 0.55f * avg_r + 0.45f * min_r;

      // Snappy response: 70% new frame so closing eyes triggers immediately!
      ratio_smooth = 0.70f * ratio_pct + 0.30f * ratio_smooth;
      pushGraphSample(ratio_smooth);

      // Hysteresis state machine
      int min_blink_frames = (current_fps < 6.0f) ? 1 : 2;
      if (!eyes_closed) {
        if (ratio_smooth < CLOSED_THR_PCT) {
          eyes_closed = true;
          closed_since_ms = now_ms;
          closed_dur_ms = 0;
          closed_frames = 1;
        }
      } else {
        if (ratio_smooth > REOPEN_THR_PCT) {
          uint32_t dur = now_ms - closed_since_ms;
          if (closed_frames >= min_blink_frames && dur >= BLINK_MIN_MS && dur <= BLINK_MAX_MS) {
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

    drawBox(face.x, face.y, face.w, face.h, COL_FACE);
    uint16_t ec = eyes_closed ? COL_EMERG : COL_CYAN;
    drawBox(eyeL.cx - eyeL.rw / 2, eyeL.cy - eyeL.rh / 2, eyeL.rw, eyeL.rh, ec);
    drawBox(eyeR.cx - eyeR.rw / 2, eyeR.cy - eyeR.rh / 2, eyeR.rw, eyeR.rh, ec);
    drawCrosshair(eyeL.cx, eyeL.cy, COL_WARNING);
    drawCrosshair(eyeR.cx, eyeR.cy, COL_WARNING);
  } else {
    current_level = LVL_NORMAL;
    eyes_closed = false;
    closed_dur_ms = 0;
    closed_frames = 0;
  }

  updateAlertOutputs(current_level, now_ms);
  tft.drawRGBBitmap(PREV_X, PREV_Y, rgb565_buf, FRAME_W, FRAME_H);

  if (now_ms - last_hud_ms >= 200) {
    last_hud_ms = now_ms;
    renderTelemetry(face.valid, perclos_pct, blink_rate);
  }

  if (now_ms - last_serial_ms >= 500) {
    last_serial_ms = now_ms;
    Serial.printf(
      "[V4] f=%lu cal=%d st=%s open=%.0f%% (L%.0f/R%.0f) closed=%d dur=%.2fs percl=%d%% blk=%lu fps=%.1f\n",
      (unsigned long)frame_counter,
      calibrated ? 1 : 0,
      levelName(current_level),
      ratio_smooth, ratio_l_pct, ratio_r_pct,
      eyes_closed ? 1 : 0,
      (float)closed_dur_ms / 1000.0f,
      perclos_pct,
      (unsigned long)blink_count,
      current_fps
    );
  }
}
