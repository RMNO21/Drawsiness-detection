/*
 * Driver Drowsiness & Gaze Monitor — ESP32-CAM v6.0
 * (Integral-Image Haar Eye-Pair + Sclera White-of-Eye & Gaze-Off-Road Engine)
 *
 * ZERO YCbCr skin-color dependency! Immune to warm walls, curtains, and hue shifts.
 *
 * Genuine 3-Stage Embedded Computer Vision Pipeline:
 *   1. Anti-Aliased 80x60 Luma + O(1) Integral Image (19.7 KB allocated once):
 *      2x2 box-averaged luminance kills OV2640 JPEG blocking noise.
 *   2. Multi-Scale Haar-Like Eye-Pair Detector:
 *      Finds the unique horizontal [Bright Sclera] - [Dark Iris] - [Bright Sclera]
 *      pair with cheek support below, low-saturation sclera weighting, bilateral
 *      symmetry, and gentle center prior — ignores walls, curtains, and eyebrows!
 *   3. Sclera (White-of-Eye) + Iris Triplet + Gaze-Direction Tracker:
 *      - Tracks white-of-eye (low-saturation bright) pixels on BOTH sides of
 *        each iris and HIGHLIGHTS detected sclera pixels in green/cyan on TFT!
 *      - Computes fused OPEN% relative to quality-gated open-eye baseline
 *        (locks anchors when eyes begin closing so boxes never jump to eyebrows!).
 *      - Tracks horizontal gaze balance (L vs R sclera asymmetry) to detect
 *        EYES OFF ROAD / distraction even when eyelids are open!
 *
 * Hardware: AI-Thinker ESP32-CAM (OV2640) + ILI9341 320x240 SPI TFT
 *           Works even with PSRAM = 0 B (Velxio simulator & bare ESP32-CAM)
 * Serial commands (115200): 'r' recal | '+'/'-' sensitivity | 's' sclera overlay
 */

#include <Arduino.h>
#include <SPI.h>
#include "esp_camera.h"
#include "img_converters.h"
#include <Adafruit_GFX.h>
#include <Adafruit_ILI9341.h>

// ---------------- AI-Thinker ESP32-CAM Pinout ----------------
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

// ---------------- Geometry & Grid ----------------
static const int FRAME_W = 160;
static const int FRAME_H = 120;
static const int NUM_PIXELS = FRAME_W * FRAME_H;

// 2x2 downsampled anti-aliased grid for fast O(1) Haar integral image
static const int GW = 80;
static const int GH = 60;
static const int IW = GW + 1;
static const int IH = GH + 1;

// ---------------- Tuning Parameters ----------------
static const int      CAL_TARGET_SAMPLES   = 16;
static const float    CAL_MIN_PAIR_SCORE   = 36.0f;  // Reject empty chairs/walls (real eyes ~53-59!)
static const float    CAL_MIN_TRIPLET      = 12.0f;  // Both eyes must show real dark-iris contrast
static const float    RECAL_MOVE_PX        = 18.0f;  // New face/position displacement trigger
static const uint32_t RECAL_MOVE_HOLD_MS   = 2200;   // Sustained move -> auto-recal immediately
static const uint32_t WARN_CLOSED_MS       = 800;
static const uint32_t ALARM_CLOSED_MS      = 1500;
static const uint32_t EMERG_CLOSED_MS      = 2500;
static const uint32_t GAZE_OFFROAD_MS      = 1200;
static const float    GAZE_BIAS_THR        = 0.48f;
static const uint32_t BLINK_MIN_MS         = 60;
static const uint32_t BLINK_MAX_MS         = 950;
static const int      PERCLOS_WIN_SAMPLES  = 100;
static const int      PERCLOS_MIN_SAMPLES  = 16;
static const int      PERCLOS_WARN_PCT     = 15;
static const int      PERCLOS_ALARM_PCT    = 25;
static const uint32_t RECAL_LOST_MS        = 3500;

static float          closed_thr_pct       = 74.0f;
static const float    HYST_GAP_PCT         = 10.0f;
static bool           show_sclera_overlay  = true;

// TFT layout (320x240 landscape)
static const int DISP_W  = 320;
static const int PREV_X  = 8;
static const int PREV_Y  = 30;
static const int GAZE_X  = 8;
static const int GAZE_Y  = 155;
static const int GAZE_W  = 160;
static const int GAZE_H  = 10;
static const int GRAPH_X = 8;
static const int GRAPH_Y = 170;
static const int GRAPH_W = 160;
static const int GRAPH_H = 42;

// RGB565 Colors
static const uint16_t COL_BG      = 0x0861;
static const uint16_t COL_PANEL   = 0x18E4;
static const uint16_t COL_BORDER  = 0x31A7;
static const uint16_t COL_NORMAL  = 0x2E6D;
static const uint16_t COL_WARNING = 0xFFE0;
static const uint16_t COL_ALARM   = 0xFD20;
static const uint16_t COL_EMERG   = 0xF800;
static const uint16_t COL_CYAN    = 0x06FF;
static const uint16_t COL_SCLERA  = 0x07E0; // Bright green overlay for sclera pixels
static const uint16_t COL_WHITE   = 0xFFFF;
static const uint16_t COL_MUTED   = 0x9CD3;

enum DriverState : uint8_t {
  ST_NORMAL   = 0,
  ST_OFFROAD  = 1,
  ST_WARNING  = 2,
  ST_ALARM    = 3,
  ST_EMERG    = 4
};

struct EyePair {
  bool  valid;
  int   lx, rx, y;   // In full 160x120 coordinates
  int   ew, eh;      // Eye box width/height in 160x120
  float score;
};

struct EyeMeasure {
  float triplet;     // (scleraL + scleraR)/2 - iris_dark
  float sclera_l;    // Left white-of-eye density (0..100)
  float sclera_r;    // Right white-of-eye density (0..100)
  float sclera_sum;  // Total white-of-eye score
  float gaze;        // -1 (left) .. 0 (road) .. +1 (right)
  float iris_luma;
  float sclera_luma;
};

// ---------------- Allocated Once After Camera Init ----------------
static SPIClass tftSPI(VSPI);
static Adafruit_ILI9341 tft = Adafruit_ILI9341(&tftSPI, TFT_DC, TFT_CS, TFT_RST);
static uint16_t* rgb565_buf = nullptr;
static uint32_t* integral_y = nullptr;   // 81*61*4 = 19.7 KB (O(1) box sums!)

// Locked eye-pair anchor (in 160x120)
static bool  pair_locked = false;
static float sm_lx = 56, sm_rx = 104, sm_ey = 50;
static int   sm_ew = 26, sm_eh = 16;

// Calibration state
static bool  cam_ready = false;
static bool  calibrated = false;
static int   cal_count = 0;
static int   cal_rej = 0;
static uint32_t recal_count = 0;

static float cal_trip_l[CAL_TARGET_SAMPLES], cal_trip_r[CAL_TARGET_SAMPLES];
static float cal_scl_l[CAL_TARGET_SAMPLES],  cal_scl_r[CAL_TARGET_SAMPLES];
static float cal_mid_luma[CAL_TARGET_SAMPLES];

static float ref_trip_l = 22.0f, ref_trip_r = 22.0f;
static float ref_scl_l  = 25.0f, ref_scl_r  = 25.0f;
static float ref_mid_luma = 120.0f;

// Live metrics
static float open_l_pct = 100.0f, open_r_pct = 100.0f;
static float open_smooth = 100.0f;
static float sclera_total_pct = 100.0f;
static float gaze_smooth = 0.0f;

static bool     eyes_closed = false;
static uint32_t closed_since_ms = 0, closed_dur_ms = 0;
static int      closed_frames = 0;
static uint32_t offroad_since_ms = 0, offroad_dur_ms = 0;
static uint32_t lost_since_ms = 0;
static uint32_t moved_since_ms = 0;
static uint32_t cal_lost_since_ms = 0;
static float    cal_anchor_lx = 0, cal_anchor_y = 0;

static uint32_t blink_count = 0, blink_ts_ring[32];
static int      blink_ts_idx = 0, blink_ts_count = 0;
static uint8_t  perclos_ring[PERCLOS_WIN_SAMPLES];
static int      perclos_idx = 0, perclos_count = 0, perclos_closed_sum = 0;
static uint32_t warn_ep = 0, alarm_ep = 0, emerg_ep = 0;

static DriverState cur_state = ST_NORMAL, prev_state = ST_NORMAL;
static int      graph_x = 0;
static uint32_t last_hud_ms = 0, last_serial_ms = 0;
static uint32_t frame_counter = 0, fps_frames = 0, fps_timer_ms = 0;
static float    current_fps = 2.0f;
static uint32_t last_alert_ms = 0;
static bool     alert_pin_on = false;

// ---------------- Fast Color & Luma Helpers ----------------
static inline void unpackRGB(uint16_t p, int &r, int &g, int &b) {
  r = ((p >> 11) & 0x1F) << 3;
  g = ((p >> 5)  & 0x3F) << 2;
  b = (p & 0x1F) << 3;
}

static inline int lumaOf(uint16_t p) {
  int r, g, b;
  unpackRGB(p, r, g, b);
  return (77 * r + 150 * g + 29 * b) >> 8;
}

// Saturation proxy (0 = pure white/gray sclera, high = warm skin/orange wall)
static inline int chromaOf(uint16_t p) {
  int r, g, b;
  unpackRGB(p, r, g, b);
  int mx = max(r, max(g, b));
  int mn = min(r, min(g, b));
  return mx - mn;
}

static inline int pixelLuma(int x, int y) {
  if (x < 0) x = 0; else if (x >= FRAME_W) x = FRAME_W - 1;
  if (y < 0) y = 0; else if (y >= FRAME_H) y = FRAME_H - 1;
  return lumaOf(rgb565_buf[y * FRAME_W + x]);
}

// ---------------- Stage 1: Anti-Aliased Integral Image (O(1) Box Means) ----------------
static void buildIntegralImage() {
  for (int x = 0; x < IW; x++) integral_y[x] = 0;
  for (int gy = 0; gy < GH; gy++) {
    uint32_t row_sum = 0;
    integral_y[(gy + 1) * IW] = 0;
    int y0 = gy * 2;
    int b0 = y0 * FRAME_W;
    int b1 = b0 + FRAME_W;
    for (int gx = 0; gx < GW; gx++) {
      int x0 = gx * 2;
      int avg = (lumaOf(rgb565_buf[b0 + x0]) +
                 lumaOf(rgb565_buf[b0 + x0 + 1]) +
                 lumaOf(rgb565_buf[b1 + x0]) +
                 lumaOf(rgb565_buf[b1 + x0 + 1])) >> 2;
      row_sum += (uint32_t)avg;
      integral_y[(gy + 1) * IW + (gx + 1)] = integral_y[gy * IW + (gx + 1)] + row_sum;
    }
  }
}

static inline float boxMean(int x0, int y0, int x1, int y1) {
  if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0;
  if (x1 > GW) x1 = GW; if (y1 > GH) y1 = GH;
  if (x1 <= x0 || y1 <= y0) return 0.0f;
  uint32_t s = integral_y[y1 * IW + x1] - integral_y[y0 * IW + x1]
             - integral_y[y1 * IW + x0] + integral_y[y0 * IW + x0];
  return (float)s / (float)((x1 - x0) * (y1 - y0));
}

// Single-eye Haar triplet score: [Bright Left] - [Dark Iris] - [Bright Right] + cheek below
static float evalSingleEyeHaar(int cx, int cy, int hw, int hh) {
  // Center iris dark box
  float iris  = boxMean(cx - hw, cy - hh, cx + hw, cy + hh);
  // Left & right sclera/bright flanks
  float left  = boxMean(cx - hw * 2 - 1, cy - hh, cx - hw, cy + hh);
  float right = boxMean(cx + hw, cy - hh, cx + hw * 2 + 1, cy + hh);
  // Brighter cheek/lower lid below eye (rejects eyebrow ridge!)
  float cheek = boxMean(cx - hw * 2, cy + hh + 1, cx + hw * 2, cy + hh * 2 + 2);
  // Reject flat walls immediately
  float flank_avg = 0.5f * (left + right);
  float contrast = (flank_avg - iris) * 1.45f + (cheek - iris) * 0.65f;
  // Require BOTH sides to be at least slightly brighter than iris center
  if (left < iris + 2.0f || right < iris + 2.0f) contrast *= 0.4f;
  // Low-saturation sclera bonus: prefer white sclera over warm walls/skin
  int sat_l = chromaOf(rgb565_buf[(min(FRAME_H - 1, cy * 2)) * FRAME_W + max(0, (cx - hw - 1) * 2)]);
  int sat_r = chromaOf(rgb565_buf[(min(FRAME_H - 1, cy * 2)) * FRAME_W + min(FRAME_W - 1, (cx + hw + 1) * 2)]);
  float sat_penalty = (float)(sat_l + sat_r) * 0.08f;
  return contrast - sat_penalty;
}

// ---------------- Stage 2: Multi-Scale Haar Eye-Pair Detector ----------------
static EyePair detectEyePair() {
  EyePair best = {false, 0, 0, 0, 26, 16, 0.0f};
  // Search across 2 eye-size scales in the driver head zone
  static const int hw_list[2] = {2, 3};
  static const int hh_list[2] = {1, 2};

  for (int sc = 0; sc < 2; sc++) {
    int hw = hw_list[sc];
    int hh = hh_list[sc];
    int min_d = hw * 6;   // realistic inter-ocular spacing
    int max_d = hw * 11;

    for (int gy = 10; gy <= 42; gy += 2) {
      // Score every candidate eye center along this row once
      float row_sc[GW];
      for (int gx = 8; gx < GW - 8; gx += 2) {
        row_sc[gx] = evalSingleEyeHaar(gx, gy, hw, hh);
      }

      // Find best symmetric pair (lx, rx) at row gy
      for (int lx = 10; lx < GW - 24; lx += 2) {
        float sl = row_sc[lx];
        if (sl < 6.0f) continue;
        for (int rx = lx + min_d; rx <= min(GW - 10, lx + max_d); rx += 2) {
          float sr = row_sc[rx];
          if (sr < 6.0f) continue;
          // Gentle center-bias so image corners never win
          float mid_x = 0.5f * (lx + rx);
          float center_pen = fabsf(mid_x - (GW * 0.5f)) * 0.14f;
          // Symmetry bonus when both eyes look equally strong
          float sym_score = min(sl, sr) * 1.15f + 0.5f * (sl + sr) * 0.85f - center_pen;
          if (sym_score > best.score) {
            best.valid = true;
            best.lx = lx * 2;
            best.rx = rx * 2;
            best.y  = gy * 2;
            best.ew = (hw * 4 + 2) * 2;
            best.eh = (hh * 2 + 2) * 2;
            best.score = sym_score;
          }
        }
      }
    }
  }

  // Require real eye-pair structure (rejects flat walls/blank frames)
  if (best.score < 16.0f) {
    best.valid = false;
    return best;
  }

  // Temporal smoothing while unlocked/open
  if (!pair_locked) {
    sm_lx = best.lx; sm_rx = best.rx; sm_ey = best.y;
    sm_ew = best.ew; sm_eh = best.eh;
    pair_locked = true;
  } else {
    sm_lx = 0.72f * sm_lx + 0.28f * best.lx;
    sm_rx = 0.72f * sm_rx + 0.28f * best.rx;
    sm_ey = 0.72f * sm_ey + 0.28f * best.y;
    sm_ew = (sm_ew * 3 + best.ew) / 4;
    sm_eh = (sm_eh * 3 + best.eh) / 4;
  }

  best.lx = (int)sm_lx;
  best.rx = (int)sm_rx;
  best.y  = (int)sm_ey;
  best.ew = sm_ew;
  best.eh = sm_eh;
  return best;
}

// ---------------- Stage 3: Sclera (White-of-Eye) + Iris Triplet ----------------
static EyeMeasure measureScleraEye(int cx, int cy, int ew, int eh, float mid_thr, bool draw_mask) {
  int hw = max(8, ew / 2);
  int hh = max(5, eh / 2);
  int x0 = max(0, cx - hw), x1 = min(FRAME_W - 1, cx + hw);
  int y0 = max(0, cy - hh), y1 = min(FRAME_H - 1, cy + hh);

  // Measure iris center (inner 35% width) vs left & right sclera wings
  int iris_sum = 0, iris_n = 0;
  int scl_l_hits = 0, scl_l_n = 0, scl_l_sum = 0;
  int scl_r_hits = 0, scl_r_n = 0, scl_r_sum = 0;
  int inner_hw = max(2, hw / 3);

  for (int y = y0; y <= y1; y++) {
    int row = y * FRAME_W;
    for (int x = x0; x <= x1; x++) {
      uint16_t p = rgb565_buf[row + x];
      int lv = lumaOf(p);
      int ch = chromaOf(p);
      int dx = x - cx;

      // White-of-eye (sclera) criterion: bright AND relatively low-saturation (white/neutral)
      bool is_sclera = (lv >= (int)mid_thr) && (ch <= 48);

      if (abs(dx) <= inner_hw && abs(y - cy) <= max(2, hh / 2)) {
        iris_sum += lv;
        iris_n++;
      } else if (dx < -inner_hw) {
        scl_l_n++;
        scl_l_sum += lv;
        if (is_sclera) {
          scl_l_hits++;
          if (draw_mask && show_sclera_overlay) rgb565_buf[row + x] = COL_SCLERA;
        }
      } else if (dx > inner_hw) {
        scl_r_n++;
        scl_r_sum += lv;
        if (is_sclera) {
          scl_r_hits++;
          if (draw_mask && show_sclera_overlay) rgb565_buf[row + x] = COL_SCLERA;
        }
      }
    }
  }

  float iris_luma = iris_n > 0 ? (float)iris_sum / iris_n : 80.0f;
  float wing_l = scl_l_n > 0 ? (float)scl_l_sum / scl_l_n : iris_luma;
  float wing_r = scl_r_n > 0 ? (float)scl_r_sum / scl_r_n : iris_luma;
  float sclera_luma = 0.5f * (wing_l + wing_r);
  float triplet = max(0.0f, sclera_luma - iris_luma);

  float scl_l_pct = scl_l_n > 0 ? (100.0f * scl_l_hits / scl_l_n) : 0.0f;
  float scl_r_pct = scl_r_n > 0 ? (100.0f * scl_r_hits / scl_r_n) : 0.0f;
  float scl_sum = scl_l_pct + scl_r_pct;
  float gaze = (scl_l_pct - scl_r_pct) / max(10.0f, scl_sum);

  return {triplet, scl_l_pct, scl_r_pct, scl_sum, gaze, iris_luma, sclera_luma};
}

static float trimmedMean(float* arr, int n, float lo, float hi) {
  for (int i = 1; i < n; i++) {
    float k = arr[i]; int j = i - 1;
    while (j >= 0 && arr[j] > k) { arr[j + 1] = arr[j]; j--; }
    arr[j + 1] = k;
  }
  int s = (int)(n * lo), e = (int)(n * hi);
  if (e <= s) { s = 0; e = n; }
  float acc = 0;
  for (int i = s; i < e; i++) acc += arr[i];
  return acc / (float)(e - s);
}

static void startRecal(const char* reason) {
  calibrated = false;
  pair_locked = false;
  cal_count = 0;
  cal_rej = 0;
  recal_count++;
  eyes_closed = false;
  closed_dur_ms = 0;
  closed_frames = 0;
  offroad_dur_ms = 0;
  offroad_since_ms = 0;
  cur_state = ST_NORMAL;
  prev_state = ST_NORMAL;
  open_smooth = 100.0f;
  memset(perclos_ring, 0, sizeof(perclos_ring));
  perclos_idx = 0; perclos_count = 0; perclos_closed_sum = 0;
  Serial.printf("[RECAL] #%lu (%s)\n", (unsigned long)recal_count, reason);
}

// ---------------- UI & Alerts ----------------
static inline const char* stateLabel(DriverState s) {
  switch (s) {
    case ST_OFFROAD: return "OFFROAD";
    case ST_WARNING: return "WARNING";
    case ST_ALARM:   return "ALARM";
    case ST_EMERG:   return "WAKEUP!";
    default:         return "ROAD OK";
  }
}

static inline uint16_t stateColor(DriverState s) {
  switch (s) {
    case ST_OFFROAD: return COL_WARNING;
    case ST_WARNING: return COL_WARNING;
    case ST_ALARM:   return COL_ALARM;
    case ST_EMERG:   return COL_EMERG;
    default:         return COL_NORMAL;
  }
}

static void drawBox(int x, int y, int w, int h, uint16_t col) {
  if (x < 0) x = 0; if (y < 0) y = 0;
  if (x + w >= FRAME_W) w = FRAME_W - x - 1;
  if (y + h >= FRAME_H) h = FRAME_H - y - 1;
  if (w < 2 || h < 2) return;
  for (int i = x; i <= x + w; i++) {
    rgb565_buf[y * FRAME_W + i] = col;
    rgb565_buf[(y + h) * FRAME_W + i] = col;
  }
  for (int j = y; j <= y + h; j++) {
    rgb565_buf[j * FRAME_W + x] = col;
    rgb565_buf[j * FRAME_W + x + w] = col;
  }
}

static void drawCross(int cx, int cy, uint16_t col) {
  for (int d = -2; d <= 2; d++) {
    if (cx + d >= 0 && cx + d < FRAME_W) rgb565_buf[cy * FRAME_W + cx + d] = col;
    if (cy + d >= 0 && cy + d < FRAME_H) rgb565_buf[(cy + d) * FRAME_W + cx] = col;
  }
}

static void drawLineH(int x0, int x1, int y, uint16_t col) {
  if (y < 0 || y >= FRAME_H) return;
  if (x0 > x1) { int t = x0; x0 = x1; x1 = t; }
  for (int x = max(0, x0); x <= min(FRAME_W - 1, x1); x++) rgb565_buf[y * FRAME_W + x] = col;
}

static void updateAlerts(DriverState s, uint32_t now_ms) {
  if (s == ST_NORMAL) {
    alert_pin_on = false;
#if ENABLE_FLASH_ALERT
    digitalWrite(ALERT_LED_PIN, LOW);
#endif
    digitalWrite(BUZZER_PIN, LOW);
    return;
  }
  uint32_t per = (s == ST_EMERG) ? 110 : (s == ST_ALARM ? 240 : 500);
  if (now_ms - last_alert_ms >= per) {
    last_alert_ms = now_ms;
    alert_pin_on = !alert_pin_on;
#if ENABLE_FLASH_ALERT
    digitalWrite(ALERT_LED_PIN, alert_pin_on ? HIGH : LOW);
#endif
    digitalWrite(BUZZER_PIN, alert_pin_on ? HIGH : LOW);
  }
}

static void drawStaticUI() {
  tft.fillScreen(COL_BG);
  tft.fillRect(0, 0, DISP_W, 24, COL_PANEL);
  tft.setTextColor(COL_CYAN, COL_PANEL);
  tft.setTextSize(1);
  tft.setCursor(8, 8);
  tft.print("ESP32-CAM v6.1 (SCLERA + AUTO-HEAL)");

  tft.drawRect(PREV_X - 1, PREV_Y - 1, FRAME_W + 2, FRAME_H + 2, COL_BORDER);
  tft.drawRect(GAZE_X - 1, GAZE_Y - 1, GAZE_W + 2, GAZE_H + 2, COL_BORDER);
  tft.drawRect(GRAPH_X - 1, GRAPH_Y - 1, GRAPH_W + 2, GRAPH_H + 2, COL_BORDER);
  tft.fillRect(GRAPH_X, GRAPH_Y, GRAPH_W, GRAPH_H, 0x0841);

  tft.fillRoundRect(178, 29, 134, 183, 4, COL_PANEL);
  tft.drawRoundRect(178, 29, 134, 183, 4, COL_BORDER);
}

static void renderGazeBar(float gaze) {
  tft.fillRect(GAZE_X, GAZE_Y, GAZE_W, GAZE_H, 0x0841);
  int mid = GAZE_X + GAZE_W / 2;
  tft.drawFastVLine(mid, GAZE_Y, GAZE_H, COL_BORDER);
  int px = mid + (int)(max(-1.0f, min(1.0f, gaze)) * (GAZE_W / 2 - 4));
  uint16_t gc = (fabsf(gaze) >= GAZE_BIAS_THR) ? COL_WARNING : COL_SCLERA;
  tft.fillRect(px - 3, GAZE_Y + 1, 6, GAZE_H - 2, gc);
}

static void pushGraphSample(float pct) {
  int col_x = GRAPH_X + graph_x;
  tft.drawFastVLine(col_x, GRAPH_Y, GRAPH_H, 0x0841);
  int ty = GRAPH_Y + GRAPH_H - 1 - (int)((closed_thr_pct / 130.0f) * (GRAPH_H - 2));
  if ((graph_x & 3) == 0) tft.drawPixel(col_x, max(GRAPH_Y, min(GRAPH_Y + GRAPH_H - 1, ty)), COL_WARNING);
  int sy = GRAPH_Y + GRAPH_H - 1 - (int)((min(130.0f, max(0.0f, pct)) / 130.0f) * (GRAPH_H - 2));
  sy = max(GRAPH_Y, min(GRAPH_Y + GRAPH_H - 1, sy));
  tft.fillRect(col_x, max(GRAPH_Y, sy - 1), 1, 2, eyes_closed ? COL_EMERG : COL_CYAN);
  int nx = (graph_x + 1) % GRAPH_W;
  tft.drawFastVLine(GRAPH_X + nx, GRAPH_Y, GRAPH_H, COL_BORDER);
  graph_x = nx;
}

static void renderTelemetry(bool pair_ok, int perclos_pct, float blink_rate) {
  uint16_t st_col = !pair_ok ? COL_MUTED : (!calibrated ? COL_CYAN : stateColor(cur_state));
  const char* st_txt = !pair_ok ? "NO EYE" : (!calibrated ? "CALIB" : stateLabel(cur_state));

  tft.fillRect(184, 35, 122, 22, (cur_state == ST_EMERG && pair_ok) ? COL_EMERG : COL_BG);
  tft.setTextSize(2);
  tft.setTextColor((cur_state == ST_EMERG && pair_ok) ? COL_WHITE : st_col);
  tft.setCursor(188, 39);
  tft.print(st_txt);

  tft.setTextSize(1);
  tft.setTextColor(eyes_closed ? COL_EMERG : COL_WHITE, COL_PANEL);
  tft.setCursor(186, 68);
  tft.printf("OPEN  :%3.0f%% (t%2.0f%%)", open_smooth, closed_thr_pct);
  tft.setTextColor(COL_WHITE, COL_PANEL);
  tft.setCursor(186, 84);
  tft.printf("L / R :%3.0f%% /%3.0f%%", open_l_pct, open_r_pct);
  tft.setTextColor(COL_SCLERA, COL_PANEL);
  tft.setCursor(186, 100);
  tft.printf("SCLERA:%3.0f%% G:%+.2f", sclera_total_pct, gaze_smooth);
  tft.setTextColor(COL_MUTED, COL_PANEL);
  tft.setCursor(186, 116);
  tft.printf("PERCL :%3d%% RC:%lu ", perclos_pct, (unsigned long)recal_count);
  tft.setCursor(186, 132);
  tft.printf("BLINK :%lu (%.0f/m) ", (unsigned long)blink_count, blink_rate);
  tft.setCursor(186, 148);
  tft.printf("CLOSE :%.2fs        ", (float)closed_dur_ms / 1000.0f);
  tft.setCursor(186, 164);
  tft.printf("W/A/E :%lu/%lu/%lu  ", (unsigned long)warn_ep, (unsigned long)alarm_ep, (unsigned long)emerg_ep);
  tft.setCursor(186, 180);
  tft.printf("FPS   :%.1f         ", current_fps);
  tft.setCursor(186, 196);
  tft.printf("HEAP  :%lu KB       ", (unsigned long)(ESP.getFreeHeap() / 1024));

  tft.fillRect(0, 220, DISP_W, 20, COL_PANEL);
  tft.setCursor(8, 226);
  if (!pair_ok) {
    tft.setTextColor(COL_WARNING, COL_PANEL);
    tft.print("Scanning for Haar eye-pair...");
  } else if (!calibrated) {
    tft.setTextColor(COL_CYAN, COL_PANEL);
    tft.printf("CAL %d/%d (r%d) look at road!", cal_count, CAL_TARGET_SAMPLES, cal_rej);
  } else if (cur_state == ST_EMERG) {
    tft.setTextColor(COL_EMERG, COL_PANEL);
    tft.print("WAKE UP! Sustained eye closure!");
  } else if (cur_state == ST_OFFROAD) {
    tft.setTextColor(COL_WARNING, COL_PANEL);
    tft.printf("EYES OFF ROAD! gaze=%+.2f", gaze_smooth);
  } else {
    tft.setTextColor(COL_NORMAL, COL_PANEL);
    tft.printf("Sclera GREEN | r/s/+/- | #%lu", (unsigned long)frame_counter);
  }
}

static void handleSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == 'r' || c == 'R') startRecal("MANUAL");
    else if (c == '+') { closed_thr_pct = min(90.0f, closed_thr_pct + 3.0f); Serial.printf("[CMD] thr=%.0f%%\n", closed_thr_pct); }
    else if (c == '-') { closed_thr_pct = max(45.0f, closed_thr_pct - 3.0f); Serial.printf("[CMD] thr=%.0f%%\n", closed_thr_pct); }
    else if (c == 's' || c == 'S') { show_sclera_overlay = !show_sclera_overlay; Serial.printf("[CMD] sclera_overlay=%d\n", show_sclera_overlay ? 1 : 0); }
  }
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
  return perclos_count > 0 ? (perclos_closed_sum * 100 / perclos_count) : 0;
}

static float computeBlinkRate(uint32_t now_ms) {
  int valid = 0; uint32_t oldest = now_ms;
  for (int i = 0; i < blink_ts_count; i++) {
    uint32_t t = blink_ts_ring[i];
    if ((uint32_t)(now_ms - t) <= 60000UL) { valid++; if (t < oldest) oldest = t; }
  }
  if (valid < 2) return 0.0f;
  return (float)(valid - 1) * 60.0f / max(1.0f, (float)(now_ms - oldest) / 1000.0f);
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
  config.frame_size   = FRAMESIZE_QQVGA;
  config.jpeg_quality = psramFound() ? 12 : 20;
  config.fb_count     = 1;
  config.fb_location  = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  return esp_camera_init(&config) == ESP_OK;
}

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\n=== ESP32-CAM v6.0 (Haar Eye-Pair + Sclera White-of-Eye + Gaze) ===");
  Serial.println("Commands: 'r'=recal | '+'/'-'=sensitivity | 's'=sclera mask");
  Serial.printf("Free heap (boot): %lu B | PSRAM: %lu B\n",
                (unsigned long)ESP.getFreeHeap(), (unsigned long)ESP.getFreePsram());

  pinMode(ALERT_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(ALERT_LED_PIN, LOW);
  digitalWrite(BUZZER_PIN, LOW);
  memset(perclos_ring, 0, sizeof(perclos_ring));

  cam_ready = initCamera();
  if (cam_ready) {
    if (psramFound()) rgb565_buf = (uint16_t*)ps_malloc(NUM_PIXELS * sizeof(uint16_t));
    if (!rgb565_buf)  rgb565_buf = (uint16_t*)malloc(NUM_PIXELS * sizeof(uint16_t));
    if (psramFound()) integral_y = (uint32_t*)ps_malloc(IW * IH * sizeof(uint32_t));
    if (!integral_y)  integral_y = (uint32_t*)malloc(IW * IH * sizeof(uint32_t));

    if (!rgb565_buf || !integral_y) {
      Serial.println("[ERR] Buffer allocation failed");
      cam_ready = false;
    } else {
      Serial.printf("[OK] Camera + RGB565 + Integral Image ready | free_heap=%lu B\n",
                    (unsigned long)ESP.getFreeHeap());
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
  handleSerial();
  if (!cam_ready || !rgb565_buf || !integral_y) { delay(500); return; }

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

  buildIntegralImage();

  // Deadlock-free eye-pair scanning:
  // Always scan during calibration, when open, OR every 3rd frame even if locked closed/stale
  EyePair pair = {pair_locked, (int)sm_lx, (int)sm_rx, (int)sm_ey, sm_ew, sm_eh, 20.0f};
  bool do_scan = !calibrated || (!eyes_closed && open_smooth >= 80.0f) || ((frame_counter % 3) == 0);
  if (do_scan) {
    EyePair scanned = detectEyePair();
    if (scanned.valid) {
      if (!calibrated) {
        pair = scanned;
        cal_lost_since_ms = 0;
      } else {
        // Detect if a NEW face/position appeared far from the locked anchor (prevents deadlock!)
        float dx = fabsf((float)scanned.lx - sm_lx) + fabsf((float)scanned.rx - sm_rx);
        float dy = fabsf((float)scanned.y  - sm_ey);
        bool moved_far = (scanned.score >= CAL_MIN_PAIR_SCORE) && (dx * 0.5f + dy > RECAL_MOVE_PX);
        if (moved_far) {
          if (moved_since_ms == 0) moved_since_ms = now_ms;
          else if ((now_ms - moved_since_ms) >= RECAL_MOVE_HOLD_MS) {
            moved_since_ms = 0;
            startRecal("NEW_FACE_POS");
            return;
          }
        } else {
          moved_since_ms = 0;
          if (!eyes_closed && open_smooth >= 80.0f) {
            pair = scanned;
          }
        }
      }
      lost_since_ms = 0;
    } else if (!calibrated) {
      pair.valid = false;
      if (cal_lost_since_ms == 0) cal_lost_since_ms = now_ms;
      else if ((now_ms - cal_lost_since_ms) >= 1500 && cal_count > 0) {
        // Clear partial background frames if user walked away during calibration
        cal_count = 0;
        pair_locked = false;
      }
    } else {
      moved_since_ms = 0;
      if (lost_since_ms == 0) lost_since_ms = now_ms;
      else if ((now_ms - lost_since_ms) >= RECAL_LOST_MS) {
        lost_since_ms = 0;
        startRecal("LOST_EYES");
        return;
      }
    }
  }

  int perclos_pct = 0;
  float blink_rate = computeBlinkRate(now_ms);

  if (pair.valid) {
    // Use adaptive sclera midpoint threshold (from open-eye baseline once locked)
    float mid_thr = calibrated ? ref_mid_luma : (boxMean(pair.lx / 2 - 4, pair.y / 2 - 3, pair.rx / 2 + 4, pair.y / 2 + 3) + 6.0f);

    EyeMeasure ml = measureScleraEye(pair.lx, pair.y, pair.ew, pair.eh, mid_thr, true);
    EyeMeasure mr = measureScleraEye(pair.rx, pair.y, pair.ew, pair.eh, mid_thr, true);

    if (!calibrated) {
      // Strict quality gate: requires real strong eye-pair + stable position!
      bool strong_pair = (pair.score >= CAL_MIN_PAIR_SCORE &&
                          ml.triplet >= CAL_MIN_TRIPLET &&
                          mr.triplet >= CAL_MIN_TRIPLET);
      if (strong_pair) {
        if (cal_count == 0) {
          cal_anchor_lx = (float)pair.lx;
          cal_anchor_y  = (float)pair.y;
        } else if (fabsf((float)pair.lx - cal_anchor_lx) > 12.0f ||
                   fabsf((float)pair.y  - cal_anchor_y)  > 12.0f) {
          // User moved before calibration finished -> restart cleanly on new spot
          cal_count = 0;
          cal_anchor_lx = (float)pair.lx;
          cal_anchor_y  = (float)pair.y;
        }
        cal_trip_l[cal_count] = ml.triplet;
        cal_trip_r[cal_count] = mr.triplet;
        cal_scl_l[cal_count]  = ml.sclera_sum;
        cal_scl_r[cal_count]  = mr.sclera_sum;
        cal_mid_luma[cal_count] = 0.5f * ((ml.iris_luma + ml.sclera_luma) * 0.5f +
                                          (mr.iris_luma + mr.sclera_luma) * 0.5f);
        cal_count++;
        if (cal_count >= CAL_TARGET_SAMPLES) {
          ref_trip_l   = max(10.0f, trimmedMean(cal_trip_l, CAL_TARGET_SAMPLES, 0.25f, 0.85f));
          ref_trip_r   = max(10.0f, trimmedMean(cal_trip_r, CAL_TARGET_SAMPLES, 0.25f, 0.85f));
          ref_scl_l    = max(12.0f, trimmedMean(cal_scl_l,  CAL_TARGET_SAMPLES, 0.25f, 0.85f));
          ref_scl_r    = max(12.0f, trimmedMean(cal_scl_r,  CAL_TARGET_SAMPLES, 0.25f, 0.85f));
          ref_mid_luma = trimmedMean(cal_mid_luma, CAL_TARGET_SAMPLES, 0.25f, 0.85f);
          calibrated = true;
          moved_since_ms = 0;
          Serial.printf(
            "[CAL] LOCKED! L(trip=%.1f scl=%.0f) R(trip=%.1f scl=%.0f) mid=%.0f pair_sc=%.1f\n",
            ref_trip_l, ref_scl_l, ref_trip_r, ref_scl_r, ref_mid_luma, pair.score
          );
        }
      } else {
        cal_rej++;
      }
      pushGraphSample(100.0f);
    } else {
      // Compute open% from BOTH sclera (white-of-eye) AND iris-triplet contrast
      float tl = min(1.25f, ml.triplet / ref_trip_l);
      float tr = min(1.25f, mr.triplet / ref_trip_r);
      float sl = min(1.25f, ml.sclera_sum / ref_scl_l);
      float sr = min(1.25f, mr.sclera_sum / ref_scl_r);

      open_l_pct = (0.55f * tl + 0.45f * sl) * 100.0f;
      open_r_pct = (0.55f * tr + 0.45f * sr) * 100.0f;
      float avg_open = 0.5f * (open_l_pct + open_r_pct);
      open_smooth = 0.65f * avg_open + 0.35f * open_smooth;
      sclera_total_pct = 0.5f * (sl + sr) * 100.0f;

      // Bilateral horizontal gaze (positive = looking right, negative = looking left)
      float raw_gaze = 0.5f * (ml.gaze + mr.gaze);
      gaze_smooth = 0.50f * raw_gaze + 0.50f * gaze_smooth;

      pushGraphSample(open_smooth);
      renderGazeBar(gaze_smooth);

      // Hysteresis eye-closure state machine
      int min_blink_frames = (current_fps < 6.0f) ? 1 : 2;
      bool both_closed = (open_smooth < closed_thr_pct);
      if (!eyes_closed) {
        if (both_closed) {
          eyes_closed = true;
          closed_since_ms = now_ms;
          closed_dur_ms = 0;
          closed_frames = 1;
        }
      } else {
        if (open_smooth > (closed_thr_pct + HYST_GAP_PCT)) {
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

      // Gaze off-road detection (only when eyes are open)
      if (!eyes_closed && fabsf(gaze_smooth) >= GAZE_BIAS_THR) {
        if (offroad_since_ms == 0) offroad_since_ms = now_ms;
        offroad_dur_ms = now_ms - offroad_since_ms;
      } else {
        offroad_since_ms = 0;
        offroad_dur_ms = 0;
      }

      perclos_pct = updatePerclos(eyes_closed);
      blink_rate = computeBlinkRate(now_ms);

      // Highest-first escalation
      DriverState ns = ST_NORMAL;
      if (closed_dur_ms >= EMERG_CLOSED_MS) ns = ST_EMERG;
      else if (closed_dur_ms >= ALARM_CLOSED_MS) ns = ST_ALARM;
      else if (closed_dur_ms >= WARN_CLOSED_MS) ns = ST_WARNING;
      else if (offroad_dur_ms >= GAZE_OFFROAD_MS) ns = ST_OFFROAD;

      if (perclos_count >= PERCLOS_MIN_SAMPLES) {
        if (perclos_pct >= PERCLOS_ALARM_PCT && ns < ST_ALARM) ns = ST_ALARM;
        else if (perclos_pct >= PERCLOS_WARN_PCT && ns < ST_WARNING) ns = ST_WARNING;
      }

      if (ns > prev_state) {
        if (ns == ST_WARNING) warn_ep++;
        else if (ns == ST_ALARM) alarm_ep++;
        else if (ns == ST_EMERG) emerg_ep++;
      }
      prev_state = cur_state;
      cur_state = ns;
    }

    // Draw locked eye-pair connector + ROI boxes + iris crosshairs
    uint16_t ec = eyes_closed ? COL_EMERG : (cur_state == ST_OFFROAD ? COL_WARNING : COL_CYAN);
    drawLineH(pair.lx, pair.rx, pair.y, COL_WARNING);
    drawBox(pair.lx - pair.ew / 2, pair.y - pair.eh / 2, pair.ew, pair.eh, ec);
    drawBox(pair.rx - pair.ew / 2, pair.y - pair.eh / 2, pair.ew, pair.eh, ec);
    drawCross(pair.lx, pair.y, COL_WARNING);
    drawCross(pair.rx, pair.y, COL_WARNING);
  }

  updateAlerts(cur_state, now_ms);
  tft.drawRGBBitmap(PREV_X, PREV_Y, rgb565_buf, FRAME_W, FRAME_H);

  if (now_ms - last_hud_ms >= 200) {
    last_hud_ms = now_ms;
    renderTelemetry(pair.valid, perclos_pct, blink_rate);
  }

  if (now_ms - last_serial_ms >= 500) {
    last_serial_ms = now_ms;
    Serial.printf(
      "[V6] f=%lu pair=%d((%d,%d)-(%d,%d) sc=%.1f) cal=%d(%d/%d,r%d) st=%s open=%.0f%% (L%.0f/R%.0f) scl=%.0f%% gaze=%+.2f fps=%.1f heap=%lu\n",
      (unsigned long)frame_counter,
      pair.valid ? 1 : 0, pair.lx, pair.y, pair.rx, pair.y, pair.score,
      calibrated ? 1 : 0, cal_count, CAL_TARGET_SAMPLES, cal_rej,
      stateLabel(cur_state),
      open_smooth, open_l_pct, open_r_pct,
      sclera_total_pct, gaze_smooth,
      current_fps, (unsigned long)ESP.getFreeHeap()
    );
  }
}
