// CrowPanel ESP32 7.0" (800x480, ESP32-S3): shows the Raspberry Pi screen and sends touches back.
//
// How it works
//   1. Power on -> the CrowPanel joins WiFi and shows a keypad.
//   2. Type the Pi's IP address and press GO (the IP is remembered for next time).
//   3. It keeps loading  http://<pi-ip>:5000/screen.jpg  and draws it.
//   4. Tap  = left click on the Pi,  long press (1 s) = right click.
//   5. Hold the top-left corner for 2 seconds to go back to the keypad.
//
// Pi side: the Aura app.py with the crowpanel_bridge addition (routes /screen.jpg and /touch).
//
// Arduino IDE settings (a wrong PSRAM setting gives a black screen):
//   Board ESP32S3 Dev Module | PSRAM: OPI PSRAM | Partition: Huge APP (3MB No OTA/1MB SPIFFS)
//   ESP32 package 2.0.14     | Library: LovyanGFX 1.1.12
//
// Made for the classic CrowPanel 7.0" (ESP32-S3-WROOM-1-N4R8, DIS08070H).
// If the touch is mirrored or upside down, change FLIP_TOUCH_X / FLIP_TOUCH_Y below.

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <Preferences.h>
#include <Wire.h>

#define LGFX_USE_V1
#include <LovyanGFX.hpp>
#include <lgfx/v1/platforms/esp32s3/Panel_RGB.hpp>
#include <lgfx/v1/platforms/esp32s3/Bus_RGB.hpp>

// ---------------- your settings ----------------
const char* WIFI_SSID     = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const int   PI_PORT       = 5000;          // the port Aura (Flask) runs on

#define FLIP_TOUCH_X false                 // Elecrow notes some boards report the touch rotated 180 degrees:
#define FLIP_TOUCH_Y false                 // if taps land on the opposite side, set both to true

#define FRAME_BUF_SIZE (300 * 1024)
#define LONG_PRESS_MS  1000
#define CORNER_HOLD_MS 2000

// ---------------- display + touch ----------------
class LGFX : public lgfx::LGFX_Device
{
public:
  lgfx::Bus_RGB     _bus_instance;
  lgfx::Panel_RGB   _panel_instance;
  lgfx::Light_PWM   _light_instance;
  lgfx::Touch_GT911 _touch_instance;

  LGFX(void)
  {
    {
      auto cfg = _panel_instance.config();
      cfg.memory_width  = 800;  cfg.memory_height = 480;
      cfg.panel_width   = 800;  cfg.panel_height  = 480;
      cfg.offset_x = 0;         cfg.offset_y = 0;
      _panel_instance.config(cfg);
    }
    {
      auto cfg = _bus_instance.config();
      cfg.panel = &_panel_instance;

      cfg.pin_d0  = GPIO_NUM_15;  cfg.pin_d1  = GPIO_NUM_7;   cfg.pin_d2  = GPIO_NUM_6;
      cfg.pin_d3  = GPIO_NUM_5;   cfg.pin_d4  = GPIO_NUM_4;                              // blue
      cfg.pin_d5  = GPIO_NUM_9;   cfg.pin_d6  = GPIO_NUM_46;  cfg.pin_d7  = GPIO_NUM_3;
      cfg.pin_d8  = GPIO_NUM_8;   cfg.pin_d9  = GPIO_NUM_16;  cfg.pin_d10 = GPIO_NUM_1;  // green
      cfg.pin_d11 = GPIO_NUM_14;  cfg.pin_d12 = GPIO_NUM_21;  cfg.pin_d13 = GPIO_NUM_47;
      cfg.pin_d14 = GPIO_NUM_48;  cfg.pin_d15 = GPIO_NUM_45;                             // red

      cfg.pin_henable = GPIO_NUM_41;
      cfg.pin_vsync   = GPIO_NUM_40;
      cfg.pin_hsync   = GPIO_NUM_39;
      cfg.pin_pclk    = GPIO_NUM_0;
      cfg.freq_write  = 12000000;

      cfg.hsync_polarity = 0;  cfg.hsync_front_porch = 40;  cfg.hsync_pulse_width = 48;  cfg.hsync_back_porch = 40;
      cfg.vsync_polarity = 0;  cfg.vsync_front_porch = 1;   cfg.vsync_pulse_width = 31;  cfg.vsync_back_porch = 13;

      cfg.pclk_active_neg = 1;
      cfg.de_idle_high    = 0;
      cfg.pclk_idle_high  = 0;
      _bus_instance.config(cfg);
    }
    _panel_instance.setBus(&_bus_instance);
    {
      auto cfg = _light_instance.config();
      cfg.pin_bl = GPIO_NUM_2;
      _light_instance.config(cfg);
    }
    _panel_instance.light(&_light_instance);
    {
      auto cfg = _touch_instance.config();
      cfg.x_min = 0;  cfg.x_max = 799;
      cfg.y_min = 0;  cfg.y_max = 479;
      cfg.pin_int = -1;
      cfg.pin_rst = -1;
      cfg.bus_shared = false;
      cfg.offset_rotation = 0;
      cfg.i2c_port = I2C_NUM_1;
      cfg.pin_sda  = GPIO_NUM_19;
      cfg.pin_scl  = GPIO_NUM_20;
      cfg.freq     = 400000;
      cfg.i2c_addr = 0x14;                 // changed to 0x5D in setup() if that is what the board answers
      _touch_instance.config(cfg);
      _panel_instance.setTouch(&_touch_instance);
    }
    setPanel(&_panel_instance);
  }
};

LGFX lcd;
Preferences prefs;
uint8_t* frameBuf = nullptr;
HTTPClient frameHttp;
String piIp = "";

// ---------------- touch reading ----------------
struct TouchState
{
  bool     down = false;
  int      x = 0, y = 0;
  uint32_t since = 0;
  bool     moved = false;
  int      startX = 0, startY = 0;
} ts;

bool readTouch(int& x, int& y)
{
  int32_t tx, ty;
  if (!lcd.getTouch(&tx, &ty)) return false;
  if (FLIP_TOUCH_X) tx = 799 - tx;
  if (FLIP_TOUCH_Y) ty = 479 - ty;
  x = constrain(tx, 0, 799);
  y = constrain(ty, 0, 479);
  return true;
}

// ---------------- keypad ----------------
const int KEY_X0 = 40, KEY_Y0 = 120, KEY_W = 150, KEY_H = 80, KEY_GAP = 12;
const char* KEY_LABELS[4][4] = {
  { "1", "2", "3", "DEL" },
  { "4", "5", "6", "CLR" },
  { "7", "8", "9", "." },
  { "0", "GO", "", "" }       // GO is drawn wide (two keys)
};

void keyRect(int row, int col, int& x, int& y, int& w, int& h)
{
  x = KEY_X0 + col * (KEY_W + KEY_GAP);
  y = KEY_Y0 + row * (KEY_H + KEY_GAP);
  w = KEY_W;
  h = KEY_H;
  if (row == 3 && col == 1) w = KEY_W * 3 + KEY_GAP * 2;   // GO takes the rest of the row
}

void drawIpBox(const String& ip, const char* note)
{
  lcd.fillRect(0, 0, 800, 110, TFT_BLACK);
  lcd.setTextColor(TFT_WHITE, TFT_BLACK);
  lcd.setTextSize(2);
  lcd.setCursor(40, 12);
  lcd.print("Pi IP address:");
  lcd.drawRoundRect(40, 44, 720, 56, 8, TFT_WHITE);
  lcd.setTextSize(4);
  lcd.setCursor(56, 54);
  lcd.print(ip);
  lcd.print("_");
  lcd.setTextSize(2);
  lcd.setTextColor(TFT_YELLOW, TFT_BLACK);
  lcd.setCursor(480, 12);
  lcd.print(note);
}

void drawKeypad(const String& ip, const char* note)
{
  lcd.fillScreen(TFT_BLACK);
  drawIpBox(ip, note);
  for (int r = 0; r < 4; r++)
    for (int c = 0; c < 4; c++)
    {
      if (KEY_LABELS[r][c][0] == '\0') continue;
      int x, y, w, h;
      keyRect(r, c, x, y, w, h);
      uint16_t color = (String(KEY_LABELS[r][c]) == "GO") ? TFT_DARKGREEN : TFT_NAVY;
      lcd.fillRoundRect(x, y, w, h, 10, color);
      lcd.drawRoundRect(x, y, w, h, 10, TFT_WHITE);
      lcd.setTextColor(TFT_WHITE, color);
      lcd.setTextSize(4);
      int tw = lcd.textWidth(KEY_LABELS[r][c]);
      lcd.setCursor(x + (w - tw) / 2, y + (h - 32) / 2);
      lcd.print(KEY_LABELS[r][c]);
    }
}

String keyAt(int px, int py)
{
  for (int r = 0; r < 4; r++)
    for (int c = 0; c < 4; c++)
    {
      if (KEY_LABELS[r][c][0] == '\0') continue;
      int x, y, w, h;
      keyRect(r, c, x, y, w, h);
      if (px >= x && px < x + w && py >= y && py < y + h) return String(KEY_LABELS[r][c]);
    }
  return "";
}

// Shows the keypad and returns when the user presses GO with something typed.
void askForIp()
{
  String ip = piIp;
  drawKeypad(ip, "");
  bool wasDown = false;
  while (true)
  {
    int x, y;
    bool down = readTouch(x, y);
    if (down && !wasDown)                           // act once per press
    {
      String key = keyAt(x, y);
      if (key == "DEL")        { if (ip.length()) ip.remove(ip.length() - 1); }
      else if (key == "CLR")   { ip = ""; }
      else if (key == "GO")    { if (ip.length() >= 7) { piIp = ip; prefs.putString("ip", ip); return; } }
      else if (key.length() && ip.length() < 15) { ip += key; }
      drawIpBox(ip, ip.length() < 7 ? "type the full IP" : "");
    }
    wasDown = down;
    delay(20);
  }
}

// ---------------- WiFi + messages ----------------
void showMessage(const char* line1, const String& line2 = "")
{
  lcd.fillScreen(TFT_BLACK);
  lcd.setTextColor(TFT_WHITE, TFT_BLACK);
  lcd.setTextSize(3);
  lcd.setCursor(30, 180);
  lcd.print(line1);
  lcd.setTextSize(2);
  lcd.setCursor(30, 240);
  lcd.print(line2);
}

void connectWifi()
{
  showMessage("Connecting to WiFi...", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) delay(300);
  showMessage("WiFi connected", WiFi.localIP().toString());
  delay(700);
}

// ---------------- touch -> Pi ----------------
void sendTouch(int x, int y, bool rightClick)
{
  HTTPClient tap;
  String url = "http://" + piIp + ":" + String(PI_PORT) + "/touch?x=" + x + "&y=" + y;
  if (rightClick) url += "&b=right";
  tap.setTimeout(1500);
  if (tap.begin(url)) { tap.GET(); tap.end(); }
}

bool     pendingClick = false;
int      pendingX = 0, pendingY = 0;
bool     pendingRight = false;
bool     backToKeypad = false;

// Called often (also while a frame downloads) so quick taps are not missed.
void pollTouch()
{
  int x, y;
  bool down = readTouch(x, y);
  uint32_t now = millis();

  if (down && !ts.down)
  {
    ts.down = true; ts.since = now; ts.startX = x; ts.startY = y; ts.moved = false;
  }
  if (down)
  {
    ts.x = x; ts.y = y;
    if (abs(x - ts.startX) > 25 || abs(y - ts.startY) > 25) ts.moved = true;
    if (ts.startX < 90 && ts.startY < 60 && !ts.moved && now - ts.since > CORNER_HOLD_MS)
    { backToKeypad = true; ts.down = false; }
  }
  else if (ts.down)                                  // finger lifted
  {
    ts.down = false;
    if (!ts.moved && !(ts.startX < 90 && ts.startY < 60))
    {
      pendingClick = true;
      pendingX = ts.startX; pendingY = ts.startY;
      pendingRight = (now - ts.since) >= LONG_PRESS_MS;
    }
  }
}

// ---------------- setup / loop ----------------
void setup()
{
  Serial.begin(115200);

  // Find the touch chip address (0x14 or 0x5D depending on the board) before the display starts.
  Wire.begin(19, 20);
  uint8_t touchAddr = 0x14;
  Wire.beginTransmission(0x5D);
  if (Wire.endTransmission() == 0) touchAddr = 0x5D;
  Wire.end();
  {
    auto cfg = lcd._touch_instance.config();
    cfg.i2c_addr = touchAddr;
    lcd._touch_instance.config(cfg);
  }

  lcd.init();
  lcd.setBrightness(255);
  lcd.fillScreen(TFT_BLACK);

  frameBuf = (uint8_t*)ps_malloc(FRAME_BUF_SIZE);
  if (!frameBuf)
  {
    showMessage("Out of memory", "Set PSRAM to OPI PSRAM in the Arduino IDE");
    while (true) delay(1000);
  }

  prefs.begin("crowpanel", false);
  piIp = prefs.getString("ip", "192.168.1.");

  connectWifi();
  askForIp();
  frameHttp.setReuse(true);
  frameHttp.setTimeout(3000);
}

void loop()
{
  pollTouch();

  if (backToKeypad)
  {
    backToKeypad = false;
    askForIp();
    return;
  }

  if (pendingClick)
  {
    pendingClick = false;
    sendTouch(pendingX, pendingY, pendingRight);
  }

  if (WiFi.status() != WL_CONNECTED) connectWifi();

  String url = "http://" + piIp + ":" + String(PI_PORT) + "/screen.jpg";
  if (!frameHttp.begin(url)) { delay(300); return; }

  int code = frameHttp.GET();
  if (code == 200)
  {
    int length = frameHttp.getSize();
    if (length > 0 && length <= FRAME_BUF_SIZE)
    {
      WiFiClient* stream = frameHttp.getStreamPtr();
      size_t got = 0;
      uint32_t started = millis();
      while (got < (size_t)length && millis() - started < 3000)
      {
        size_t available = stream->available();
        if (available) got += stream->readBytes(frameBuf + got, min(available, (size_t)length - got));
        else           delay(1);
        pollTouch();
      }
      if (got == (size_t)length) lcd.drawJpg(frameBuf, got, 0, 0);
    }
  }
  else
  {
    showMessage("Cannot reach the Pi", url);
    delay(800);
  }
  frameHttp.end();
}
