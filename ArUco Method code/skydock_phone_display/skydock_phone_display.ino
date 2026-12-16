
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>

// Enter your Wi-Fi credentials
const char* WIFI_SSID = "JaydenOP";
const char* WIFI_PASSWORD = "soans2212";

// Microlevers
const uint8_t SWITCH_PINS[] = {14, 13, 25, 33};
const uint8_t SWITCH_COUNT = 4;

// HC-SR04
const uint8_t TRIG_PIN = 18;
const uint8_t ECHO_PIN = 19;

WebServer server(80);

String latestStatus =
    "{\"mode\":\"WAITING FOR LAPTOP\","
    "\"top\":\"No camera data\","
    "\"bottom\":\"No camera data\","
    "\"warning\":\"Connect laptop\"}";

unsigned long lastUpdateMs = 0;

float readDistanceCm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  unsigned long duration = pulseIn(ECHO_PIN, HIGH, 30000UL);

  if (duration == 0) return -1.0f;

  return duration * 0.0343f / 2.0f;
}

const char PAGE[] PROGMEM = R"HTML(
<!doctype html>
<html>
<head>
<title>SKYDOCK ESP32</title>
</head>
<body>
<h2>SKYDOCK ESP32 is running</h2>
<p>Use /status to retrieve sensor information.</p>
</body>
</html>
)HTML";

void handleRoot() {
  server.send_P(200, "text/html", PAGE);
}

void handleStatus() {
  String vision = latestStatus;

  if (millis() - lastUpdateMs > 2000) {
    vision =
      "{\"mode\":\"HOLD - CAMERA LINK LOST\","
      "\"top\":\"Stale\","
      "\"bottom\":\"Stale\","
      "\"warning\":\"No recent laptop update\"}";
  }

  float distance = readDistanceCm();

  String response = "{\"vision\":" + vision;
  response += ",\"distance_cm\":";
  response += distance < 0 ? "null" : String(distance, 1);

  response += ",\"switches\":[";

  for (uint8_t i = 0; i < SWITCH_COUNT; i++) {
    if (i > 0) response += ",";

    bool pressed = digitalRead(SWITCH_PINS[i]) == LOW;

    response += "{\"gpio\":";
    response += String(SWITCH_PINS[i]);
    response += ",\"pressed\":";
    response += pressed ? "true}" : "false}";
  }

  response += "]}";

  server.send(200, "application/json", response);
}

void handleUpdate() {
  if (!server.hasArg("plain") ||
      server.arg("plain").length() > 1800) {
    server.send(400, "text/plain", "Invalid JSON body");
    return;
  }

  latestStatus = server.arg("plain");
  lastUpdateMs = millis();

  server.send(200, "text/plain", "OK");
}

void setup() {
  Serial.begin(115200);

  for (uint8_t i = 0; i < SWITCH_COUNT; i++) {
    pinMode(SWITCH_PINS[i], INPUT_PULLUP);
  }

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  digitalWrite(TRIG_PIN, LOW);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting to hotspot");

  unsigned long start = millis();

  while (WiFi.status() != WL_CONNECTED &&
         millis() - start < 20000) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\nWi-Fi connection failed.");
    Serial.print("WiFi status code: ");
    Serial.println(WiFi.status());
    return;
  }

  Serial.println("\nWi-Fi connected!");
  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());

  if (MDNS.begin("skydock")) {
    Serial.println("Address: 172.17.138.242");
  }

  server.on("/", HTTP_GET, handleRoot);
  server.on("/status", HTTP_GET, handleStatus);
  server.on("/update", HTTP_POST, handleUpdate);

  server.begin();

  Serial.println("SKYDOCK server started.");
}

void loop() {
  if (WiFi.status() == WL_CONNECTED) {
    server.handleClient();
  }
}
