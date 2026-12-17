// Bench-test firmware for an Arduino Nano V3/R3 clone.
// Reads four switches (D2-D5) and one HC-SR04 (TRIG D9, ECHO D10),
// reports JSON over USB serial, and displays computer guidance on an I2C OLED.
// This keeps the existing U8x8 SH1106 display driver.

#include <Arduino.h>
#include <U8x8lib.h>
#include <string.h>
#include <stdio.h>

U8X8_SH1106_128X64_NONAME_HW_I2C display(U8X8_PIN_NONE);  // A4 SDA, A5 SCL

const uint8_t SWITCH_PINS[] = {2, 3, 4, 5};
const uint8_t SWITCH_COUNT = sizeof(SWITCH_PINS) / sizeof(SWITCH_PINS[0]);
const uint8_t TRIG_PIN = 9;
const uint8_t ECHO_PIN = 10;
const uint32_t SAMPLE_PERIOD_MS = 100;
const unsigned long ECHO_TIMEOUT_US = 28000UL;
const float LANDING_CLOSE_CM = 10.0f;
const float LANDING_STABLE_RANGE_CM = 1.2f;
const uint32_t LANDING_STABLE_MS = 2000UL;
const uint32_t SWITCHES_DEBOUNCE_MS = 150UL;
const uint32_t ULTRASONIC_RELEASE_MS = 500UL;
const uint32_t LANDED_DISPLAY_GRACE_MS = 5000UL;

enum LandedReason : uint8_t { NOT_LANDED, ALL_SWITCHES, ULTRASONIC_STABLE };
LandedReason landedReason = NOT_LANDED;
LandedReason displayedLandedReason = NOT_LANDED;
bool switchesLanded = false;
bool ultrasonicLanded = false;
bool landedGraceActive = false;
uint32_t landedGraceStart = 0;
bool closeWindowActive = false;
uint32_t closeWindowStart = 0;
float closeWindowMin = 0.0f;
float closeWindowMax = 0.0f;
bool switchPressTimerActive = false;
bool switchReleaseTimerActive = false;
uint32_t switchPressStart = 0;
uint32_t switchReleaseStart = 0;
bool ultrasonicReleaseTimerActive = false;
uint32_t ultrasonicReleaseStart = 0;

char inputLine[64];
uint8_t inputLength = 0;
bool discardingLongLine = false;
char displayRows[8][17];

void initializeDisplayCache() {
  for (uint8_t row = 0; row < 8; ++row) {
    memset(displayRows[row], ' ', 16);
    displayRows[row][16] = '\0';
  }
}

void printLine(uint8_t row, const char *text) {
  char line[17];
  uint8_t i = 0;
  while (i < 16 && text[i] != '\0') {
    line[i] = text[i];
    ++i;
  }
  while (i < 16) line[i++] = ' ';
  line[16] = '\0';

  // Skip unchanged rows to reduce OLED redraws and visible flicker.
  if (strcmp(displayRows[row], line) == 0) return;
  display.drawString(0, row, line);
  memcpy(displayRows[row], line, sizeof(line));
}

void showHold(const char *reason) {
  printLine(0, "SKYDOCK GUIDE");
  printLine(1, "----------------");
  printLine(2, "");
  printLine(3, "HOLD POSITION");
  printLine(4, "");
  printLine(5, reason);
  printLine(6, "");
  printLine(7, "");
}

void showLanded() {
  printLine(0, "SKYDOCK STATUS");
  printLine(1, "----------------");
  printLine(2, "");
  printLine(3, "LANDED");
  if (displayedLandedReason == ALL_SWITCHES) {
    printLine(5, "ALL 4 SWITCHES");
  } else {
    printLine(5, "RANGE STABLE");
  }
  printLine(4, "");
  printLine(6, "");
  printLine(7, "");
}

void formatMove(const char *input, char *output, size_t outputSize) {
  if (outputSize == 0) return;
  output[0] = '\0';
  if (input == NULL || strcmp(input, "-") == 0) return;

  char copy[32];
  strncpy(copy, input, sizeof(copy) - 1);
  copy[sizeof(copy) - 1] = '\0';

  char *firstColon = strchr(copy, ':');
  if (firstColon == NULL) {
    strncpy(output, copy, outputSize - 1);
    output[outputSize - 1] = '\0';
    return;
  }

  *firstColon = '\0';
  char *distance = firstColon + 1;
  char *secondColon = strchr(distance, ':');
  if (secondColon != NULL) *secondColon = '\0';

  snprintf(output, outputSize, "%s %s mm", copy, distance);
}

void showGuidance(char *line) {
  // Landing and post-landing screens have priority over incoming camera text.
  if (landedReason != NOT_LANDED || landedGraceActive) return;

  if (strcmp(line, "HOLD") == 0) {
    showHold("Waiting for view");
    return;
  }

  if (strcmp(line, "CENTERED") == 0) {
    printLine(0, "SKYDOCK GUIDE");
    printLine(1, "----------------");
    printLine(2, "");
    printLine(3, "CENTERED");
    printLine(4, "");
    printLine(5, "HOLD POSITION");
    printLine(6, "");
    printLine(7, "");
    return;
  }

  if (strncmp(line, "GUIDE|", 6) != 0) {
    showHold("Bad camera data");
    return;
  }

  char *x = line + 6;
  char *separator = strchr(x, '|');
  if (separator == NULL) {
    showHold("Bad camera data");
    return;
  }
  *separator = '\0';
  char *y = separator + 1;

  char xText[32];
  char yText[32];
  formatMove(x, xText, sizeof(xText));
  formatMove(y, yText, sizeof(yText));

  printLine(0, "SKYDOCK GUIDE");
  printLine(1, "----------------");
  printLine(2, "MOVE DRONE:");
  printLine(3, "");
  printLine(4, "");
  printLine(5, "");
  printLine(6, "");
  printLine(7, "");

  if (xText[0] != '\0' && yText[0] != '\0') {
    printLine(4, xText);
    printLine(6, yText);
  } else if (xText[0] != '\0') {
    printLine(4, xText);
  } else if (yText[0] != '\0') {
    printLine(4, yText);
  } else {
    printLine(4, "HOLD POSITION");
  }
}

void readComputerMessages() {
  while (Serial.available() > 0) {
    const char c = (char)Serial.read();
    if (c == '\n') {
      if (!discardingLongLine && inputLength > 0) {
        inputLine[inputLength] = '\0';
        showGuidance(inputLine);
      }
      inputLength = 0;
      discardingLongLine = false;
    } else if (c != '\r' && !discardingLongLine) {
      if (inputLength < sizeof(inputLine) - 1) {
        inputLine[inputLength++] = c;
      } else {
        inputLength = 0;
        discardingLongLine = true;
      }
    }
  }
}

float readDistanceCm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(3);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  const unsigned long duration = pulseIn(ECHO_PIN, HIGH, ECHO_TIMEOUT_US);
  if (duration == 0) return -1.0f;
  return duration * 0.0343f / 2.0f;
}

bool allSwitchesPressed() {
  for (uint8_t i = 0; i < SWITCH_COUNT; ++i) {
    if (digitalRead(SWITCH_PINS[i]) != LOW) return false;
  }
  return true;
}

void updateLandingState(float distanceCm, uint32_t now) {
  if (allSwitchesPressed()) {
    switchReleaseTimerActive = false;
    if (!switchesLanded) {
      if (!switchPressTimerActive) {
        switchPressTimerActive = true;
        switchPressStart = now;
      } else if (now - switchPressStart >= SWITCHES_DEBOUNCE_MS) {
        switchesLanded = true;
      }
    }
  } else {
    switchPressTimerActive = false;
    if (switchesLanded) {
      if (!switchReleaseTimerActive) {
        switchReleaseTimerActive = true;
        switchReleaseStart = now;
      } else if (now - switchReleaseStart >= SWITCHES_DEBOUNCE_MS) {
        switchesLanded = false;
      }
    }
  }

  // The ultrasonic condition is live, not latched: a missing, far, or moving
  // target clears it. A 500 ms release delay filters brief bad readings.
  const bool closeReading = distanceCm >= 0.0f && distanceCm <= LANDING_CLOSE_CM;
  if (!closeReading) {
    closeWindowActive = false;
    if (ultrasonicLanded) {
      if (!ultrasonicReleaseTimerActive) {
        ultrasonicReleaseTimerActive = true;
        ultrasonicReleaseStart = now;
      } else if (now - ultrasonicReleaseStart >= ULTRASONIC_RELEASE_MS) {
        ultrasonicLanded = false;
      }
    }
  } else {
    ultrasonicReleaseTimerActive = false;
    if (!closeWindowActive) {
      closeWindowActive = true;
      closeWindowStart = now;
      closeWindowMin = distanceCm;
      closeWindowMax = distanceCm;
    } else {
      if (distanceCm < closeWindowMin) closeWindowMin = distanceCm;
      if (distanceCm > closeWindowMax) closeWindowMax = distanceCm;

      if (closeWindowMax - closeWindowMin > LANDING_STABLE_RANGE_CM) {
        closeWindowStart = now;
        closeWindowMin = distanceCm;
        closeWindowMax = distanceCm;
        ultrasonicLanded = false;
      } else if (now - closeWindowStart >= LANDING_STABLE_MS) {
        ultrasonicLanded = true;
      }
    }
  }

  LandedReason newReason = NOT_LANDED;
  if (switchesLanded) newReason = ALL_SWITCHES;
  else if (ultrasonicLanded) newReason = ULTRASONIC_STABLE;

  if (newReason != NOT_LANDED) {
    const bool shouldRefresh = landedReason == NOT_LANDED ||
                               landedGraceActive ||
                               newReason != landedReason;
    landedReason = newReason;
    displayedLandedReason = newReason;
    landedGraceActive = false;
    if (shouldRefresh) showLanded();
    return;
  }

  if (landedReason != NOT_LANDED) {
    landedReason = NOT_LANDED;
    landedGraceActive = true;
    landedGraceStart = now;
    showLanded();
    return;
  }

  if (landedGraceActive && now - landedGraceStart >= LANDED_DISPLAY_GRACE_MS) {
    landedGraceActive = false;
    showHold("Waiting for view");
  }
}

void sendSensorReadings(float distanceCm) {
  Serial.print(F("{\"distance_cm\":"));
  if (distanceCm < 0) Serial.print(F("null"));
  else Serial.print(distanceCm, 1);

  for (uint8_t i = 0; i < SWITCH_COUNT; ++i) {
    Serial.print(F(",\"sw"));
    Serial.print(SWITCH_PINS[i]);
    Serial.print(F("\":"));
    Serial.print(digitalRead(SWITCH_PINS[i]) == LOW ? 1 : 0);
  }
  Serial.print(F(",\"landed\":"));
  Serial.print(landedReason != NOT_LANDED ? 1 : 0);
  Serial.println(F("}"));
}

void setup() {
  Serial.begin(115200);

  pinMode(TRIG_PIN, OUTPUT);
  digitalWrite(TRIG_PIN, LOW);
  pinMode(ECHO_PIN, INPUT);

  for (uint8_t i = 0; i < SWITCH_COUNT; ++i) {
    pinMode(SWITCH_PINS[i], INPUT_PULLUP);
  }

  display.begin();
  display.setFont(u8x8_font_chroma48medium8_r);
  display.clearDisplay();
  initializeDisplayCache();
  showHold("Waiting for view");
}

void loop() {
  readComputerMessages();

  static uint32_t lastSample = 0;
  const uint32_t now = millis();
  if (now - lastSample >= SAMPLE_PERIOD_MS) {
    lastSample = now;
    const float distanceCm = readDistanceCm();
    updateLandingState(distanceCm, now);
    sendSensorReadings(distanceCm);
  }
}