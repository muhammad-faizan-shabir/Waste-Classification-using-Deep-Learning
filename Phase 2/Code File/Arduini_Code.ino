#include <Servo.h>

// ── Pin Definitions ───────────────────────────────────────────────────────────
#define TRIG_PIN  9
#define ECHO_PIN  10
#define SERVO_PIN 6

Servo myServo;

// ── State ─────────────────────────────────────────────────────────────────────
bool waitingForCommand = false;   // true = object detected, waiting for Pi command
bool busy             = false;   // true = servo is moving, block sensor

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(9600);

  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  myServo.attach(SERVO_PIN);
  myServo.write(90);            // neutral position at startup
  delay(500);

  Serial.println("READY");      // tell Pi we are ready
}

// ── Ultrasonic Distance ────────────────────────────────────────────────────────
float getDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 30000); // 30ms timeout
  if (duration == 0) return 999.0;                // timeout → no object

  float distance = (duration * 0.0343) / 2.0;
  return distance;
}

// ── Servo Actions ─────────────────────────────────────────────────────────────
void servoOrganic() {
  myServo.write(20);
  delay(1500);                  // hold position
  myServo.write(90);            // return to neutral
  delay(600);
}

void servoInorganic() {
  myServo.write(160);
  delay(1500);                  // hold position
  myServo.write(90);            // return to neutral
  delay(600);
}

// ── Main Loop ─────────────────────────────────────────────────────────────────
void loop() {

  // ── If busy (servo moving), ignore everything ──────────────────────────────
  if (busy) return;

  // ── Check for incoming command from Pi ────────────────────────────────────
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();

    if (command == "ORGANIC") {
      busy = true;
      waitingForCommand = false;
      servoOrganic();
      Serial.println("DONE");   // tell Pi servo is done
      busy = false;

    } else if (command == "INORGANIC") {
      busy = true;
      waitingForCommand = false;
      servoInorganic();
      Serial.println("DONE");   // tell Pi servo is done
      busy = false;

    } else if (command == "PING") {
      Serial.println("PONG");   // heartbeat check

    } else if (command == "RESET") {
      waitingForCommand = false;
      busy = false;
      myServo.write(90);
      Serial.println("RESET_OK");
    }

    return;                     // process one command per loop
  }

  // ── If waiting for command, don't read sensor ──────────────────────────────
  if (waitingForCommand) return;

  // ── Read ultrasonic sensor ─────────────────────────────────────────────────
  float dist = getDistance();

  if (dist <= 20.0) {
    // Object detected — tell Pi and wait for command
    waitingForCommand = true;
    Serial.print("DETECTED:");
    Serial.println(dist);       // e.g. "DETECTED:14.3"
  }

  delay(200);                   // check sensor every 200ms
}