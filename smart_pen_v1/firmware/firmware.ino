#include <Arduino_LSM9DS1.h>
#include <ArduinoBLE.h>

const char* SERVICE_UUID =
  "19b10000-e8f2-537e-4f6c-d104768a1214";

const char* CHAR_UUID =
  "19b10001-e8f2-537e-4f6c-d104768a1214";

BLEService penService(SERVICE_UUID);

BLECharacteristic penData(
  CHAR_UUID,
  BLERead | BLENotify,
  21,
  true
);

// 2 bytes sequence + 18 bytes sensor readings
struct __attribute__((packed)) SensorPacket {
  uint16_t sequence;
  int16_t ax, ay, az;
  int16_t gx, gy, gz;
  int16_t mx, my, mz;
  bool pressed;
};

static_assert(sizeof(SensorPacket) == 21,
              "Incorrect packet size");

SensorPacket packet;

float ax = 0, ay = 0, az = 0;
float gx = 0, gy = 0, gz = 0;
float mx = 0, my = 0, mz = 0;

uint16_t sequence = 0;

unsigned long lastSend = 0;
unsigned long lastDebug = 0;

const unsigned long INTERVAL_US = 20000;

int16_t encode(float value, float scale) {
  float scaled = value * scale;

  scaled = constrain(
    scaled, -32768.0f, 32767.0f
  );

  return (int16_t)round(scaled);
}

int buttonPressed = 0;

void setup() {
  Serial.begin(115200);

  pinMode(3, INPUT_PULLDOWN); // DO NOT CHANGE: BUTTON PIN CONNECTED TO BUTTON TO 3.3V
  pinMode(4, INPUT_PULLDOWN); // DO NOT CHANGE: D3 SHORTED TO D4, CONNECTED TO BUTTON TO 3.3V

  if (!IMU.begin()) {
    Serial.println("IMU FAILED");
    while (1) {
      delay(1000);
    }
  }

  Serial.println("IMU READY");

  if (!BLE.begin()) {
    Serial.println("BLE FAILED");
    while (1) {
      delay(1000);
    }
  }

  BLE.setLocalName("SmartPenV1");
  BLE.setDeviceName("SmartPenV1");

  BLE.setAdvertisedService(penService);

  penService.addCharacteristic(penData);
  BLE.addService(penService);

  BLE.advertise();

  Serial.println("BLE READY");
  Serial.println("Advertising SmartPenV1");
}

void loop() {
  buttonPressed = digitalRead(3);

  BLE.poll();

  if (IMU.accelerationAvailable()) {
    IMU.readAcceleration(ax, ay, az);
  }

  if (IMU.gyroscopeAvailable()) {
    IMU.readGyroscope(gx, gy, gz);
  }

  if (IMU.magneticFieldAvailable()) {
    IMU.readMagneticField(mx, my, mz);
  }

  unsigned long now = micros();

  if (now - lastSend >= INTERVAL_US) {
    lastSend = now;

    packet.sequence = sequence++;

    // Acceleration: 0.0001 g resolution
    packet.ax = encode(ax, 10000);
    packet.ay = encode(ay, 10000);
    packet.az = encode(az, 10000);

    // Gyroscope: 0.1 degrees/sec resolution
    packet.gx = encode(gx, 10);
    packet.gy = encode(gy, 10);
    packet.gz = encode(gz, 10);

    // Magnetometer: 0.1 microtesla resolution
    packet.mx = encode(mx, 10);
    packet.my = encode(my, 10);
    packet.mz = encode(mz, 10);

    // Button pressed - Binary Boolean Value
    packet.pressed = buttonPressed;

    if (BLE.connected()) {
      penData.writeValue(
        (uint8_t*)&packet,
        sizeof(packet)
      );
    }
  }

  // USB debugging twice per second
  if (millis() - lastDebug >= 500) {
    lastDebug = millis();

    if (Serial) {
      Serial.print("BLE: ");
      Serial.print(
        BLE.connected() ? "CONNECTED" : "ADVERTISING"
      );

      Serial.print(" | ACC: ");
      Serial.print(ax, 4);
      Serial.print(", ");
      Serial.print(ay, 4);
      Serial.print(", ");
      Serial.println(az, 4);
    }
  }
}
