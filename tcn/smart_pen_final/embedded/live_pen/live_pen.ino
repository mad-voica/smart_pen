
#include <Arduino.h>
#include <Arduino_LSM9DS1.h>
#include <ArduinoBLE.h>
#include <Chirale_TensorFlowLite.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include <mbed.h>
#include <cmath>
#include <cstring>
#include <atomic>
#include "model_data.h"


// ============================================================
// MODEL NORMALIZATION
// ============================================================

constexpr float FEATURE_MEAN[10] = {
  -0.921346545f, -0.204801932f, 0.327904254f,
  4.88041306f, 0.963082552f, 1.71317065f,
  52.886692f, 29.181284f, -15.4000797f,
  0.850140095f
};

constexpr float FEATURE_STD[10] = {
  0.0954308137f, 0.134537831f, 0.123472877f,
  19.2890282f, 33.9147415f, 19.5368767f,
  63.0437622f, 58.0454483f, 36.9569855f,
  0.356935441f
};

constexpr float SENSOR_GAIN[9] = {
  1, 1, 1, 1, 1, 1, 1, 1, 1
};

constexpr float SENSOR_OFFSET[9] = {
  0, 0, 0, 0, 0, 0, 0, 0, 0
};

constexpr uint8_t AXIS_ORDER[9] = {
  0, 1, 2, 3, 4, 5, 6, 7, 8
};


// ============================================================
// DIGITAL BUTTON
// ============================================================

// DO NOT CHANGE:
// D3 connected to button to 3.3V.
// D3 shorted to D4.
// Both pins MUST remain INPUT_PULLDOWN.

constexpr int CONTACT_PIN = 3;
constexpr int CONTACT_AUX_PIN = 4;


// ============================================================
// MOTION FILTERING
// ============================================================

// These are motion thresholds, NOT pressure thresholds.

constexpr bool ENABLE_STATIONARY_DETECTION = true;
constexpr bool ENABLE_DEADBAND = false;

constexpr float ACC_CHANGE_THRESHOLD = 0.025f;
constexpr float ACC_GRAVITY_TOLERANCE = 0.08f;
constexpr float GYRO_THRESHOLD = 5.0f;

constexpr unsigned STATIONARY_SAMPLES = 10;

constexpr int PEN_UP_DEADBAND = 4;
constexpr int PEN_DOWN_DEADBAND = 1;
// ============================================================
// QUANTIZATION
// ============================================================

constexpr float INPUT_SCALE = 0.171116233f;
constexpr int INPUT_ZERO = 8;

constexpr float OUTPUT_QUANT_SCALE = 0.0326555111f;
constexpr int OUTPUT_ZERO = 11;


// ============================================================
// TCN CONFIGURATION
// ============================================================

constexpr uint32_t PERIOD_US = 10000;

constexpr int WINDOW = 144;
constexpr int FEATURES = 10;
constexpr int HOP = 5;
constexpr int LOOKAHEAD = 30;
constexpr int RING = 256;

constexpr size_t ARENA_BYTES = 96 * 1024;

alignas(16) static uint8_t arena[ARENA_BYTES];

static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

static tflite::AllOpsResolver resolver;


// ============================================================
// BLE
// ============================================================

constexpr char SERVICE_UUID[] =
  "19b10000-e8f2-537e-4f6c-d104768a1214";

constexpr char PRED_UUID[] =
  "19b10002-e8f2-537e-4f6c-d104768a1214";

BLEService service(SERVICE_UUID);

BLECharacteristic predictions(
  PRED_UUID,
  BLERead | BLENotify,
  20,
  true
);

bool bleReady = false;


// ============================================================
// SENSOR BUFFER
// ============================================================

struct Sample {
  int8_t q[FEATURES];
  uint8_t down;
  bool stationary;
};

static Sample ring[RING];
static Sample window[WINDOW];

static rtos::Mutex ringMutex;
static rtos::Thread sensorThread(osPriorityHigh, 4096);

static uint32_t latest = 0;
static unsigned valid = 0;
static bool haveSample = false;


// ============================================================
// DIAGNOSTICS
// ============================================================

static std::atomic<uint32_t> sampleCounter(0);
static std::atomic<uint32_t> missedCounter(0);
static std::atomic<uint32_t> magCounter(0);
static std::atomic<uint32_t> contactCounter(0);
static std::atomic<uint32_t> stationaryCounter(0);
static std::atomic<uint32_t> usbDrops(0);

static uint32_t inferCounter = 0;
static uint32_t skippedCounter = 0;
static uint32_t maxInvokeUs = 0;
static uint32_t bleDrops = 0;

static uint32_t stationarySuppressed = 0;
static uint32_t deadbandSuppressed = 0;


// ============================================================
// USB TRANSMISSION
// ============================================================

static rtos::Thread usbThread(osPriorityNormal, 4096);
static rtos::Mutex usbMutex;

constexpr unsigned USB_QUEUE = 32;

static uint8_t usbQueue[USB_QUEUE][20];

static unsigned usbHead = 0;
static unsigned usbTail = 0;
static unsigned usbCount = 0;

static bool haveNext = false;
static bool discontinuity = true;
static uint32_t nextEnd = 0;


// ============================================================
// INITIALIZATION
// ============================================================

static void fail(const char* why) {

  while (true) {

    if (Serial) Serial.println(why);

    digitalWrite(LED_BUILTIN, HIGH);
    delay(200);

    digitalWrite(LED_BUILTIN, LOW);
    delay(800);
  }
}


static void initModel() {

  const tflite::Model* m =
    tflite::GetModel(kModelData);

  if (m->version() != TFLITE_SCHEMA_VERSION) {
    fail("ERR: TFLite schema mismatch");
  }

  static tflite::MicroInterpreter runner(
    m, resolver, arena, sizeof(arena)
  );

  interpreter = &runner;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    fail("ERR: AllocateTensors failed");
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  if (
    input->type != kTfLiteInt8 ||
    output->type != kTfLiteInt8 ||
    input->dims->size != 3 ||
    input->dims->data[0] != 1 ||
    input->dims->data[1] != WINDOW ||
    input->dims->data[2] != FEATURES ||
    output->dims->size != 3 ||
    output->dims->data[0] != 1 ||
    output->dims->data[1] != HOP ||
    output->dims->data[2] != 2
  ) {
    fail("ERR: incorrect model tensors");
  }

  if (
    input->params.zero_point != INPUT_ZERO ||
    output->params.zero_point != OUTPUT_ZERO ||
    fabsf(input->params.scale - INPUT_SCALE)
      > INPUT_SCALE * 1e-5f ||
    fabsf(output->params.scale - OUTPUT_QUANT_SCALE)
      > OUTPUT_QUANT_SCALE * 1e-5f
  ) {
    fail("ERR: model/config mismatch");
  }
}


// ============================================================
// QUANTIZE INPUT
// ============================================================

static int8_t quantize(float v) {

  float q = v / INPUT_SCALE + INPUT_ZERO;

  if (q >= 127.0f) return 127;
  if (q <= -128.0f) return -128;

  return (int8_t)lroundf(q);
}


// ============================================================
// SENSOR ACQUISITION THREAD
// ============================================================

static void acquire() {

  float raw[9] = {0};

  bool ready[3] = {false, false, false};

  float previousAcc[3] = {0, 0, 0};

  bool havePreviousAcc = false;

  unsigned stationaryCount = 0;

  uint32_t tick = micros();
  uint32_t seq = 0;

  constexpr float ACC_CHANGE_LIMIT =
    ACC_CHANGE_THRESHOLD * ACC_CHANGE_THRESHOLD;

  constexpr float GYRO_LIMIT =
    GYRO_THRESHOLD * GYRO_THRESHOLD;

  constexpr float GRAVITY_MIN =
    (1.0f - ACC_GRAVITY_TOLERANCE) *
    (1.0f - ACC_GRAVITY_TOLERANCE);

  constexpr float GRAVITY_MAX =
    (1.0f + ACC_GRAVITY_TOLERANCE) *
    (1.0f + ACC_GRAVITY_TOLERANCE);

  while (true) {

    int32_t wait = (int32_t)(tick - micros());

    if (wait > 0) {

      rtos::ThisThread::sleep_for(
        std::chrono::milliseconds(1)
      );

      continue;
    }

    uint32_t late = micros() - tick;
    uint32_t missed = late / PERIOD_US;

    if (missed) {

      seq += missed;
      tick += missed * PERIOD_US;

      missedCounter.fetch_add(missed);

      stationaryCount = 0;
      havePreviousAcc = false;
    }

    tick += PERIOD_US;

    float a, b, c;

    // Accelerometer
    if (
      IMU.accelerationAvailable() &&
      IMU.readAcceleration(a, b, c)
    ) {
      raw[0] = a;
      raw[1] = b;
      raw[2] = c;

      ready[0] = true;
    }

    // Gyroscope
    if (
      IMU.gyroscopeAvailable() &&
      IMU.readGyroscope(a, b, c)
    ) {
      raw[3] = a;
      raw[4] = b;
      raw[5] = c;

      ready[1] = true;
    }

    // Magnetometer
    if (
      IMU.magneticFieldAvailable() &&
      IMU.readMagneticField(a, b, c)
    ) {
      raw[6] = a;
      raw[7] = b;
      raw[8] = c;

      ready[2] = true;

      magCounter.fetch_add(1);
    }

    // DIGITAL button:
    // Released = 0
    // Pressed = 1

    uint8_t down =
      (digitalRead(CONTACT_PIN) == HIGH);

    if (ready[0] && ready[1] && ready[2]) {

      Sample s;

      // Normalize and quantize unmodified IMU values.

      for (int j = 0; j < 9; j++) {

        float f =
          raw[AXIS_ORDER[j]] * SENSOR_GAIN[j]
          + SENSOR_OFFSET[j];

        s.q[j] = quantize(
          (f - FEATURE_MEAN[j]) / FEATURE_STD[j]
        );
      }

      // Tenth input feature is the binary button.
      s.q[9] = quantize(
        ((float)down - FEATURE_MEAN[9])
        / FEATURE_STD[9]
      );

      s.down = down;


      // ------------------------------------------------------
      // STATIONARY DETECTION
      // ------------------------------------------------------

      float dax = raw[0] - previousAcc[0];
      float day = raw[1] - previousAcc[1];
      float daz = raw[2] - previousAcc[2];

      float accChangeSquared =
        dax*dax + day*day + daz*daz;

      float accMagnitudeSquared =
        raw[0]*raw[0] +
        raw[1]*raw[1] +
        raw[2]*raw[2];

      float gyroMagnitudeSquared =
        raw[3]*raw[3] +
        raw[4]*raw[4] +
        raw[5]*raw[5];

      bool still =
        havePreviousAcc &&
        !missed &&
        accChangeSquared <= ACC_CHANGE_LIMIT &&
        accMagnitudeSquared >= GRAVITY_MIN &&
        accMagnitudeSquared <= GRAVITY_MAX &&
        gyroMagnitudeSquared <= GYRO_LIMIT;

      if (still) {

        if (stationaryCount < STATIONARY_SAMPLES) {
          ++stationaryCount;
        }

      } else {

        stationaryCount = 0;
      }

      s.stationary =
        ENABLE_STATIONARY_DETECTION &&
        stationaryCount >= STATIONARY_SAMPLES;

      previousAcc[0] = raw[0];
      previousAcc[1] = raw[1];
      previousAcc[2] = raw[2];

      havePreviousAcc = true;


      // ------------------------------------------------------
      // STORE SAMPLE
      // ------------------------------------------------------

      ringMutex.lock();

      if (
        missed ||
        !haveSample ||
        seq != latest + 1
      ) {
        valid = 0;
      }

      ring[seq % RING] = s;

      latest = seq;
      haveSample = true;

      if (valid < RING) ++valid;

      ringMutex.unlock();

      sampleCounter.fetch_add(1);
      contactCounter.fetch_add(down);

      if (s.stationary) {
        stationaryCounter.fetch_add(1);
      }
    }

    ++seq;
  }
}


// ============================================================
// PACKET ENCODING
// ============================================================

static uint8_t crc8(const uint8_t* p, int n) {

  uint8_t crc = 0;

  for (int i = 0; i < n; i++) {

    crc ^= p[i];

    for (int j = 0; j < 8; j++) {

      crc = (crc & 0x80)
        ? (uint8_t)((crc << 1) ^ 0x07)
        : (uint8_t)(crc << 1);
    }
  }

  return crc;
}


static void put16(uint8_t* p, uint16_t n) {

  p[0] = n & 255;
  p[1] = n >> 8;
}


static void put32(uint8_t* p, uint32_t n) {

  for (int i = 0; i < 4; i++) {
    p[i] = (n >> (8 * i)) & 255;
  }
}


static void makeHeader(
  uint8_t* p,
  uint8_t flags,
  uint32_t seq
) {

  memset(p, 0, 20);

  p[0] = 0xA5;
  p[1] = 0x5A;
  p[2] = 1;
  p[3] = flags;

  put32(p + 4, seq);
}


// ============================================================
// USB TRANSMISSION THREAD
// ============================================================

static void usbWriter() {

  uint8_t p[20];

  while (true) {

    bool queued = false;

    usbMutex.lock();

    if (usbCount) {

      memcpy(p, usbQueue[usbTail], 20);

      usbTail = (usbTail + 1) % USB_QUEUE;

      --usbCount;

      queued = true;
    }

    usbMutex.unlock();

    if (queued) {

      if (!Serial || Serial.write(p, 20) != 20) {
        usbDrops.fetch_add(1);
      }

    } else {

      rtos::ThisThread::sleep_for(
        std::chrono::milliseconds(2)
      );
    }
  }
}


// ============================================================
// USB AND BLE TRANSMISSION
// ============================================================

static void transmit(uint8_t* p) {

  p[19] = crc8(p, 19);

  if (Serial) {

    usbMutex.lock();

    if (usbCount == USB_QUEUE) {

      usbTail = (usbTail + 1) % USB_QUEUE;

      --usbCount;

      usbDrops.fetch_add(1);
    }

    memcpy(usbQueue[usbHead], p, 20);

    usbHead = (usbHead + 1) % USB_QUEUE;

    ++usbCount;

    usbMutex.unlock();
  }

  if (bleReady && predictions.subscribed()) {

    if (!predictions.writeValue(p, 20)) {

      ++bleDrops;
    }
  }
}


// ============================================================
// OBTAIN TCN INPUT WINDOW
// ============================================================

static bool snapshot(uint32_t& end) {

  ringMutex.lock();

  if (!haveSample || valid < WINDOW) {

    haveNext = false;
    discontinuity = true;

    ringMutex.unlock();

    return false;
  }

  if (!haveNext) {

    nextEnd = latest;
    haveNext = true;
  }

  if ((int32_t)(latest - nextEnd) < 0) {

    ringMutex.unlock();

    return false;
  }

  uint32_t age = latest - nextEnd;

  uint32_t allowedAge =
    (uint32_t)(valid - WINDOW);

  if (allowedAge > HOP) {

    allowedAge = HOP;
  }

  if (age > allowedAge) {

    uint32_t skip =
      (age - allowedAge + HOP - 1) / HOP;

    if (skip * HOP > age) {

      ringMutex.unlock();

      return false;
    }

    skippedCounter += skip;

    nextEnd += skip * HOP;

    discontinuity = true;
  }

  end = nextEnd;

  for (int j = 0; j < WINDOW; j++) {

    window[j] =
      ring[(end - (WINDOW - 1) + j) % RING];
  }

  nextEnd += HOP;

  ringMutex.unlock();

  return true;
}


// ============================================================
// TCN INFERENCE AND DRIFT FILTERING
// ============================================================

static void infer(uint32_t end) {

  // Copy normalized and quantized sensor inputs.
  for (int i = 0; i < WINDOW; i++) {

    memcpy(
      input->data.int8 + i * FEATURES,
      window[i].q,
      FEATURES
    );
  }

  // Run TCN inference.
  uint32_t t = micros();

  TfLiteStatus ok = interpreter->Invoke();

  uint32_t elapsed = micros() - t;

  if (elapsed > maxInvokeUs) {

    maxInvokeUs = elapsed;
  }

  if (ok != kTfLiteOk) {

    ++skippedCounter;

    discontinuity = true;

    return;
  }

  ++inferCounter;

  // Synchronize contact and stationary state
  // with the delayed TCN predictions.

  const int first = WINDOW - LOOKAHEAD - HOP;

  uint8_t p[20];

  makeHeader(
    p,
    discontinuity ? 1 : 0,
    end - LOOKAHEAD - HOP + 1
  );

  for (int i = 0; i < HOP; i++) {

    const Sample& target = window[first + i];

    int qx = (int)output->data.int8[2*i];
    int qy = (int)output->data.int8[2*i + 1];

    // Center INT8 predictions around physical zero.

    int dx = qx - OUTPUT_ZERO;
    int dy = qy - OUTPUT_ZERO;

    // Different deadbands for writing and hovering.
    // Preserve smaller movements while writing.

    int deadband = target.down
      ? PEN_DOWN_DEADBAND
      : PEN_UP_DEADBAND;

    bool smallMotion =
      ENABLE_DEADBAND &&
      dx*dx + dy*dy <= deadband*deadband;

    bool stationary =
      ENABLE_STATIONARY_DETECTION &&
      target.stationary;

    // Suppress stationary drift regardless of
    // whether the button is pressed or released.

    if (stationary) {

      qx = OUTPUT_ZERO;
      qy = OUTPUT_ZERO;

      ++stationarySuppressed;

    } else if (smallMotion) {

      qx = OUTPUT_ZERO;
      qy = OUTPUT_ZERO;

      ++deadbandSuppressed;
    }

    // Quantized zero = 11, NOT integer zero.

    p[8 + 2*i] = (uint8_t)qx;
    p[9 + 2*i] = (uint8_t)qy;

    // Preserve original binary button state.

    if (target.down) {

      p[18] |= 1 << i;
    }
  }

  transmit(p);

  discontinuity = false;
}



// ============================================================
// DIAGNOSTICS
// ============================================================

static uint16_t cap16(uint32_t n) {

  return n > 65535
    ? 65535
    : (uint16_t)n;
}


static void stats() {

  static uint32_t prev = 0;

  uint32_t now = millis();

  if (now - prev < 1000) return;

  prev = now;

  uint32_t seq;

  ringMutex.lock();
  seq = latest;
  ringMutex.unlock();

  uint8_t p[20];

  // Performance diagnostics

  makeHeader(p, 0x80, seq);

  uint32_t rows = sampleCounter.exchange(0);

  put16(p + 8, cap16(rows));

  put16(
    p + 10,
    cap16(missedCounter.exchange(0))
  );

  put16(p + 12, cap16(inferCounter));
  put16(p + 14, cap16(maxInvokeUs / 100));

  put16(
    p + 16,
    cap16(magCounter.exchange(0))
  );

  uint32_t drops =
    skippedCounter +
    usbDrops.exchange(0) +
    bleDrops;

  p[18] = (uint8_t)(
    drops > 255 ? 255 : drops
  );

  inferCounter = 0;
  skippedCounter = 0;
  maxInvokeUs = 0;
  bleDrops = 0;

  transmit(p);


  // Contact and filtering diagnostics.
  // Uses previously unused bytes in the same
  // 20-byte diagnostic packet.

  makeHeader(p, 0x81, seq);

  put16(p + 8, cap16(rows));

  put16(
    p + 10,
    cap16(contactCounter.exchange(0))
  );

  p[12] = (uint8_t)(
    digitalRead(CONTACT_PIN) == HIGH
  );

  put16(
    p + 13,
    cap16(stationaryCounter.exchange(0))
  );

  put16(
    p + 15,
    cap16(stationarySuppressed)
  );

  put16(
    p + 17,
    cap16(deadbandSuppressed)
  );

  stationarySuppressed = 0;
  deadbandSuppressed = 0;

  transmit(p);
}


// ============================================================
// SETUP
// ============================================================

void setup() {

  pinMode(LED_BUILTIN, OUTPUT);
  // DO NOT CHANGE THESE TWO LINES.
  pinMode(3, INPUT_PULLDOWN);
  pinMode(4, INPUT_PULLDOWN);

  Serial.begin(115200);

  
  if (!IMU.begin()) {

    fail("ERR: LSM9DS1 initialization failed");
  }

  initModel();

  if (BLE.begin()) {

    BLE.setLocalName("SmartPenTCN");
    BLE.setDeviceName("SmartPenTCN");

    BLE.setAdvertisedService(service);

    service.addCharacteristic(predictions);
    BLE.addService(service);

    BLE.advertise();

    bleReady = true;
  }

  if (
    usbThread.start(
      mbed::callback(usbWriter)
    ) != osOK
  ) {

    fail("ERR: USB writer thread start");
  }

  if (
    sensorThread.start(
      mbed::callback(acquire)
    ) != osOK
  ) {

    fail("ERR: sampler thread start");
  }
}


// ============================================================
// MAIN LOOP
// ============================================================

void loop() {

  if (bleReady) BLE.poll();

  uint32_t end;

  if (snapshot(end)) {

    infer(end);
  }

  stats();

  if (bleReady) BLE.poll();

  delay(1);
}
