#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <math.h>
#include <string.h>
#include "model_data.h"
#include "benchmark_samples.h"

// First run with 96 KiB. Then reduce to measured usage plus 10-20% and retest.
#define ARENA_KIB 96
// Separate allocation-audit build. Do not use its timing/RAM as production numbers.
#define RECORD_ALLOCATIONS 0
#if RECORD_ALLOCATIONS
#include "tensorflow/lite/micro/recording_micro_interpreter.h"
#endif
alignas(16) static uint8_t arena[ARENA_KIB * 1024];
constexpr unsigned N = 100;
static uint32_t times_us[N];

void fail(const char* msg) {
  Serial.println(msg);
  while (true) delay(1000);
}
void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  Serial.println("Smart pen TFLite Micro benchmark");
  const tflite::Model* model = tflite::GetModel(kModelData);
  if (model->version() != TFLITE_SCHEMA_VERSION) fail("Schema mismatch");
  static tflite::AllOpsResolver resolver;
#if RECORD_ALLOCATIONS
  static tflite::RecordingMicroInterpreter runner(model, resolver, arena, sizeof(arena));
#else
  static tflite::MicroInterpreter runner(model, resolver, arena, sizeof(arena));
#endif
  uint32_t t = micros();
  if (runner.AllocateTensors() != kTfLiteOk) fail("AllocateTensors failed: check operator/version error and arena size");
  uint32_t alloc_us = micros() - t;
  TfLiteTensor* input = runner.input(0);
  TfLiteTensor* output = runner.output(0);
  if (!input || !output || input->bytes != kSampleBytes ||
      output->bytes != kOutputCount * (kInt8 ? sizeof(int8_t) : sizeof(float)) ||
      input->type != (kInt8 ? kTfLiteInt8 : kTfLiteFloat32) || output->type != input->type) fail("Tensor mismatch");
  Serial.print("model_bytes: "); Serial.println(sizeof(kModelData));
  Serial.print("arena_reserved_bytes: "); Serial.println(sizeof(arena));
  Serial.print("arena_used_after_allocate_bytes: "); Serial.println(runner.arena_used_bytes());
  Serial.print("input_bytes: "); Serial.println(input->bytes);
  Serial.print("output_bytes: "); Serial.println(output->bytes);
  Serial.print("allocate_ms: "); Serial.println(alloc_us/1000.0,3);
  // Replay recorded normalized windows, prequantized on host if needed.
  for (unsigned j=0;j<5;j++) {
    memcpy(input->data.raw,kSamples+(j%kSampleCount)*kSampleBytes,kSampleBytes);
    if (runner.Invoke()!=kTfLiteOk) fail("Warmup Invoke failed");
  }
  Serial.print("arena_used_after_invoke_bytes: "); Serial.println(runner.arena_used_bytes());
#if RECORD_ALLOCATIONS
  runner.GetMicroAllocator().PrintAllocations();
#endif
  double sq=0; float max_error=0; uint64_t sum=0; unsigned misses=0;
  for (unsigned j=0;j<N;j++) {
    unsigned k=j%kSampleCount;
    memcpy(input->data.raw,kSamples+k*kSampleBytes,kSampleBytes);
    t=micros();
    TfLiteStatus status=runner.Invoke();
    uint32_t elapsed=micros()-t;
    if (status!=kTfLiteOk) fail("Invoke failed");
    times_us[j]=elapsed; sum+=elapsed; if(elapsed>=50000) misses++;
    for (unsigned i=0;i<kOutputCount;i++) {
      float y=kInt8 ? (int(output->data.int8[i])-output->params.zero_point)*output->params.scale : output->data.f[i];
      float err=fabsf(y*kOutputScale[i%2]-kExpectedMm[k*kOutputCount+i]);
      sq+=double(err)*err; if(err>max_error) max_error=err;
    }
  }
  for (unsigned i=1;i<N;i++) {
    uint32_t v=times_us[i]; unsigned j=i;
    while(j && times_us[j-1]>v) {times_us[j]=times_us[j-1];j--;}
    times_us[j]=v;
  }
  double mean=double(sum)/N;
  Serial.print("mean_ms: "); Serial.println(mean/1000.,3);
  Serial.print("min_ms: "); Serial.println(times_us[0]/1000.,3);
  Serial.print("median_ms: "); Serial.println((times_us[49]+times_us[50])/2000.,3);
  Serial.print("p95_ms: "); Serial.println(times_us[94]/1000.,3);
  Serial.print("max_ms: "); Serial.println(times_us[N-1]/1000.,3);
  Serial.print("deadline_misses_of_100: "); Serial.println(misses);
  Serial.print("invoke_only_hz: "); Serial.println(mean>0?1000000./mean:0.,2);
  Serial.print("host_tflite_output_rmse_mm: "); Serial.println(sqrt(sq/(N*kOutputCount)),6);
  Serial.print("host_tflite_max_output_error_mm: "); Serial.println(max_error,6);
  Serial.println("Done. Timing excludes IMU, normalization, input copy, output handling and BLE.");
}
void loop() { delay(1000); }
