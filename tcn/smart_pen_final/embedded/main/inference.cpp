#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include "esp_timer.h"
#include "esp_log.h"
#include "driver/uart.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"

namespace {
constexpr int W=64, F=10, H=5;
constexpr size_t ARENA=80*1024;
alignas(16) static uint8_t arena[ARENA];
static float history[W][F];
static tflite::MicroInterpreter* runner;
static unsigned count=0;
constexpr uart_port_t PORT=UART_NUM_1;
// Set to 1 for an isolated synthetic inference benchmark.
constexpr bool BENCHMARK=true;
// Example pins valid on both chips; confirm board pinout before wiring.
#if CONFIG_IDF_TARGET_ESP32C6
constexpr int TX=16, RX=17;
#else
constexpr int TX=17, RX=16;
#endif
constexpr char TAG[]="smart_pen";

bool init_model(){
    auto model=tflite::GetModel(model_data);
    if(model->version()!=TFLITE_SCHEMA_VERSION) return false;
    // Register common built-ins emitted by Keras Conv1D and dilated convolutions.
    // If allocation reports a missing operator, add it using export.py's operator list.
    static tflite::MicroMutableOpResolver<16> ops;
    ops.AddConv2D(); ops.AddFullyConnected(); ops.AddReshape();
    ops.AddExpandDims(); ops.AddSqueeze(); ops.AddStridedSlice();
    ops.AddSpaceToBatchNd(); ops.AddBatchToSpaceNd(); ops.AddPad();
    ops.AddQuantize(); ops.AddDequantize(); ops.AddRelu(); ops.AddTranspose();
    static tflite::MicroInterpreter interpreter(model,ops,arena,ARENA);
    runner=&interpreter;
    if(runner->AllocateTensors()!=kTfLiteOk) return false;
    auto in=runner->input(0); auto out=runner->output(0);
    if(in->type!=kTfLiteInt8 || out->type!=kTfLiteInt8 || in->bytes!=W*F || out->bytes!=H*2) return false;
    ESP_LOGI(TAG,"Arena used: %u bytes",(unsigned)runner->arena_used_bytes());
    return true;
}

bool push(const float* sample,float result[H][2],int64_t& elapsed){
    if(count==0) for(auto& row:history) memcpy(row,sample,F*sizeof(float));
    else { memmove(history[0],history[1],(W-1)*F*sizeof(float)); memcpy(history[W-1],sample,F*sizeof(float)); }
    if(++count%H) return false;
    auto in=runner->input(0);
    auto start=esp_timer_get_time();
    for(int t=0;t<W;t++) for(int j=0;j<F;j++){
        float v=(history[t][j]-input_mean[j])/input_std[j];
        float q=roundf(v/in->params.scale)+in->params.zero_point;
        in->data.int8[t*F+j]=(int8_t)fmaxf(-128,fminf(127,q));
    }
    if(runner->Invoke()!=kTfLiteOk){ ESP_LOGE(TAG,"Invoke failed"); return false; }
    auto out=runner->output(0);
    for(int t=0;t<H;t++) for(int j=0;j<2;j++) result[t][j]=(out->data.int8[t*2+j]-out->params.zero_point)*out->params.scale*output_scale[j];
    elapsed=esp_timer_get_time()-start; return true;
}
}

extern "C" void app_main(){
    if(!init_model()){ ESP_LOGE(TAG,"Model initialization failed; inspect operators/arena"); return; }
    float sample[F], result[H][2]; int64_t elapsed;
    if(BENCHMARK){
        // Synthetic inputs test runtime only, not trajectory accuracy.
        for(int i=0;i<100;i++){
            for(int j=0;j<F;j++) sample[j]=input_mean[j]+input_std[j]*sinf(0.1f*i+j);
            if(push(sample,result,elapsed)) ESP_LOGI(TAG,"Inference + preprocessing: %.3f ms",elapsed/1000.0);
        }
        return;
    }
    uart_config_t config{}; config.baud_rate=230400; config.data_bits=UART_DATA_8_BITS; config.parity=UART_PARITY_DISABLE; config.stop_bits=UART_STOP_BITS_1; config.flow_ctrl=UART_HW_FLOWCTRL_DISABLE; config.source_clk=UART_SCLK_DEFAULT;
    ESP_ERROR_CHECK(uart_param_config(PORT,&config)); ESP_ERROR_CHECK(uart_set_pin(PORT,TX,RX,UART_PIN_NO_CHANGE,UART_PIN_NO_CHANGE)); ESP_ERROR_CHECK(uart_driver_install(PORT,4096,0,0,nullptr,0));
    // Protocol: one CSV line of ten already calibrated sensor values per sample.
    // Response: D,dx0,dy0,...,dx4,dy4 followed by newline every fifth sample.
    char line[256]; size_t len=0; bool overflow=false;
    while(true){
        uint8_t ch; if(uart_read_bytes(PORT,&ch,1,pdMS_TO_TICKS(100))!=1) continue;
        if(ch!='\n'){ if(len<sizeof(line)-1) line[len++]=ch; else overflow=true; continue; }
        line[len]=0; len=0; if(overflow){overflow=false;count=0;continue;}
        int n=sscanf(line,"%f,%f,%f,%f,%f,%f,%f,%f,%f,%f",&sample[0],&sample[1],&sample[2],&sample[3],&sample[4],&sample[5],&sample[6],&sample[7],&sample[8],&sample[9]);
        bool valid=n==F; if(valid) for(float v:sample) if(!std::isfinite(v)) valid=false;
        if(!valid){count=0;continue;}
        if(push(sample,result,elapsed)){
            char reply[256]; int used=snprintf(reply,sizeof(reply),"D");
            for(auto& pair:result) for(float v:pair) used+=snprintf(reply+used,sizeof(reply)-used,",%.7g",v);
            reply[used++]='\n'; uart_write_bytes(PORT,reply,used);
            if(elapsed>30000) ESP_LOGW(TAG,"Inference exceeded 30 ms target");
        }
    }
}
