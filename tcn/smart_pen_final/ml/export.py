"""Quantize the trained network, evaluate it and generate the MCU header."""
import numpy as np
import tensorflow as tf
from tcn import MODELS, ROOT, WINDOW, FEATURES, load_split, windows, evaluate


def main():
    norm=dict(np.load(MODELS/'normalization.npz'))
    model=tf.keras.models.load_model(MODELS/'tcn.keras',compile=False)
    records=load_split('train',int(norm['accelerometer']))
    x,_,_=windows(records,norm)
    rng=np.random.default_rng(42)
    def representative():
        for i in rng.choice(len(x),min(500,len(x)),replace=False):
            yield [x[i:i+1]]
    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations=[tf.lite.Optimize.DEFAULT]
    converter.representative_dataset=representative
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type=tf.int8; converter.inference_output_type=tf.int8
    data=converter.convert(); (MODELS/'tcn_int8.tflite').write_bytes(data)
    interpreter=tf.lite.Interpreter(model_content=data); interpreter.allocate_tensors()
    inp=interpreter.get_input_details()[0]; out=interpreter.get_output_details()[0]
    si,zi=inp['quantization']; so,zo=out['quantization']
    def predict(x):
        results=[]
        for a in x:
            q=np.clip(np.rint(a/si+zi),-128,127).astype(np.int8)
            interpreter.set_tensor(inp['index'],q[None]); interpreter.invoke()
            results.append((interpreter.get_tensor(out['index'])[0].astype(np.float32)-zo)*so)
        return np.asarray(results)
    evaluate(load_split('val',int(norm['accelerometer'])),norm,predict,'int8')
    # Print operators to verify the embedded resolver includes them.
    print('Converted operators:', [o['op_name'] for o in interpreter._get_ops_details()])
    def floats(a): return ', '.join(f'{float(v):.9e}f' for v in a)
    lines=['#pragma once','#include <cstdint>', 'alignas(16) static const unsigned char model_data[] = {']
    lines += ['  '+', '.join(f'0x{v:02x}' for v in data[i:i+16])+',' for i in range(0,len(data),16)]
    lines += ['};',f'static constexpr float input_mean[10] = {{{floats(norm["mean"])}}};',f'static constexpr float input_std[10] = {{{floats(norm["std"])}}};',f'static constexpr float output_scale[2] = {{{floats(norm["output_scale"])}}};']
    (ROOT/'embedded/main/model_data.h').write_text('\n'.join(lines)+'\n'); print(f'Exported {len(data)} bytes')

if __name__=='__main__': main()
