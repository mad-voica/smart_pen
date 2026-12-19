"""Run from smart_pen_final using its TensorFlow virtual environment.
Exports the saved TCN, calibrates INT8 using real training windows, and writes
Arduino headers. Does not retrain or modify existing files.
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / 'ml/real_pen_results/expanded/physical/target_only'
DEFAULT_DATA = ROOT / 'ml/smart_pen_gt/new_recordings.zip'

def training_windows(model_dir, data, n, limit=400):
    from ml import real_pen as rp
    split_path = model_dir / 'split.json'
    split = json.loads(split_path.read_text())
    ids = set(split['train'])
    dirs, letters, _ = rp.prepare_expanded(rp.load_recordings(data))
    records = [r for r in dirs + letters if r['id'] in ids]
    if len(records) != len(ids):
        raise ValueError(f'Only found {len(records)} of {len(ids)} training IDs; use the matching training ZIP and model.')
    w, h, la, f = [int(n[k]) for k in ('window','hop','lookahead','features')]
    rng = np.random.default_rng(149)
    windows = []
    for r in records:
        raw = np.column_stack((r['s'][:, :f-1], r['c'])).astype(np.float32)
        x = (raw-n['mean'])/n['std']
        padded = np.pad(x, ((w-1-la,la),(0,0)), mode='edge')
        ends = np.arange(h,len(x)+h,h)
        # sample across actual motion and stationary boundaries, exactly as Model.check
        active = ends[(ends >= r['a']-h) & (ends <= r['b']+h+1)]
        chosen = rng.choice(active if len(active) else ends, size=min(4,len(active) if len(active) else len(ends)), replace=False)
        for end in chosen:
            a = padded[end-1:end-1+w]
            if len(a)<w: a=np.pad(a,((0,w-len(a)),(0,0)),mode='edge')
            windows.append(a)
    rng.shuffle(windows)
    return np.asarray(windows[:limit],np.float32)

def byte_array(name, b):
    b = bytes(b)
    return f'alignas(16) static const unsigned char {name}[] = {{\n' + '\n'.join('  '+', '.join(f'0x{x:02x}' for x in b[i:i+16])+',' for i in range(0,len(b),16)) + '\n};\n'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,default=DEFAULT_MODEL)
    p.add_argument('--recordings',type=Path,default=DEFAULT_DATA)
    p.add_argument('--dtype',choices=['int8','fp32'],default='int8')
    p.add_argument('--out',type=Path,default=None)
    a=p.parse_args()
    import tensorflow as tf
    n=dict(np.load(a.model_dir/'normalization.npz',allow_pickle=False))
    w,f,h=map(int,(n['window'],n['features'],n['hop']))
    model=tf.keras.models.load_model(a.model_dir/'tcn.keras',compile=False)
    inp=tf.keras.Input(batch_shape=(1,w,f),dtype='float32',name='sensors_fixed')
    fixed=tf.keras.Model(inp,model(inp,training=False))
    windows=training_windows(a.model_dir,a.recordings,n)
    if len(windows)<8: raise ValueError('Need at least eight windows')
    converter=tf.lite.TFLiteConverter.from_keras_model(fixed)
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS]
    if a.dtype=='int8':
        converter.optimizations=[tf.lite.Optimize.DEFAULT]
        converter.representative_dataset=lambda: ([x[None]] for x in windows)
        converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type=tf.int8
        converter.inference_output_type=tf.int8
    blob=converter.convert()
    it=tf.lite.Interpreter(model_content=blob,num_threads=1)
    it.allocate_tensors()
    i,o=it.get_input_details()[0],it.get_output_details()[0]
    assert tuple(i['shape'])==(1,w,f) and tuple(o['shape'])==(1,h,2), (i['shape'],o['shape'])
    expected_dtype=np.int8 if a.dtype=='int8' else np.float32
    assert i['dtype']==o['dtype']==expected_dtype
    def quant(x):
        if i['dtype']==np.float32: return x.astype('<f4')
        scale,z=i['quantization']; return np.clip(np.rint(x/scale+z),-128,127).astype(np.int8)
    samples=windows[:8]; encoded=[]; predictions=[]; float_preds=[]
    for x in samples:
        q=quant(x[None]); encoded.append(q.tobytes()); it.set_tensor(i['index'],q); it.invoke()
        y=it.get_tensor(o['index']).astype(np.float32)
        if o['dtype']==np.int8:
            scale,z=o['quantization']; y=(y-z)*scale
        predictions.append((y*n['output_scale']).reshape(-1))
        float_preds.append((fixed(x[None],training=False).numpy()*n['output_scale']).reshape(-1))
    out=a.out or ROOT/f'benchmark_{a.dtype}'/'tcn_micro_benchmark'
    out.mkdir(parents=True,exist_ok=True)
    (out/'tcn.tflite').write_bytes(blob)
    (out/'model_data.h').write_text('#pragma once\n'+byte_array('kModelData',blob))
    def floats(values): return ', '.join(f'{float(v):.9e}f' for v in values)
    ref=np.asarray(predictions,np.float32).reshape(-1)
    header='#pragma once\n'+byte_array('kSamples',b''.join(encoded))
    header+=f'constexpr unsigned kSampleCount=8;\nconstexpr unsigned kSampleBytes={len(encoded[0])};\nconstexpr unsigned kOutputCount={h*2};\nconstexpr bool kInt8={str(a.dtype=="int8").lower()};\n'
    header+=f'static const float kOutputScale[] = {{{floats(n["output_scale"])}}};\nstatic const float kExpectedMm[] = {{{floats(ref)}}};\n'
    (out/'benchmark_samples.h').write_text(header)
    shutil.copyfile(ROOT/'tcn_micro_benchmark'/'tcn_micro_benchmark.ino',out/'tcn_micro_benchmark.ino')
    ops=[op['op_name'] for op in it._get_ops_details() if op['op_name']!='DELEGATE']
    report=dict(model_bytes=len(blob),dtype=a.dtype,input_shape=i['shape'].tolist(),output_shape=o['shape'].tolist(),operators=ops,calibration_windows=len(windows),sample_delta_rmse_mm=float(np.sqrt(np.mean((ref-np.asarray(float_preds).reshape(-1))**2))),note='Eight-window conversion check only, not held-out trajectory accuracy.')
    (out/'conversion_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2)); print('Open:',out/'tcn_micro_benchmark.ino')

if __name__=='__main__': main()
