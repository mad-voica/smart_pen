import argparse, time
import numpy as np
from tensorflow import keras
import serial

p=argparse.ArgumentParser()
p.add_argument('--model',required=True)
p.add_argument('--input',required=True,help='N x 10 .npy array, already preprocessed and normalized exactly as training')
p.add_argument('--port',required=True)
a=p.parse_args()
x=np.load(a.input).astype(np.float32)
assert x.ndim==2 and x.shape[1]==10 and len(x)>=144 and np.isfinite(x).all()
m=keras.models.load_model(a.model,compile=False)
ends=np.arange(143,len(x),5)
windows=np.stack([x[i-143:i+1] for i in ends])
ref=m.predict(windows,verbose=0)
with serial.Serial(a.port,115200,timeout=5) as s:
    time.sleep(2); s.reset_input_buffer(); s.write(b'RESET\n')
    assert s.readline().strip()==b'READY', 'Arduino not ready'
    rows=[]
    for i,v in enumerate(x):
        s.write((','.join(format(float(z),'.9g') for z in v)+'\n').encode())
        row=s.readline().decode().strip().split(',')
        if len(row)!=4 or int(row[0])!=i: raise RuntimeError(f'Bad response at {i}: {row}')
        rows.append([float(z) for z in row[1:]])
r=np.array(rows); got=np.stack([r[i-4:i+1,:2] for i in ends]); err=got-ref
np.savez('benchmark_results.npz',reference=ref,arduino=got,sample_us=r[:,2],ends=ends)
print('Max absolute error:',np.max(abs(err)))
print('RMSE:',np.sqrt(np.mean(err**2)))
print('Equivalence:',np.allclose(got,ref,atol=1e-5,rtol=1e-4))
for q in (50,95,99,100): print(f'p{q} compute latency (us):',np.percentile(r[126:,2],q))
print('Compute-only 10 ms misses:',np.sum(r[126:,2]>=10000))
