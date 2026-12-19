"""Evaluate the exact benchmark INT8 model(s), without retraining or reconversion.
Place in smart_pen_final, alongside benchmark_tcn.py. Run with the project's TF venv.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / 'ml/smart_pen_gt/new_recordings.zip'
CONFIGS = {
    'physical': ('physical', 'physical_int8'),
    'mag': ('physical_mag', 'mag_int8'),
}
LOCAL = [f'local_{lag*10}ms_rmse' for lag in (10, 20, 40, 80)]
METRICS = ['position_rmse','displacement_rmse','endpoint','shape_rmse','dtw','normalized_dtw','pearson','coverage']


def raw_input(r, f):
    s = np.column_stack((r['s'][:, :f-1], r['c'])).astype(np.float32)
    s[:, -1] = (s[:, -1] > .5).astype(np.float32)
    if not np.isfinite(s).all():
        raise ValueError('Nonfinite sensor data: ' + r['id'])
    return s


def windows(s, model):
    x = (s-model.mean)/model.std
    w,h,la = model.w,model.h,model.la
    padded = np.pad(x, ((w-1-la,la),(0,0)), mode='edge')
    for end in range(h,len(x)+h,h):
        a = padded[end-1:end-1+w]
        if len(a)<w:
            a=np.pad(a,((0,w-len(a)),(0,0)),mode='edge')
        yield a.astype(np.float32)


class IntegerModel:
    def __init__(self, path, model):
        import tensorflow as tf
        self.blob = path.read_bytes()
        header = path.parent/'model_data.h'
        if header.exists():
            data = bytes(int(v,16) for v in re.findall(r'0x([0-9a-fA-F]{2})\b', header.read_text()))
            if data != self.blob:
                raise ValueError('tcn.tflite differs from model_data.h; wrong benchmark file')
        self.header_verified=header.exists()
        self.it=tf.lite.Interpreter(model_content=self.blob,num_threads=1)
        self.it.allocate_tensors()
        ins,outs=self.it.get_input_details(),self.it.get_output_details()
        if len(ins)!=1 or len(outs)!=1: raise ValueError('Expected one input and one output')
        self.i,self.o=ins[0],outs[0]
        if tuple(self.i['shape'])!=(1,model.w,model.f) or tuple(self.o['shape'])!=(1,model.h,2):
            raise ValueError('Model shape does not match normalization')
        if self.i['dtype']!=np.int8 or self.o['dtype']!=np.int8:
            raise ValueError('Not an INT8 input/output model')
        self.si,self.zi=self.i['quantization']; self.so,self.zo=self.o['quantization']
        if min(self.si,self.so)<=0: raise ValueError('Invalid quantization scale')
        self.model=model

    def predict(self,s):
        ds=[]; lows=np.zeros(self.model.f,np.int64); highs=lows.copy(); total=0; out_extreme=0; out_total=0
        for x in windows(s,self.model):
            q=np.rint(x/self.si+self.zi)
            lows+=(q < -128).sum(axis=0); highs+=(q > 127).sum(axis=0); total+=len(x)
            self.it.set_tensor(self.i['index'],np.clip(q,-128,127).astype(np.int8)[None]); self.it.invoke()
            y=self.it.get_tensor(self.o['index'])[0]
            out_extreme+=int(((y==-128)|(y==127)).sum()); out_total+=y.size
            ds.append((y.astype(np.float32)-self.zo)*self.so*self.model.scale)
        return np.concatenate(ds)[:len(s)],lows,highs,total,out_extreme,out_total


def score(r,d,rp):
    a,b=r['a'],r['b']; sl=slice(a,b+1)
    gt=r['gt'][sl]-r['gt'][a]; v=r['v'][sl]
    full=np.cumsum(d.astype(float),axis=0); pred=full[sl]-full[a]
    row=rp.metrics(gt,pred,v)
    for lag in (10,20,40,80):
        ok=v[lag:]&v[:-lag]; e=(pred[lag:]-pred[:-lag])-(gt[lag:]-gt[:-lag])
        row[f'local_{lag*10}ms_rmse']=float(np.sqrt(np.mean(np.sum(e[ok]**2,axis=1)))) if ok.any() else np.nan
    return row,full


def aggregate(df,rp,key):
    rows=[]
    for (part,precision),g in df.groupby([key,'precision'],sort=True):
        rows.append({key:part,'precision':precision,'trials':len(g),**rp.summarize(g),**{c:g[c].mean() for c in LOCAL}})
    return pd.DataFrame(rows)


def compare(summary,key):
    rows=[]
    for part,g in summary.groupby(key,sort=True):
        f=g.set_index('precision').loc['FP32']; q=g.set_index('precision').loc['INT8']
        for name in METRICS+LOCAL:
            x,y=float(f[name]),float(q[name]); delta=y-x
            rows.append({key:part,'metric':name,'FP32':x,'INT8':y,'INT8_minus_FP32':delta,'relative_change_pct':100*delta/abs(x) if x!=0 else np.nan})
    return pd.DataFrame(rows)


def evaluate(model_dir,tflite,records,out,rp,include_train=False,make_plots=True):
    model=rp.Model(model_dir)
    if str(model.n.get('pressure_source',''))!='tablet_contact_only': raise ValueError('Expected expanded tablet-only model')
    split=json.loads((model_dir/'split.json').read_text()); names=['train','validation','test']
    ids=[set(split[k]) for k in names]
    if any(len(ids[i])!=len(split[k]) for i,k in enumerate(names)) or any(ids[i]&ids[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError('Duplicate/overlapping split IDs')
    wanted=ids[1]|ids[2]|(ids[0] if include_train else set())
    if wanted-set(records): raise ValueError('Missing original recording IDs: '+str(sorted(wanted-set(records))))
    unseen=set(split['unseen_groups']); known=set(split['known_test_ids'])
    if known!={k for k in ids[2] if records[k]['group'] not in unseen}: raise ValueError('Holdout group mismatch')
    if any(records[k]['group'] in unseen for k in (ids[0]|ids[1])&set(records)): raise ValueError('Unseen group leaked into development')
    qmodel=IntegerModel(tflite,model)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; paths={'FP32':{},'INT8':{}}; delta_rows=[]; clip_rows=[]
    for part in names if include_train else names[1:]:
        print(f'{model.f} features: evaluating {part} ({len(split[part])} trials)',flush=True)
        low=np.zeros(model.f,np.int64); high=low.copy(); n=extreme=output_n=0
        for j,k in enumerate(split[part]):
            r=records[k]; s=raw_input(r,model.f)
            if j==0: model.check(s)
            fp=model.predict(s); qi,l,h,t,ex,ot=qmodel.predict(s)
            low+=l;high+=h;n+=t;extreme+=ex;output_n+=ot
            kind=part if part!='test' else ('unseen_type' if r['group'] in unseen else 'unseen_repetition')
            common=dict(split=part,evaluation_kind=kind,id=k,label=r['label'],group=r['group'])
            for precision,d in [('FP32',fp),('INT8',qi)]:
                row,p=score(r,d,rp); rows.append(dict(**common,precision=precision,**row))
                if part=='test': paths[precision][k]=p
            a,b=r['a'],r['b']; sl=slice(a,b+1); v=r['v'][sl]; err=(qi-fp)[sl][v]
            delta_rows.append(dict(**common,step_vector_rmse_mm=float(np.sqrt(np.mean(np.sum(err**2,axis=1)))),step_component_max_abs_mm=float(np.max(np.abs(err)))))
            if (j+1)%25==0: print(f'  {j+1}/{len(split[part])}',flush=True)
        channels=rp.CHANNELS[:model.f-1]+['tablet_contact']
        for ch,l,h in zip(channels,low,high): clip_rows.append(dict(split=part,channel=ch,window_values=n,clipped_low=int(l),clipped_high=int(h),clipped_pct=100*(l+h)/n,output_boundary_pct=100*extreme/output_n))
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False)
    ss=aggregate(df,rp,'split'); gs=aggregate(df,rp,'evaluation_kind')
    ss.to_csv(out/'summary.csv',index=False); gs.to_csv(out/'generalization_summary.csv',index=False)
    compare(ss,'split').to_csv(out/'quantization_comparison.csv',index=False)
    compare(gs,'evaluation_kind').to_csv(out/'generalization_comparison.csv',index=False)
    pd.DataFrame(delta_rows).to_csv(out/'fp32_int8_step_difference.csv',index=False)
    pd.DataFrame(clip_rows).to_csv(out/'quantization_ranges.csv',index=False)
    # Reproduce the saved checkpoint's original trajectory metrics, not just a
    # freshly calculated floating-point comparator. Refuse to claim parity if not.
    parity={}; original=model_dir/'summary.csv'
    if original.exists():
        orig=pd.read_csv(original); selected=split['selected']
        for part in names if include_train else names[1:]:
            ref=orig[(orig['split']==part)&(orig['experiment']==selected)&(orig['pressure']=='tablet')]
            now=ss[(ss['split']==part)&(ss['precision']=='FP32')]
            if len(ref)!=1: raise ValueError('Saved FP32 summary missing selected row: '+part)
            errors={c:abs(float(ref.iloc[0][c])-float(now.iloc[0][c])) for c in METRICS}
            parity[part]={'absolute_difference':errors,'passed':bool(all(v<=.002 for v in errors.values()))}
    else: print('WARNING: original summary.csv absent; reference parity not checked',flush=True)
    report=dict(model_dir=str(model_dir.resolve()),tflite=str(tflite.resolve()),tflite_sha256=hashlib.sha256(qmodel.blob).hexdigest(),header_verified=qmodel.header_verified,model_bytes=len(qmodel.blob),input_scale=qmodel.si,input_zero_point=qmodel.zi,output_scale=qmodel.so,output_zero_point=qmodel.zo,features=model.f,window=model.w,hop=model.h,lookahead=model.la,reference_parity=parity,notes='Exact benchmark TFLite artifact, desktop INT8 interpreter. Tablet-only offline same-writer exploratory evaluation. No retraining, recalibration, GT alignment or paper validation. Input clipping counts repeated window values, not unique samples. Output boundary percentage is not proof of clipping.')
    (out/'evaluation_report.json').write_text(json.dumps(report,indent=2))
    print('\nFP32 vs INT8 — same recordings:\n',ss.round(4).to_string(index=False),flush=True)
    print('\nUnseen repetitions/types:\n',gs.round(4).to_string(index=False),flush=True)
    print('\nFP32 reference parity:',json.dumps(parity),flush=True)
    if make_plots:
        test=[records[k] for k in split['test']]
        for i in range(0,len(test),25): rp.plot(test[i:i+25],paths,out/f'trajectories_{i//25+1}.png',all_trials=True)
    print('Saved:',out,flush=True)
    if parity and not all(x['passed'] for x in parity.values()): raise RuntimeError('FP32 reference parity failed. Do not interpret quantization comparison until resolved.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['both','physical','mag'],default='both')
    p.add_argument('--recordings',type=Path,default=DEFAULT_DATA)
    p.add_argument('--out',type=Path,default=ROOT/'benchmarks/int8_accuracy')
    p.add_argument('--model-dir',type=Path); p.add_argument('--tflite',type=Path)
    p.add_argument('--include-train',action='store_true'); p.add_argument('--no-plots',action='store_true')
    a=p.parse_args()
    if a.model=='both' and (a.model_dir or a.tflite): p.error('Custom paths require --model physical or --model mag')
    from ml import real_pen as rp
    dirs,letters,_=rp.prepare_expanded(rp.load_recordings(a.recordings)); records={r['id']:r for r in dirs+letters}
    if len(records)!=len(dirs)+len(letters): raise ValueError('Duplicate recording IDs')
    for k in CONFIGS if a.model=='both' else [a.model]:
        md,bd=CONFIGS[k]
        model_dir=a.model_dir or ROOT/'ml/real_pen_results/expanded'/md/'target_only'
        tflite=a.tflite or ROOT/'benchmarks'/bd/'tcn_micro_benchmark/tcn.tflite'
        evaluate(model_dir,tflite,records,a.out/k,rp,a.include_train,not a.no_plots)

if __name__=='__main__': main()
