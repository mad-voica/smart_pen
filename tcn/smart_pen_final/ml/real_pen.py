"""One-file cross-device TCN evaluation. See --help.
Run beside tcn.py. Original data and trained weights are never modified.
Training (--train-no-mag, --adapt, --reverse-adapt or --diagnose-motion) requires Keras; FP32 inference uses NumPy/HDF5.
"""
import argparse, io, itertools, json, pickle, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHANNELS = 'ax ay az gx gy gz mx my mz'.split()
# Nominal count conversion from Ott et al., IMWUT 2020, sensor ranges.
# Not independently verified for the WACV pickle release; override with --scales.
SCALES = (16384., 32.768, 8192./2400.)
DIR = re.compile(r'^(right|left|front|back)_', re.I)
TRIAL = re.compile(r'^(?:[A-Za-z0-9]|circle(?:_cw|_ccw)?|square|figure8|zigzag|diagonal_(?:ne|nw|se|sw))_\d+$', re.I)

def file(folder, name):
    p = Path(folder)/name
    if p.exists(): return p
    matches = sorted(p.parent.glob(p.stem+'(*)'+p.suffix))
    if matches: return matches[-1]
    raise FileNotFoundError(p)

def default_model():
    for base in (ROOT,HERE):
        for p in sorted(base.glob('models*')):
            try:
                with np.load(p/'normalization.npz') as n:
                    if tuple(int(n[k]) for k in ('window','filters','lookahead','features')) == (144,12,30,10) and (p/'tcn.keras').exists(): return p
            except (OSError,KeyError,ValueError): pass
    return ROOT/'models_binary_30_future_144w_32dil'

class Model:
    def __init__(self,folder):
        self.folder=Path(folder)
        with np.load(file(folder,'normalization.npz'),allow_pickle=False) as n: self.n=dict(n)
        self.w,self.f,self.h,self.hz,self.la,self.filters=[int(self.n[k]) for k in ('window','features','hop','hz','lookahead','filters')]
        self.d=tuple(map(int,self.n['dilations'])); self.ctx=2*sum(self.d)
        self.mean,self.std,self.scale=[self.n[k].astype(np.float32) for k in ('mean','std','output_scale')]
        assert self.hz==100 and self.f in (7,10) and self.ctx>=self.la and self.w>=self.ctx+self.h
        assert bool(self.n['binary_pressure']) and not bool(self.n['gravity_compensation'])
        with zipfile.ZipFile(file(folder,'tcn.keras')) as z:
            ls=json.loads(z.read('config.json'))['config']['layers']
            assert [l['class_name'] for l in ls]==['InputLayer']+['Conv1D']*len(self.d)+['Cropping1D','Dense']
            assert ls[0]['config']['batch_shape'][1:]==[self.w,self.f]
            assert ls[-2]['config']['cropping']==[self.w-self.ctx-self.h,0]
            assert ls[-1]['config']['activation']=='linear' and ls[-1]['config']['units']==2
            for l,d in zip(ls[1:-2],self.d):
                c=l['config']; assert c['dilation_rate']==[d] and c['kernel_size']==[3] and c['padding']=='valid' and c['activation']=='relu' and c['strides']==[1] and c['filters']==self.filters
            with h5py.File(io.BytesIO(z.read('model.weights.h5')),'r') as h:
                def weights(name):
                    g=h['layers'][name]['vars']; return g['0'][:],g['1'][:]
                self.conv=[weights('conv1d'+(f'_{i}' if i else '')) for i in range(len(self.d))]
                self.dense=weights('dense')
    def forward(self,x):
        for d,(w,b) in zip(self.d,self.conv):
            n=x.shape[-2]-2*d
            x=np.maximum(x[..., :n,:]@w[0]+x[...,d:d+n,:]@w[1]+x[...,2*d:2*d+n,:]@w[2]+b,0)
        w,b=self.dense; return x@w+b
    def predict(self,s):
        # Equivalent to original fixed-window inference, but avoids recomputing overlapping convolutions.
        x=(np.asarray(s,np.float32)-self.mean)/self.std
        x=np.pad(x,((self.ctx-self.la,self.la),(0,0)),mode='edge')
        return self.forward(x)*self.scale
    def check(self,s):
        x=(s-self.mean)/self.std; pad=np.pad(x,((self.w-1-self.la,self.la),(0,0)),mode='edge'); windows=[]
        for end in range(self.h,len(s)+self.h,self.h):
            a=pad[end-1:end-1+self.w]
            if len(a)<self.w: a=np.pad(a,((0,self.w-len(a)),(0,0)),mode='edge')
            windows.append(a)
        y=self.forward(np.asarray(windows))[:,-self.h:].reshape(-1,2)[:len(s)]*self.scale
        np.testing.assert_allclose(self.predict(s),y,atol=2e-6,rtol=1e-4)

def load_recordings(path):
    path=Path(path); rec=[]
    if path.is_file():
        with zipfile.ZipFile(path) as z:
            names={n.replace('\\','/'):n for n in z.namelist()}
            for key,n in sorted(names.items()):
                if key.endswith('/aligned_100hz.csv'):
                    meta=json.loads(z.read(names[key.rsplit('/',1)[0]+'/metadata.json']))
                    rec.append((meta,pd.read_csv(z.open(n))))
    else:
        for f in sorted(path.rglob('aligned_100hz.csv')): rec.append((json.loads((f.parent/'metadata.json').read_text()),pd.read_csv(f)))
    if not rec: raise ValueError(f'No aligned recordings in {path}')
    return rec

def prepare(recs):
    dirs,letters=[],[]
    for m,d in recs:
        label=m['label']; direction=bool(DIR.match(label))
        if not direction and not TRIAL.fullmatch(label): continue
        s=d[CHANNELS+['button']].to_numpy(np.float32)
        gt=d[['gt_x_mm','gt_y_mm']].to_numpy(float)
        v=d.gt_valid.eq(1).to_numpy() & np.isfinite(gt).all(1)
        c=d.gt_contact.to_numpy(float); ix=np.flatnonzero(v & (c==1))
        if len(ix)<5 or not np.isfinite(s).all() or not d.imu_valid.eq(1).all():
            print('Skipping invalid/uncalibrated trial:',label); continue
        (dirs if direction else letters).append(dict(id=m['id'],label=label,s=s,gt=gt,v=v,c=c,a=ix[0],b=ix[-1]))
    if len(dirs)<4 or not letters: raise ValueError('Need calibration directions and held-out handwriting')
    return dirs,letters


def expanded_label(label):
    """Canonical movement group, preserving letter case and measured length labels."""
    label=str(label).strip()
    core=re.sub(r'_\d+$','',label)
    if re.fullmatch(r'[A-Za-z0-9]',core): return core,False
    k=core.lower().replace(' ','_')
    match=re.fullmatch(r'(right|left|front|forward|back)(?:_?(\d+)(mm)?)?',k)
    if match:
        direction=match[1].replace('forward','front'); n=match[2]
        length=(int(n)*(1 if match[3] else 10)) if n else None
        return direction+(f'_{length}mm' if length else ''),True
    aliases={'northe':'diagonal_ne','northw':'diagonal_nw','southe':'diagonal_se','souththw':'diagonal_sw','southw':'diagonal_sw','circle_counter':'circle_ccw','circle':'circle_cw','zig_zag':'zigzag','rectangle':'square'}
    k=aliases.get(k,k)
    if k in {'diagonal_ne','diagonal_nw','diagonal_se','diagonal_sw'}: return k,True
    if k in {'circle_cw','circle_ccw','square','figure8','zigzag','triangle','star'}: return k,False
    return None,False

def prepare_expanded(recs, min_contact=.8, min_span=.5):
    """Reject unusable captures; keep missing GT masked, never use the button."""
    dirs,letters,audit=[],[],[]
    for m,d in recs:
        label=str(m['label']); group,direction=expanded_label(label)
        row=dict(id=m['id'],label=label,group=group,mode=m.get('mode',''),accepted=False)
        if group is None:
            row['reason']='calibration_or_unrecognized'; audit.append(row); continue
        s=d[CHANNELS+['button']].to_numpy(np.float32); gt=d[['gt_x_mm','gt_y_mm']].to_numpy(float)
        c=d.gt_contact.to_numpy(float); known=np.isin(c,[0.,1.]); v=d.gt_valid.eq(1).to_numpy() & np.isfinite(gt).all(1) & known
        ix=np.flatnonzero(v & (c==1)); contact=np.count_nonzero(c==1)
        row.update(contact_samples=int(contact),valid_contact_samples=len(ix),contact_coverage=len(ix)/max(1,contact),unknown_contact=int((~known).sum()))
        span=float(v[ix[0]:ix[-1]+1].mean()) if len(ix) else 0.
        row['span_coverage']=span
        reason=None
        if m.get('reset',False) or not d.imu_valid.eq(1).all() or not np.isfinite(s[:,:6]).all(): reason='invalid_imu_or_reset'
        elif len(ix)<5: reason='insufficient_metric_contact'
        elif row['contact_coverage']<min_contact: reason='low_contact_coverage'
        elif span<min_span: reason='low_span_coverage'
        elif np.ptp(gt[ix],axis=0).max()<1.: reason='negligible_movement'
        if reason: row['reason']=reason; audit.append(row); continue
        # No observed contact is encoded as zero for inputs, including outside
        # hover range. Unknown samples do not contribute coordinate supervision.
        # Keep raw button and magnetometer in original files, not as fallback.
        c=np.where(known,c,0.).astype(np.float32)
        row.update(accepted=True,reason='ok'); audit.append(row)
        r=dict(id=m['id'],label=label,group=group,direction=direction,s=s,gt=gt,v=v,c=c,a=int(ix[0]),b=int(ix[-1]))
        (dirs if direction else letters).append(r)
    return dirs,letters,pd.DataFrame(audit)

def expanded_split(dirs,letters,seed):
    """Freeze unseen character groups plus stratified held-out repetitions."""
    by={}
    for r in sorted(dirs+letters,key=lambda r:r['id']): by.setdefault(r['group'],[]).append(r)
    rng=np.random.default_rng(seed)
    unseen=[]
    # Reserve full groups for an unfamiliar-type challenge. Random selection
    # uses only labels/counts, not sensor values, trajectories or metrics.
    for pred,count in [(lambda k:len(k)==1 and k.isupper(),2),(lambda k:len(k)==1 and k.islower(),2),(lambda k:len(k)==1 and k.isdigit(),1),(lambda k:k in {'circle_cw','circle_ccw','square','figure8','zigzag','triangle','star'},1)]:
        keys=sorted(k for k in by if pred(k) and len(by[k])>=3)
        if keys: unseen.extend(rng.choice(keys,min(count,len(keys)),replace=False).tolist())
    train=[]; val=[]; test=[]; known_test=[]
    for k,rr in sorted(by.items()):
        rr=list(rr); rng.shuffle(rr)
        if k in unseen: test.extend(rr); continue
        n=len(rr); nv=max(1,round(.15*n)) if n>=3 else 0
        nt=max(1,round(.15*n)) if n>=5 else 0
        val.extend(rr[:nv]); known_test.extend(rr[nv:nv+nt]); train.extend(rr[nv+nt:])
    test+=known_test
    ids=[{r['id'] for r in rr} for rr in (train,val,test)]
    if any(len(rr)!=len(ii) for rr,ii in zip((train,val,test),ids)) or any(ids[i]&ids[j] for i,j in ((0,1),(0,2),(1,2))): raise ValueError('Duplicate/overlapping recording IDs')
    if not all((train,val,test,known_test,unseen)): raise ValueError('Expanded split needs diverse repeated movements and characters')
    return dict(mode='expanded',fold='fixed',train=train,validation=val,test=test,unseen_groups=sorted(unseen),known_test_ids=[r['id'] for r in known_test])

def sensor_cal(recs):
    still=[d[CHANNELS].to_numpy(float) for m,d in recs if m['label'].startswith('still_')]
    mag=[d[['mx','my','mz']].to_numpy(float) for m,d in recs if m['label']=='mag_001']
    gyro=np.nanmedian(np.concatenate(still)[:,3:6],axis=0) if still else np.zeros(3)
    off=np.zeros(3); scale=np.ones(3)
    if mag:
        a=np.concatenate(mag); lo=np.nanmin(a,0); hi=np.nanmax(a,0); half=(hi-lo)/2
        if (half>1e-6).all(): off=(hi+lo)/2; scale=half.mean()/half
    return gyro,off,scale

def rotations():
    for p in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            r=np.eye(3)[list(p)]*np.array(signs)[:,None]
            if round(np.linalg.det(r))==1: yield r

def features(rec,m,R,mag,pressure,scales,cal,bias):
    s=rec['s'].copy(); gyro,off,ms=cal
    if bias: s[:,3:6]-=gyro
    if mag=='corrected': s[:,6:9]=(s[:,6:9]-off)*ms
    for i,k in enumerate(scales): s[:,3*i:3*i+3]=(s[:,3*i:3*i+3]@R.T)*k
    if pressure=='tablet':
        c=rec['c']; known=np.isfinite(c); s[known,9]=c[known]
    s[:,9]=(s[:,9]>.5).astype(np.float32)
    if m.f==7: s=s[:,[0,1,2,3,4,5,9]]
    elif mag=='suppressed': s[:,6:9]=m.mean[6:9]
    return s

def predict(m,r,R,mag,pressure,scales,cal,bias):
    return np.cumsum(m.predict(features(r,m,R,mag,pressure,scales,cal,bias)).astype(float),axis=0)

def transform(x,y,similarity):
    den=np.sum(x*x)
    if den<1e-12: return np.zeros((2,2))
    if not similarity: return np.eye(2)*np.sqrt(np.sum(y*y)/den)
    u,_,vt=np.linalg.svd(x.T@y); R=u@vt
    return R*max(0.,np.sum((x@R)*y)/den) # global scale + rotation/reflection

def fit(name,m,dirs,mag,scales,cal,search=True):
    best=None
    for R in (rotations() if search else [np.eye(3)]):
        x=[]; y=[]
        for r in dirs:
            p=predict(m,r,R,mag,'tablet',scales,cal,search); a,b=r['a'],r['b']; x.append(p[b]-p[a]); y.append(r['gt'][b]-r['gt'][a])
        x,y=np.asarray(x),np.asarray(y); errors=[]
        for i in range(len(x)):
            keep=np.arange(len(x))!=i; A=transform(x[keep],y[keep],search); errors.append(np.linalg.norm(x[i]@A-y[i]))
        score=float(np.sqrt(np.mean(np.square(errors))))
        if best is None or score<best[0]: best=(score,R,transform(x,y,search))
    score,R,A=best
    print(f'{name}: directional LOO selection RMSE {score:.2f} mm; scale {np.linalg.norm(A[:,0]):.4g}',flush=True)
    return dict(name=name,R=R.tolist(),A=A.tolist(),mag=mag,bias=search,direction_loo_rmse_mm=score)

def shape(a):
    a=a-a.mean(0); s=np.sqrt(np.mean(np.sum(a*a,1))); return a/s if s>1e-8 else np.zeros_like(a)

def dtw(a,b):
    # Same metric as tcn.py: minimum Euclidean cost / path length.
    n,m=len(a),len(b); dist=np.linalg.norm(a[:,None]-b[None,:],axis=2)
    c=np.full((n+1,m+1),np.inf); steps=np.zeros((n+1,m+1),np.int32); c[0,0]=0
    for k in range(2,n+m+1):
        i=np.arange(max(1,k-m),min(n,k-1)+1); j=k-i
        prev=np.stack((c[i-1,j-1],c[i-1,j],c[i,j-1])); ps=np.stack((steps[i-1,j-1],steps[i-1,j],steps[i,j-1]))
        v=prev.min(0); t=np.where(prev==v,ps,np.iinfo(np.int32).max).min(0)
        c[i,j]=dist[i-1,j-1]+v; steps[i,j]=t+1
    return float(c[n,m]/max(steps[n,m],1))

def metrics(gt,p,v):
    a,b=gt[v],p[v]; adj=v[1:]&v[:-1]; n=shape(a); m=shape(b)
    err=np.sum((a-b)**2,1); de=np.sum((np.diff(gt,axis=0)[adj]-np.diff(p,axis=0)[adj])**2,1)
    return dict(position_rmse=np.sqrt(err.mean()),displacement_rmse=np.sqrt(de.mean()) if len(de) else np.nan,endpoint=np.linalg.norm(a[-1]-b[-1]),shape_rmse=np.sqrt(np.mean(np.sum((n-m)**2,1))),dtw=dtw(a,b),normalized_dtw=dtw(n,m),pearson=np.mean(np.sum(n*m,1)),coverage=v.mean(),position_sse=err.sum(),displacement_sse=de.sum(),valid_rows=v.sum(),valid_steps=adj.sum())

def evaluate(m,e,letters,pressure,scales,cal):
    rows=[]; paths={}
    for r in letters:
        p=predict(m,r,np.array(e['R']),e['mag'],pressure,scales,cal,e['bias'])@np.array(e['A']); a,b=r['a'],r['b']; sl=slice(a,b+1)
        row=metrics(r['gt'][sl]-r['gt'][a],p[sl]-p[a],r['v'][sl]); row.update(experiment=e['name'],pressure=pressure,label=r['label'],id=r['id']); rows.append(row); paths[r['id']]=p
    return rows,paths

def plot(letters,paths,out,all_trials=False):
    import matplotlib.pyplot as plt
    chosen={}
    for r in letters: chosen.setdefault(r['id'] if all_trials else r['label'].rsplit('_',1)[0],r)
    cols=min(5,len(chosen)); fig,axs=plt.subplots((len(chosen)+cols-1)//cols,cols,figsize=(cols*3.6,((len(chosen)+cols-1)//cols)*3.6),squeeze=False)
    for ax,r in zip(axs.flat,chosen.values()):
        a,b=r['a'],r['b']; sl=slice(a,b+1); v=r['v'][sl]&(r['c'][sl]==1)
        gt=r['gt'][sl]-r['gt'][a]; gt[~v]=np.nan; ax.plot(*gt.T,label='Ground truth',color='black',lw=2)
        for name,ps in paths.items():
            p=ps[r['id']][sl]-ps[r['id']][a]; p[~v]=np.nan; ax.plot(*p.T,label=name,lw=1.2)
        ax.set_title(r['label']); ax.set_aspect('equal',adjustable='datalim'); ax.grid(alpha=.2)
    for ax in list(axs.flat)[len(chosen):]: ax.axis('off')
    h,l=axs.flat[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=min(3,len(l)),fontsize=9); fig.tight_layout(rect=(0,0,1,.88)); fig.savefig(out,dpi=140); plt.close(fig)

def load_pkl(data,name):
    # Trusted project pickle files only.
    with open(file(data,name),'rb') as f: return pickle.load(f)

def compare(m,dirs,letters,data,scales,cal):
    if Path(data).exists():
        s=np.concatenate(load_pkl(data,'all_x_dat_train_imu.pkl')); acc=int(m.n['accelerometer']); ix=list(range(3*(acc-1),3*acc))+list(range(6,13)); s=s[:,ix].astype(float); s[:,9]=s[:,9]>=int(m.n['pressure_threshold'])
        print('German sensor rows:',len(s),'max mean/std difference vs saved norm:',np.max(abs(s.mean(0)-m.mean)),np.max(abs(s.std(0)-m.std)))
    r=np.concatenate([r['s'][r['v']&(r['c']==1)] for r in dirs+letters]); s=r.copy(); s[:,:9]*=np.repeat(scales,3)
    print(pd.DataFrame(dict(feature=CHANNELS+['button'],German_mean=m.mean,German_std=m.std,Arduino_mean=s.mean(0),Arduino_std=s.std(0))).round(3).to_string(index=False))
    print('Contact median |mag|:',np.median(np.linalg.norm(r[:,6:9],axis=1)),'uT; near limit:',np.mean(np.max(abs(r[:,6:9]),axis=1)>=399))
    print('Gyro bias, mag offset, mag scale:',cal)

def train_no_mag(m,data,out,epochs):
    # Reuse original tcn.py loss, target correction, model and sequence preparation.
    import tensorflow as tf
    from tensorflow import keras
    import tcn as t
    for k in ('window','hop','hz','lookahead','trajectory_weight','direction_weight','pressure_threshold','binary_pressure','gravity_compensation'): setattr(t,k.upper(),m.n[k].item())
    t.FEATURES=7; t.DILATIONS=m.d; t.CONTEXT=m.ctx; t.PEARSON_WEIGHT=0; t.CORRECT_TARGETS=True
    acc=int(m.n['accelerometer']); ix=list(range(3*(acc-1),3*acc))+[6,7,8,12]
    def records(split,seven):
        ss=load_pkl(data,f'all_x_dat_{split}_imu.pkl'); pp=load_pkl(data,f'all_y_dat_{split}.pkl'); result=[]
        if len(ss)!=len(pp): raise ValueError('Sensor/target mismatch')
        for s,p in zip(ss,pp):
            s,p=np.asarray(s,np.float32),np.asarray(p,np.float32)
            xy=np.stack([np.interp(np.linspace(0,1,len(s)),np.linspace(0,1,len(p)),p[:,j]) for j in range(2)],1).astype(np.float32)
            xy,_=t.correct_trajectory(p,xy,s[:,12]); d=np.diff(xy,axis=0,prepend=xy[:1]); s=s[:,ix if seven else list(range(3*(acc-1),3*acc))+list(range(6,13))].copy(); s[:,-1]=s[:,-1]>=t.PRESSURE_THRESHOLD; result.append((s,d))
        return result
    keras.utils.set_random_seed(int(m.n['seed'])); tr,va=records('train',True),records('val',True); n=t.fit_normalization(tr); t.OUTPUT_SCALE=tf.constant(n['output_scale'],dtype=tf.float32)
    x,y,w=t.full_sequences(tr,n); vx,vy,vw=t.full_sequences(va,n); y=np.concatenate((y,w[...,None]),-1); vy=np.concatenate((vy,vw[...,None]),-1)
    net=t.build_tcn(m.filters,full_sequence=True); net.compile(optimizer=keras.optimizers.Adam(1e-3),loss=t.trajectory_loss)
    net.fit(x,y,sample_weight=w,validation_data=(vx,vy,vw),epochs=epochs,batch_size=64,callbacks=[keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=15,min_lr=1e-6),keras.callbacks.EarlyStopping(monitor='val_loss',patience=45,restore_best_weights=True)])
    fixed=t.build_tcn(m.filters,full_sequence=False); fixed.set_weights(net.get_weights()); out.mkdir(parents=True,exist_ok=True); fixed.save(out/'tcn.keras'); new=dict(m.n); new.update(n); new.update(features=np.array(7),max_epochs=np.array(epochs)); np.savez(out/'normalization.npz',**new)
    new_model=Model(out)
    # Direct German comparison using the same corrected targets, in dataset units.
    for name,model,rr in [('10-feature',m,records('val',False)),('7-feature',new_model,va)]:
        rows=[]
        for s,d in rr:
            a,b=np.cumsum(d,0),np.cumsum(model.predict(s),0); row=metrics(a,b,np.ones(len(a),bool)); rows.append(row)
        print('German validation',name,summarize(pd.DataFrame(rows)))
    return new_model

def summarize(g):
    return dict(position_rmse=np.sqrt(g.position_sse.sum()/g.valid_rows.sum()),displacement_rmse=np.sqrt(g.displacement_sse.sum()/max(1,g.valid_steps.sum())),**{k:g[k].mean() for k in ('endpoint','shape_rmse','dtw','normalized_dtw','pearson','coverage')})

def adapt_model(m, dirs, letters, cal, args):
    """Supervised target-domain fine-tuning at the original 100 Hz."""
    import keras
    from keras import ops
    keras.utils.set_random_seed(int(m.n['seed']))
    if keras.backend.backend() == 'torch':
        import torch
        torch.set_num_threads(2)
    test_groups, val_groups = {'A','O','Z'}, {'H','S'}
    group = lambda r: r['label'].rsplit('_',1)[0].upper()
    train = dirs + [r for r in letters if group(r) not in test_groups | val_groups]
    val = [r for r in letters if group(r) in val_groups]
    test = [r for r in letters if group(r) in test_groups]
    if not val or not test or len(train)==len(dirs):
        raise ValueError('Need A/O/Z for test, H/S for validation and other letters for training.')
    print(f'Adaptation: {len(train)} train ({len(dirs)} directions), {len(val)} validation, {len(test)} test',flush=True)
    def raw(r,pressure='tablet'):
        x=r['s'][:,[0,1,2,3,4,5,9]].astype(np.float32).copy()
        if pressure=='tablet':
            c=r['c']; known=np.isfinite(c)&np.isin(c,[0,1]); x[known,-1]=c[known]
        x[:,-1]=(x[:,-1]>.5).astype(np.float32)
        return x
    fit_x=np.concatenate([raw(r)[r['a']:r['b']+1] for r in train])
    mean=fit_x.mean(0); std=np.maximum(fit_x.std(0),np.array([.01]*3+[1.]*3+[.05],np.float32))
    # Same binary pressure semantics; keep source pressure normalization.
    mean[-1],std[-1]=m.mean[-1],m.std[-1]
    # Initial numerical scale only, not a measured conversion from German units.
    scale=(m.scale*30.).astype(np.float32)
    def example(r,pressure='tablet'):
        a,b=r['a'],r['b']; n=b-a+1
        s=(raw(r,pressure)-mean)/std
        s=np.pad(s,((m.ctx-m.la,m.la),(0,0)),mode='edge')[a:b+1+m.ctx]
        gt=r['gt'][a:b+1]; valid=r['v'][a:b+1]
        pos=(gt-gt[0])/scale
        y=np.zeros((n,6),np.float32); y[:,2:4]=np.where(valid[:,None],pos,0.); y[:,5]=valid
        adjacent=valid[1:]&valid[:-1]
        y[1:,:2]=np.where(adjacent[:,None],np.diff(pos,axis=0),0.); y[1:,4]=adjacent
        return s,y
    def batch(rr):
        samples=[example(r) for r in rr]; n=max(len(y) for _,y in samples)
        xx=np.empty((len(rr),n+m.ctx,7),np.float32); yy=np.zeros((len(rr),n,6),np.float32)
        for i,(s,y) in enumerate(samples):
            xx[i,:len(s)]=s; xx[i,len(s):]=s[-1]; yy[i,:len(y)]=y
        return xx,yy
    def network(fixed=False):
        x=keras.Input((m.w if fixed else None,nf),name='sensors'); z=x
        for d in m.d:
            z=keras.layers.Conv1D(m.filters,3,dilation_rate=d,padding='valid',activation='relu')(z)
        if fixed: z=keras.layers.Cropping1D((m.w-m.ctx-m.h,0))(z)
        return keras.Model(x,keras.layers.Dense(2,name='delta')(z))
    net=network(); initial=[]
    for i,(w,b) in enumerate(m.conv):
        initial.extend([w[:,[0,1,2,3,4,5,9],:] if i==0 else w,b])
    initial.extend(m.dense); net.set_weights(initial)
    # The source output head is poorly calibrated to millimetres and slow motions.
    # Start fine-tuning near zero motion while retaining the convolutional features.
    start_weights=[v.copy() for v in initial]
    start_weights[-2]*=.02; start_weights[-1]*=.02
    net.set_weights(start_weights)
    # Removing magnetometer kernels is equivalent to zero normalized mag input.
    def loss(y,p):
        d,pos,dm,pm=y[...,:2],y[...,2:4],y[...,4],y[...,5]
        err=ops.abs(p-d); huber=ops.mean(ops.where(err<=1.,.5*ops.square(err),err-.5),axis=-1)
        path=ops.cumsum(p,axis=1); path=path-path[:,:1,:]
        pe=ops.mean(ops.square(path-pos),axis=-1)
        def avg(z,mask): return ops.sum(z*mask,axis=1)/ops.maximum(ops.sum(mask,axis=1),1.)
        dn=ops.sqrt(ops.sum(ops.square(d),axis=-1)+1e-12); pn=ops.sqrt(ops.sum(ops.square(p),axis=-1)+1e-12)
        cos=ops.clip(ops.sum(d*p,axis=-1)/(dn*pn),-1.,1.)
        direction=(1.-cos)*ops.cast(dn>.05,p.dtype)
        return avg(huber,dm)+.01*avg(pe,pm)+.0025*avg(direction,dm)
    out=args.out/'adaptation'; out.mkdir(parents=True,exist_ok=True)
    xx,yy=batch(train); vx,vy=batch(val)
    print('Target IMU means:',mean[:6], '| std:',std[:6],flush=True)
    def direct_predict(r,weights,pressure):
        s,_=example(r,pressure); net.set_weights(weights)
        d=ops.convert_to_numpy(net(s[None],training=False))[0]*scale
        p=np.cumsum(d.astype(float),axis=0); return p-p[0]
    net.compile(optimizer=keras.optimizers.Adam(learning_rate=args.adapt_lr,clipnorm=1.),loss=loss)
    history=net.fit(xx,yy,validation_data=(vx,vy),batch_size=8,epochs=args.epochs or 120,verbose=2,
        callbacks=[keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=10,min_lr=1e-6),keras.callbacks.EarlyStopping(monitor='val_loss',patience=25,restore_best_weights=True)])
    adapted=net.get_weights(); fixed=network(True); fixed.set_weights(adapted); fixed.save(out/'tcn.keras')
    norm=dict(m.n); norm.update(mean=mean,std=std,output_scale=scale,features=np.array(nf),input_units=np.array('Arduino g, deg/s, uT, binary' if use_mag else 'Arduino g, deg/s, binary'),output_units=np.array('mm'),domain_adapted=np.array(True),max_epochs=np.array(args.epochs or 120),trajectory_weight=np.array(.01))
    np.savez(out/'normalization.npz',**norm)
    exported=Model(out); r=test[0]; s=raw(r); exported.check(s)
    expected=direct_predict(r,adapted,'tablet'); full=np.cumsum(exported.predict(s).astype(float),0); a,b=r['a'],r['b']; np.testing.assert_allclose(full[a:b+1]-full[a],expected,rtol=2e-4,atol=2e-4)
    base=fit('baseline',m,dirs,'raw',args.scales,cal,False)
    rows=[]; paths={}
    for pressure in ('tablet','button'):
        for r in test:
            a,b=r['a'],r['b']; sl=slice(a,b+1); gt=r['gt'][sl]-r['gt'][a]
            row=metrics(gt,np.zeros_like(gt),r['v'][sl]); row.update(experiment='zero_motion',pressure=pressure,label=r['label'],id=r['id']); rows.append(row)
        rr,pp=evaluate(m,base,test,pressure,args.scales,cal); rows.extend(rr)
        if pressure=='tablet': paths['original_baseline']=pp
        for name,weights in [('standardized_frozen_no_mag',initial),('domain_adapted',adapted)]:
            pp={}
            for r in test:
                pred=direct_predict(r,weights,pressure); a,b=r['a'],r['b']; sl=slice(a,b+1)
                row=metrics(r['gt'][sl]-r['gt'][a],pred,r['v'][sl]); row.update(experiment=name,pressure=pressure,label=r['label'],id=r['id']); rows.append(row)
                full=np.full((len(r['s']),2),np.nan); full[sl]=pred; pp[r['id']]=full
            if pressure=='tablet': paths[name]=pp
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False)
    summary=pd.DataFrame([dict(experiment=e,pressure=p,trials=len(g),**summarize(g)) for (e,p),g in df.groupby(['experiment','pressure'],sort=False)])
    print('\nADAPTATION: HELD-OUT CHARACTER RESULTS (mm except shape/normalized DTW/Pearson/coverage):')
    print(summary.round(4).to_string(index=False))
    plot(test,{'domain_adapted':paths['domain_adapted']},out/'trajectories.png',all_trials=True)
    (out/'split.json').write_text(json.dumps(dict(train=[r['id'] for r in train],validation=[r['id'] for r in val],test=[r['id'] for r in test],test_groups=sorted(test_groups),val_groups=sorted(val_groups),loss_history={k:[float(v) for v in vs] for k,vs in history.history.items()},learning_rate=args.adapt_lr,position_weight=.01,notes='Target supervised fine-tuning; source magnetometer kernels removed; initial displacement head scaled by 0.02 to reduce drift; target normalization fit only on training trials; fixed 30mm initialization, not a German physical scale; missing GT masked; tablet contact training, both tablet/button tested; held-out characters from same writer/session.'),indent=2))
    print('Saved adapted model, normalization, split, metrics and trajectories in',out)


def reverse_adapt(m, dirs, letters, recs, cal, args, cv_split=None):
    """Source -> target augmentation, mixed metric training, target fine-tuning.

    Synthetic source trajectories retain approximate timing and shape, NOT measured
    metric sizes. All target statistics, rotation fitting and augmentation ranges
    are learned from training trials only. Validation selects stages/initializers;
    test trials are not used for selection. Previous runs already inspected them.
    """
    import keras
    from keras import ops
    if keras.backend.backend() == 'torch':
        import torch
        torch.set_num_threads(min(4, max(1, args.threads)))
    seed = int(m.n['seed'])
    rng = np.random.default_rng(seed)
    expanded = getattr(args, "expanded", False)
    use_mag = expanded and args.with_mag
    nf = 10 if use_mag else 7
    # Training settings are independent of the loaded German reference.
    # Never mutate m.la, m.filters or m.n: fit/evaluate below use that reference.
    lookahead = m.la if getattr(args, 'lookahead', None) is None else args.lookahead
    filters = m.filters if getattr(args, 'filters', None) is None else args.filters
    if not 0 <= lookahead <= m.ctx or filters < 1:
        raise ValueError('Invalid training lookahead or filters')
    print(f'Training configuration: window={m.w}, filters={filters}, lookahead={lookahead} ({1000*lookahead/m.hz:g} ms), features={nf}, hop={m.h}', flush=True)
    pressure_modes = ('tablet',) if expanded else ('tablet','button')
    revised = args.motion_v2 or args.diagnose_motion or args.target_only
    out = args.out / ('motion_diagnostics' if args.diagnose_motion else 'target_only' if args.target_only else 'reverse_adaptation')
    if cv_split is not None and not expanded: out = args.out / cv_split['mode'] / cv_split['fold']
    out.mkdir(parents=True, exist_ok=True)
    group = lambda r: r['label'].rsplit('_', 1)[0].upper()
    train = dirs + [r for r in letters if group(r) not in {'A','O','Z','H','S'}]
    train_letters = [r for r in train if not DIR.match(r['label'])]
    val = [r for r in letters if group(r) in {'H','S'}]
    test = [r for r in letters if group(r) in {'A','O','Z'}]
    if cv_split is not None:
        train, val, test = (cv_split[k] for k in ('train','validation','test'))
        train_letters = [r for r in train if not r.get('direction',bool(DIR.match(r['label'])))]
        ids = [{r['id'] for r in rr} for rr in (train,val,test)]
        if any(ids[i] & ids[j] for i,j in ((0,1),(0,2),(1,2))): raise ValueError('CV split overlap')
    if not train_letters or not val or not test:
        raise ValueError('Expected nonempty training handwriting, validation and test.')
    print(f'Reverse adaptation: {len(train)} real train, {len(val)} validation, {len(test)} exploratory test', flush=True)
    print('Source size and gravity are approximate; no ground-truth coordinates enter model inputs except tablet contact in the oracle-pressure experiment.', flush=True)

    def raw(r, pressure='tablet'):
        s = r['s'][:, list(range(10)) if use_mag else [0,1,2,3,4,5,9]].astype(np.float32).copy()
        if pressure == 'tablet':
            c = r['c']; known = np.isin(c, [0,1]); s[known,-1] = c[known]
            if expanded: s[~known,-1]=0.
        s[:,-1] = (s[:,-1] > .5).astype(np.float32)
        return s

    def extent(p, valid):
        return max(float(np.ptp(p[valid], axis=0).max()), 1e-4)

    active = lambda r: slice(r['a'], r['b']+1)
    target_x = np.concatenate([raw(r)[active(r)] for r in train])
    mean = target_x.mean(0).astype(np.float32)
    std = np.maximum(target_x.std(0), [.005]*3+[.25]*3+([1.]*3 if use_mag else [])+[.05]).astype(np.float32)
    sizes = np.array([extent(r['gt'][active(r)], r['v'][active(r)]) for r in train_letters])
    lengths = np.array([r['b']-r['a']+1 for r in train_letters])
    size_med = float(np.median(sizes))
    size_low, size_high = np.percentile(sizes,[10,90])
    def true_steps(r):
        sl=active(r); p=r['gt'][sl]; v=r['v'][sl]; ok=v[1:] & v[:-1]
        return np.diff(p,axis=0)[ok]
    td = np.concatenate([true_steps(r) for r in train])
    metric_scale = max(float(np.sqrt(np.mean(td**2))), .015)
    target_gravity = np.median(np.concatenate([raw(r)[active(r),:3] for r in train_letters]), axis=0)
    target_gravity /= max(np.linalg.norm(target_gravity),1e-8)
    still_rows = [d[CHANNELS[:6]].to_numpy(float) for meta,d in recs if meta['label'].startswith('still_')]
    if still_rows:
        residual = np.concatenate([x-np.median(x,axis=0) for x in still_rows])
        noise = np.maximum(np.median(np.abs(residual),axis=0)*1.4826, [0.0005]*3+[.025]*3)
    else:
        noise = np.array([.002]*3+[.10]*3)
    noise = np.minimum(noise, .20*std[:6])
    gyro_bias = np.asarray(cal[0], float)

    def interp(x,n):
        return np.stack([np.interp(np.linspace(0,len(x)-1,n), np.arange(len(x)), x[:,j]) for j in range(x.shape[1])],axis=1)

    def corrected_source_path(p,n,pressure):
        # Same source target correction as tcn.py, without importing TensorFlow.
        q = interp(p,n)
        jumps = np.flatnonzero(np.linalg.norm(np.diff(p,axis=0),axis=1)>.25)
        off = np.r_[False, pressure==0, False].astype(np.int8)
        starts = np.flatnonzero(np.diff(off)==1); ends = np.flatnonzero(np.diff(off)==-1)-1
        intervals=[(a,b) for a,b in zip(starts,ends) if b-a+1>=2]
        used=set()
        for j in jumps:
            lo=j*(n-1)/(len(p)-1); hi=(j+1)*(n-1)/(len(p)-1); mid=(lo+hi)/2
            if not intervals: break
            distance=lambda ab:max(ab[0]-mid,mid-ab[1],0)
            a,b=min(intervals,key=distance)
            if distance((a,b))>5 or (a,b) in used or a==0 or b==n-1 or lo<a-1 or hi>b+1: continue
            q[a-1:b+2]=np.linspace(q[a-1],q[b+1],b-a+3); used.add((a,b))
        # Source raw coordinates have downward Y (verified using sample characters).
        q[:,1]*=args.source_y_sign
        return (q-q[0])/max(np.ptp(q,axis=0).max(),1e-8)

    def unit(v): return v/max(float(np.linalg.norm(v)),1e-9)
    def rot(axis,angle):
        x,y,z=unit(np.asarray(axis,float)); K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
    def align(u,v):
        u,v=unit(u),unit(v); axis=np.cross(u,v); dot=np.clip(u@v,-1,1)
        if np.linalg.norm(axis)<1e-7:
            return np.eye(3) if dot>0 else rot(np.cross(u,np.eye(3)[np.argmin(abs(u))]),np.pi)
        return rot(axis,np.arccos(dot))
    def gravity_track(a,g):
        # Approximate gravity: gyro propagate an initial gravity direction;
        # weak accelerometer correction. Body-frame sign convention assumed.
        h=unit(np.median(a[:min(8,len(a))],axis=0)); ans=np.empty_like(a)
        for i in range(len(a)):
            if i:
                w=np.deg2rad((g[i]+g[i-1])*.5)/m.hz
                # first-order rotation, then renormalize; valid for small dt.
                h=unit(h-np.cross(w,h))
            if .85<np.linalg.norm(a[i])<1.15:
                h=unit(.98*h+.02*unit(a[i]))
            ans[i]=h
        return ans

    def load_source(split):
        ss=load_pkl(args.data,f'all_x_dat_{split}_imu.pkl'); pp=load_pkl(args.data,f'all_y_dat_{split}.pkl')
        if len(ss)!=len(pp): raise ValueError('German sensor/trajectory counts differ')
        acc=int(m.n['accelerometer']); ix=list(range(3*(acc-1),3*acc))+[6,7,8,12]
        records=[]
        indices=np.arange(len(ss))
        if args.source_limit: indices=indices[:args.source_limit]
        for i in indices:
            s=np.asarray(ss[i],float)[:,ix]; p=np.asarray(pp[i],float)
            if len(s)<3 or len(p)<2 or not np.isfinite(s).all() or not np.isfinite(p).all(): continue
            s[:,:3]/=args.scales[0]; s[:,3:6]/=args.scales[1]; s[:,6]=(s[:,6]>=int(m.n['pressure_threshold']))
            q=corrected_source_path(p,len(s),s[:,6]); grav=gravity_track(s[:,:3],s[:,3:6]); records.append((s.astype(np.float32),q.astype(np.float32),grav.astype(np.float32)))
        if not records: raise ValueError(f'No usable German {split} samples')
        return records

    if args.target_only:
        # Reference model supplies architecture only, not learned weights or
        # source normalization. No source dataset is loaded in this control.
        src, srcval = [], []
        source_gravity = np.zeros(3); R = np.eye(3); yaw = 0.; scores = np.array([0.])
        k_med = 1.; shape_scale = metric_scale; gains = np.ones(2)
        distribution_report = {}
        print('Target-only control: no German training data or pretrained weights.',flush=True)
    else:
        src=load_source('train'); srcval=load_source('val')
        source_gravity=unit(np.median(np.concatenate([s[:,:3] for s,_,_ in src]),axis=0))
        R0=align(source_gravity,target_gravity)
        # Estimate yaw from motion/trajectory cross-covariances on source and real
        # TRAINING only. Gravity alignment leaves yaw undetermined. This is a noisy
        # heuristic (source GT timing is approximate); use restricted augmentation.
        def signature(s,p,v,grav,lag):
            n=len(s); ii=np.arange(lag,n-lag)
            if len(ii)<4: return None
            # all samples within the finite-difference interval must have valid GT
            valid=np.r_[0,np.cumsum(~v)]; ii=ii[(valid[ii+lag+1]-valid[ii-lag])==0]
            if len(ii)<4: return None
            vel=p[ii+lag]-p[ii-lag]; acc=p[ii+lag]+p[ii-lag]-2*p[ii]
            feat=[s[ii,:3]-grav[ii],s[ii,3:6]]
            out=[]
            for x in feat:
                x=x-x.mean(0); x/=max(np.sqrt(np.mean(np.sum(x*x,axis=1))),1e-6)
                for z in (vel,acc):
                    z=z-z.mean(0); z/=max(np.sqrt(np.mean(np.sum(z*z,axis=1))),1e-6)
                    out.append(x.T@z/len(ii))
            return np.stack(out)
        sg=[signature(s,q,np.ones(len(q),bool),g,max(1,min(4,len(q)//8))) for s,q,g in src]
        tg=[]
        for r in train:
            sl=active(r); s=raw(r)[sl].astype(float); s[:,3:6]-=gyro_bias
            g=gravity_track(s[:,:3],s[:,3:6]); tg.append(signature(s,r['gt'][sl],r['v'][sl],g,5))
        ssig=np.mean([x for x in sg if x is not None],axis=0)
        tsig=np.mean([x for x in tg if x is not None],axis=0)
        def yaw_score(angle):
            rr=rot(target_gravity,angle)@R0
            return float(np.sum((rr@ssig)*tsig)/(max(np.linalg.norm(ssig)*np.linalg.norm(tsig),1e-10)))
        angles=np.linspace(-np.pi,np.pi,73)[:-1]; scores=np.array([yaw_score(t) for t in angles]); yaw=float(angles[scores.argmax()]); R=rot(target_gravity,yaw)@R0
        source_len=float(np.median([len(s) for s,_,_ in src])); k_med=float(np.clip(np.median(lengths)/source_len,args.stretch_min,args.stretch_max))
        source_step=np.concatenate([np.diff(q,axis=0) for _,q,_ in src]); shape_scale=max(float(np.sqrt(np.mean(source_step**2)))/k_med,.001)
        print('Source -> target gravity:',source_gravity.round(3),'->',target_gravity.round(3),flush=True)
        print(f'Yaw estimate {np.rad2deg(yaw):.1f} deg (signature similarity {scores.max():.3f}); median stretch {k_med:.2f}; median synthetic size {size_med:.1f} mm',flush=True)
        print('Target mean:',mean.round(4),'std:',std.round(4),'stationary noise:',noise.round(4),flush=True)
        print(f'Source training {len(src)}, validation {len(srcval)}; shape output scale={shape_scale:.5f}, metric output scale={metric_scale:.5f}',flush=True)

        def residual_stats(a, w, g):
            """Magnitude quantiles and short-lag dynamics; gravity estimate is approximate."""
            return np.column_stack((np.linalg.norm(a-g,axis=1),np.linalg.norm(w,axis=1)))
        def distribution(parts):
            u=np.concatenate(parts); return np.percentile(u,[10,50,90],axis=0)
        target_motion=[]
        for r in train_letters:
            ss=raw(r)[active(r)].astype(float); w=ss[:,3:6]-gyro_bias
            target_motion.append(residual_stats(ss[:,:3],w,gravity_track(ss[:,:3],w)))
        # Fit empirical gains only on physical TRAINING letters and German TRAINING
        # examples, with the same duration sampling scheme used for augmentation.
        # This is a signal-amplitude heuristic, not an exact mechanical conversion.
        rgfit=np.random.default_rng([seed,901]); original_motion=[]; stretched_motion=[]
        for i in rgfit.choice(len(src),min(len(src),512),replace=False):
            ss,q,g=src[i]; n0=len(ss)
            k=float(np.clip(float(rgfit.choice(lengths))*rgfit.uniform(.85,1.15)/n0,args.stretch_min,args.stretch_max))
            n=max(3,int(round((n0-1)*k))+1); k=(n-1)/(n0-1)
            original_motion.append(residual_stats(ss[:,:3],ss[:,3:6],g))
            stretched_motion.append(np.column_stack((np.linalg.norm(interp(ss[:,:3]-g,n)/(k*k),axis=1),np.linalg.norm(interp(ss[:,3:6],n)/k,axis=1))))
        tdist=distribution(target_motion); sdist=distribution(stretched_motion)
        gains=np.clip(tdist[1]/np.maximum(sdist[1],1e-8),[.1,.25],[60.,5.]) if revised else np.ones(2)
        if args.residual_gains is not None: gains=np.asarray(args.residual_gains,float)
        # Noise is added conservatively: source residuals already contain sensor noise.
        added_noise=noise*.25 if revised else noise
        distribution_report=dict(quantiles=[10,50,90],columns=['estimated_dynamic_acc_g','gyro_deg_s'],target=tdist.tolist(),original_source=distribution(original_motion).tolist(),stretched_source=sdist.tolist(),gain_corrected_stretched=(sdist*gains).tolist(),residual_gains=gains.tolist(),added_noise_std=added_noise.tolist(),notes='Estimated gravity residuals contain tilt error and noise. Gain fitting uses train only, pooled per-timestep quantiles, before size jitter and noise. Not an exact physical sensor model.')
        if revised:
            print('Motion magnitude quantiles (rows p10/p50/p90, columns residual g, gyro deg/s):',flush=True)
            for key in ('target','original_source','stretched_source','gain_corrected_stretched'):
                print(key, np.asarray(distribution_report[key]).round(5),flush=True)
            print('Empirical residual gains:',gains.round(3),flush=True)

    def labels(p,v,scale):
        # p begins at its own origin; unknown positions and nonadjacent
        # displacements are never supervised. First prediction anchors origin.
        y=np.zeros((len(p),6),np.float32); pos=(p-p[0])/scale
        y[:,2:4]=np.where(v[:,None],pos,0.); y[:,5]=v
        adj=v[1:]&v[:-1]
        y[1:,:2]=np.where(adj[:,None],np.diff(pos,axis=0),0.); y[1:,4]=adj
        return y
    def pad(s):
        s=(s-mean)/std
        return np.pad(s,((m.ctx-lookahead,lookahead),(0,0)),mode='edge').astype(np.float32)
    def pressure_shift(s, rg):
        # emulate imperfect contact timing without altering GT or deleting data
        shift=int(rg.integers(-3,4)); s=s.copy(); s[:,-1]=s[np.clip(np.arange(len(s))-shift,0,len(s)-1),-1]
        return s
    def target_example(r, metric=True, rg=None, pressure='tablet'):
        s=raw(r,pressure); a,b=r['a'],r['b']; sl=active(r)
        if rg is not None:
            # modest sensor gain/bias/noise; no arbitrary rotation of real data.
            s[:,:6]=s[:,:6]*rg.uniform(.97,1.03,6)+rg.normal(0,noise*.5,(1,6))
            s[:,:6]+=rg.normal(0,noise*.35,s[:,:6].shape)
            if not expanded: s=pressure_shift(s,rg)
        p=r['gt'][sl].copy(); v=r['v'][sl]
        if not metric: p=p/extent(p,v)
        return pad(s)[a:b+1+m.ctx],labels(p,v,metric_scale if metric else shape_scale)
    def source_example(record, rg, metric=False, augment=True):
        s,p,g=record; n0=len(s)
        # Draw durations from observed real writing, with a bounded stretch
        # ratio. No temporal compression of the live Arduino input.
        duration=float(rg.choice(lengths))*rg.uniform(.85,1.15) if augment else float(np.median(lengths))
        k=float(np.clip(duration/n0,args.stretch_min,args.stretch_max)); n=max(3,int(round((n0-1)*k))+1); k=(n-1)/(n0-1)
        rr=R
        if augment:
            rr=rot(target_gravity,np.deg2rad(rg.normal(0,args.yaw_jitter)))@rr
            rr=rot(rg.normal(size=3),np.deg2rad(rg.normal(0,args.tilt_jitter)))@rr
        # Under a constant time stretch, angular velocity scales by 1/k,
        # dynamic acceleration by 1/k^2; gravity is NOT divided by k^2.
        grav=interp(g,n); grav/=np.maximum(np.linalg.norm(grav,axis=1,keepdims=True),1e-8)
        dyn=interp(s[:,:3]-g,n)/(k*k)*gains[0]; gyro=interp(s[:,3:6],n)/k*gains[1]
        # Metric source sizes are synthetic, not recovered from the release.
        # Since original physical sizes are unknown, size labels are an explicit
        # approximation; keep variation modest and scale dynamic accel similarly.
        size=float(np.clip(rg.choice(sizes)*rg.uniform(.9,1.1),size_low,size_high)) if augment and metric else size_med
        if metric: dyn*=size/size_med
        a=(grav+dyn)@rr.T; w=gyro@rr.T+gyro_bias
        c=s[np.rint(np.linspace(0,n0-1,n)).astype(int),6:7]
        x=np.concatenate([a,w,c],axis=1); q=interp(p,n)*(size if metric else 1.)
        # Add stationary pre/post intervals; boundary transitions are approximate.
        pre=int(rg.integers(10,41)) if augment else 20; post=int(rg.integers(10,41)) if augment else 20
        left=np.r_[grav[0]@rr.T,gyro_bias,0.]; right=np.r_[grav[-1]@rr.T,gyro_bias,0.]
        x=np.vstack([np.repeat(left[None],pre,axis=0),x,np.repeat(right[None],post,axis=0)])
        q=np.vstack([np.repeat(q[:1],pre,axis=0),q,np.repeat(q[-1:],post,axis=0)])
        if augment:
            if revised:
                # Avoid injecting large random gravity gains that overwhelm motion.
                x[:,:6]*=rg.uniform(.985,1.015,6)
                x[:,:6]+=rg.normal(0,added_noise*.5,(1,6)); x[:,:6]+=rg.normal(0,added_noise,x[:,:6].shape)
            else:
                x[:,:6]*=rg.uniform(.90,1.10,6); x[:,:6]+=rg.normal(0,noise*.7,(1,6)); x[:,:6]+=rg.normal(0,noise,x[:,:6].shape)
            x=pressure_shift(x,rg)
        return pad(x.astype(np.float32)),labels(q,np.ones(len(q),bool),metric_scale if metric else shape_scale)

    def pack(examples):
        n=max(len(y) for _,y in examples); xx=np.empty((len(examples),n+m.ctx,nf),np.float32); yy=np.zeros((len(examples),n,6),np.float32)
        for i,(x,y) in enumerate(examples):
            if len(x)!=len(y)+m.ctx: raise ValueError('Context/label length mismatch')
            xx[i,:len(x)]=x; xx[i,len(x):]=x[-1]; yy[i,:len(y)]=y
        if not np.isfinite(xx).all() or not np.isfinite(yy).all(): raise ValueError('Nonfinite augmented batch')
        return xx,yy
    class Batches(keras.utils.PyDataset):
        def __init__(self,stage,tag):
            super().__init__(); self.stage=stage; self.tag=tag; self.epoch=0; self.refresh()
        def refresh(self):
            rg=np.random.default_rng([seed,self.tag,self.epoch]); st=self.stage
            if st=='source':
                self.items=[(0,i,j) for i in range(len(src)) for j in range(args.copies)]
            elif st=='mixed':
                # bounded source replay prevents drowning the scarce real data
                n=max(1,args.mixed_source); ii=rg.choice(len(src),n,replace=n>len(src)); self.items=[(0,int(i),j) for j,i in enumerate(ii)]
                self.items += [(1,i,j) for i in range(len(train)) for j in range(args.target_repeats)]
            else: self.items=[(1,i,j) for i in range(len(train)) for j in range(args.target_repeats)]
            rg.shuffle(self.items)
            # bucket similar lengths within shuffled blocks, limiting padding
            def length(item): return len(src[item[1]][0])*k_med if item[0]==0 else train[item[1]]['b']-train[item[1]]['a']+1
            bs=args.batch_size
            chunks=[]
            for start in range(0,len(self.items),bs*12):
                block=sorted(self.items[start:start+bs*12],key=length); chunks.extend([block[i:i+bs] for i in range(0,len(block),bs)])
            rg.shuffle(chunks); self.chunks=chunks
        def __len__(self): return len(self.chunks)
        def __getitem__(self,j):
            examples=[]
            for kind,i,copy in self.chunks[j]:
                rg=np.random.default_rng([seed,self.tag,self.epoch,kind,i,copy])
                if kind==0: ex=source_example(src[i],rg,metric=self.stage!='source')
                else:
                    # Tablet is ideal contact; also train on the actual button.
                    pressure='button' if rg.random()<args.button_mix else 'tablet'
                    ex=target_example(train[i],True,rg,pressure)
                examples.append(ex)
            return pack(examples)
        def on_epoch_end(self): self.epoch+=1; self.refresh()

    def network(fixed=False):
        x=keras.Input((m.w if fixed else None,nf),name='sensors'); z=x
        for d in m.d: z=keras.layers.Conv1D(filters,3,dilation_rate=d,padding='valid',activation='relu')(z)
        if fixed: z=keras.layers.Cropping1D((m.w-m.ctx-m.h,0))(z)
        return keras.Model(x,keras.layers.Dense(2,name='delta')(z))
    def pretrained(net):
        # Source standardized axes -> target standardized axes, approximate
        # orthogonal reorientation. No 2% head shrink. Because units/normalization
        # and dynamics differ, this is an initialization, not exact equivalence.
        w,b=m.conv[0]; w=w[:,[0,1,2,3,4,5,9],:].copy()
        w[:,:3,:]=np.einsum('ij,kjf->kif',R,w[:,:3,:]); w[:,3:6,:]=np.einsum('ij,kjf->kif',R,w[:,3:6,:])
        weights=[w,b.copy()]
        for ww,bb in m.conv[1:]: weights.extend([ww.copy(),bb.copy()])
        w,b=[x.copy() for x in m.dense]; ratio=m.scale/np.mean(m.scale); ratio[1]*=args.source_y_sign
        weights.extend([w*ratio,b*ratio]); net.set_weights(weights)

    def loss(y,p):
        # Per-character masked loss. A scale-normalized path term avoids
        # penalizing long sequences disproportionately. Motion weighting,
        # multi-step displacement and trajectory correlation oppose collapse.
        d,pos,dm,pm=y[...,:2],y[...,2:4],y[...,4],y[...,5]
        def avg(z,mask): return ops.sum(z*mask,axis=1)/ops.maximum(ops.sum(mask,axis=1),1.)
        def hub(e):
            e=ops.abs(e); return ops.mean(ops.where(e<=1.,.5*ops.square(e),e-.5),axis=-1)
        dn=ops.sqrt(ops.sum(ops.square(d),axis=-1)+1e-8)
        pn=ops.sqrt(ops.sum(ops.square(p),axis=-1)+1e-8)
        w=dm*(1.+ops.minimum(dn,3.))
        step=avg(hub(p-d),w)
        cos=ops.clip(ops.sum(d*p,axis=-1)/(dn*pn),-1.,1.)
        direction=avg(1.-cos,dm*ops.cast(dn>.15,p.dtype))
        path=ops.cumsum(p,axis=1); path=path-path[:,:1,:]
        pm3=pm[...,None]; count=ops.maximum(ops.sum(pm3,axis=1,keepdims=True),1.)
        a=(pos-ops.sum(pos*pm3,axis=1,keepdims=True)/count)*pm3
        b=(path-ops.sum(path*pm3,axis=1,keepdims=True)/count)*pm3
        ea=ops.sum(ops.square(a),axis=(1,2)); eb=ops.sum(ops.square(b),axis=(1,2))
        corr=ops.clip(ops.sum(a*b,axis=(1,2))/ops.sqrt((ea+1e-4)*(eb+1e-4)),-1.,1.)
        moving=ops.cast(ea>1e-3,p.dtype)
        radius=ops.sqrt(ea/ops.maximum(ops.sum(pm,axis=1),1.)+1.)
        pe=avg(ops.sum(ops.square(path-pos),axis=-1),pm)/(radius*radius)
        # Relative path extent: a near-zero predictor has a nonzero penalty.
        radius_pen=ops.square(ops.sqrt((eb+1e-4)/(ea+1e-4))-1.)*moving
        # 5-step displacement supervision from valid endpoints, including gaps
        # when both endpoints are known; no fabricated intermediate positions.
        valid5=pm[:,5:]*pm[:,:-5]
        multi=avg(hub(((path[:,5:]-path[:,:-5])-(pos[:,5:]-pos[:,:-5]))/5.),valid5)
        if revised:
            # For every lag use endpoint supervision, ignoring padded/missing
            # endpoints. Pad each sequence so even very short letters are safe.
            # Relative path terms still supervise the cumulative displacement.
            local=0.
            for lag in (10,20,40,80):
                pp=ops.pad(path,((0,0),(0,lag),(0,0)))
                qq=ops.pad(pos,((0,0),(0,lag),(0,0)))
                mm=ops.pad(pm,((0,0),(0,lag)))
                ok=mm[:,lag:]*pm
                err=((pp[:,lag:]-path)-(qq[:,lag:]-pos))/lag
                local+=avg(hub(err),ok)/4.
            return step+.15*direction+.25*multi+args.local_weight*local+.08*pe+.15*(1.-corr)*moving+.05*radius_pen
        return step+.15*direction+.25*multi+.08*pe+.15*(1.-corr)*moving+.05*radius_pen

    def infer(net,r,scale,pressure='tablet',normalized=False):
        x,_=target_example(r,not normalized,None,pressure)
        d=ops.convert_to_numpy(net(x[None],training=False))[0]*scale
        p=np.cumsum(d.astype(float),axis=0); return p-p[0]
    def score_rows(net,rr,stage,name,pressure='tablet',split='validation',zero=False):
        rows=[]; paths={}
        for r in rr:
            a,b=r['a'],r['b']; sl=active(r); gt=r['gt'][sl]-r['gt'][a]
            if zero: pred=np.zeros_like(gt)
            else: pred=infer(net,r,shape_scale*size_med if stage=='source' else metric_scale,pressure,stage=='source')
            row=metrics(gt,pred,r['v'][sl]); row.update(experiment=name,stage=stage,split=split,pressure=pressure,label=r['label'],id=r['id']);
            if revised: row.update(local_errors(gt,pred,r['v'][sl]))
            rows.append(row)
            p=np.full((len(r['s']),2),np.nan); p[sl]=pred; paths[r['id']]=p
        return rows,paths
    def local_errors(gt,pred,v):
        result={}
        for lag in (10,20,40,80):
            # Endpoints suffice to score net displacement across an interval.
            ok=v[lag:] & v[:-lag]
            e=(pred[lag:]-pred[:-lag])-(gt[lag:]-gt[:-lag])
            result[f'local_{lag*10}ms_rmse']=float(np.sqrt(np.mean(np.sum(e[ok]**2,axis=1)))) if ok.any() else None
        return result

    def signal_profile(seqs):
        # Autocorrelation of centered sensor channels, pooled across records.
        # These are raw total acceleration and angular velocity, not gravity residuals.
        def ac(lag):
            a=[]; b=[]
            for x in seqs:
                x=x[:,:6]-x[:,:6].mean(0)
                if len(x)>lag: a.append(x[:-lag]); b.append(x[lag:])
            if not a: return [None]*6
            a,b=np.concatenate(a),np.concatenate(b)
            return (np.sum(a*b,0)/np.maximum(np.sqrt(np.sum(a*a,0)*np.sum(b*b,0)),1e-10)).tolist()
        return dict(autocorrelation={str(l*10)+'ms':ac(l) for l in (1,5,10,20)},std=np.concatenate(seqs)[:,:6].std(0).tolist())

    if revised and not args.target_only:
        # Inspect complete synthetic inputs after gain, jitter, noise, padding.
        synth=[]
        for i in rgfit.choice(len(src),min(len(src),128),replace=False):
            xx,_=source_example(src[i],rgfit,True,True)
            xx=xx[m.ctx-lookahead:len(xx)-lookahead] if lookahead else xx[m.ctx:]
            synth.append(xx*std+mean)
        target_seq=[raw(r)[active(r)] for r in train_letters]
        distribution_report['target_signal_profile']=signal_profile(target_seq)
        distribution_report['synthetic_signal_profile']=signal_profile(synth)
        distribution_report['estimated_residual_to_noise_ratio']=dict(target=float(tdist[1,0]/max(np.linalg.norm(noise[:3]),1e-8)),synthetic=float(sdist[1,0]*gains[0]/max(np.linalg.norm(added_noise[:3]),1e-8)))
        (out/'sensor_diagnostics.json').write_text(json.dumps(distribution_report,indent=2))
        print('Saved sensor distribution diagnostics:',out/'sensor_diagnostics.json',flush=True)

    if args.diagnose_motion:
        # Deliberately fit just a few training recordings; no val/test used.
        chosen=[]
        for prefix in ('right','front','B','C','W'):
            opts=[r for r in train if r['label'].lower().startswith(prefix.lower()+'_')]
            if opts: chosen.append(max(opts,key=lambda r:r['v'][active(r)].mean()))
        if len(chosen)<3: raise ValueError('Need at least 3 training examples for overfit diagnostic')
        print('OVERFIT diagnostic (training examples ONLY):',[r['label'] for r in chosen],flush=True)
        keras.utils.set_random_seed(seed); net=network()
        xx,yy=pack([target_example(r,True,None,'button') for r in chosen])
        net.compile(optimizer=keras.optimizers.Adam(.001,clipnorm=1.),loss=loss)
        hist=net.fit(xx,yy,epochs=args.diagnostic_epochs,batch_size=len(chosen),verbose=0)
        rows=[]; paths={}; zero_paths={}
        for r in chosen:
            sl=active(r); gt=r['gt'][sl]-r['gt'][r['a']]; v=r['v'][sl]
            pred=infer(net,r,metric_scale,'button')
            for name,pred0 in [('zero_motion',np.zeros_like(gt)),('overfit',pred)]:
                row=metrics(gt,pred0,v); row.update(local_errors(gt,pred0,v),label=r['label'],experiment=name); rows.append(row)
            p=np.full((len(r['s']),2),np.nan); p[sl]=pred; paths[r['id']]=p
        df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False)
        plot(chosen,{'training_fit':paths},out/'trajectories.png',all_trials=True)
        cols=['position_rmse','shape_rmse','pearson']+[f'local_{lag*10}ms_rmse' for lag in (10,20,40,80)]
        report=df.groupby('experiment')[cols].mean(); print(report.round(4).to_string(),flush=True)
        z=report.loc['zero_motion']; f=report.loc['overfit']
        passed=bool(f.position_rmse<.5*z.position_rmse and f.pearson>.8 and f.shape_rmse<.6 and f.local_200ms_rmse<z.local_200ms_rmse)
        (out/'diagnostic.json').write_text(json.dumps(dict(training_ids=[r['id'] for r in chosen],epochs=args.diagnostic_epochs,initial_loss=float(hist.history['loss'][0]),final_loss=float(hist.history['loss'][-1]),passed=passed,criteria='Training-only: position RMSE < half zero-motion, Pearson > .8, shape RMSE < .6, 200 ms local RMSE < zero-motion. Heuristic, not evidence of generalization.'),indent=2))
        print('OVERFIT diagnostic passed:',passed,'; inspect',out/'trajectories.png',flush=True)
        if not passed: print('Do not launch the long experiment yet: inspect training alignment, supervision and model capacity.',flush=True)
        return

    def aggregate(rows): return {k:float(v) for k,v in summarize(pd.DataFrame(rows)).items()}
    zero_val=aggregate(score_rows(None,val,'metric','zero_motion',zero=True)[0])
    def criterion(z):
        # One scalar for selection, with explicit independent rejection criteria.
        return (z['position_rmse']/max(zero_val['position_rmse'],1e-8)+z['displacement_rmse']/max(zero_val['displacement_rmse'],1e-8)+z['shape_rmse']+z['normalized_dtw']+(1-z['pearson']))/5
    def acceptable(z):
        return bool(z['position_rmse']<zero_val['position_rmse'] and z['shape_rmse']<zero_val['shape_rmse'] and z['pearson']>0 and z['normalized_dtw']<zero_val['normalized_dtw'])

    histories={}; candidates=[]; allrows=[]
    for pressure in pressure_modes:
        allrows.extend(score_rows(None,val,'metric','zero_motion',pressure,zero=True)[0]); allrows.extend(score_rows(None,test,'metric','zero_motion',pressure,'test',True)[0])
    # Source validation shape-only diagnostics, not used to fit target parameters.
    def source_validation(net):
        values=[]
        for i,r in enumerate(srcval):
            x,y=source_example(r,np.random.default_rng([seed,999,i]),False,False)
            pred=ops.convert_to_numpy(net(x[None],training=False))[0]*shape_scale
            p=np.cumsum(pred,axis=0); p-=p[0]; q=y[:,2:4]*shape_scale
            a,b=shape(q),shape(p); values.append([np.sqrt(np.mean(np.sum((a-b)**2,axis=1))),np.mean(np.sum(a*b,axis=1))])
        return dict(trials=len(values),shape_rmse=float(np.mean(values,axis=0)[0]),pearson=float(np.mean(values,axis=0)[1]))

    def run_stage(net,stage,tag,lr,epochs,name):
        # Callback monitors target validation only. Restore the best target
        # validation LOSS during each stage; final stage selection uses all metrics.
        vx,vy=pack([source_example(r,np.random.default_rng([seed,999,i]),False,False) for i,r in enumerate(srcval)] if revised and stage=='source' else [target_example(r,stage!='source') for r in val])
        net.compile(optimizer=keras.optimizers.Adam(lr,clipnorm=1.),loss=loss)
        batches=Batches(stage,tag)
        monitor='val_loss'
        callbacks=[]
        if revised and stage!='source':
            # Prefer a checkpoint that passes validation on BOTH pressure modes.
            # Within each acceptance class minimize the same trajectory score
            # used for final model selection, not the surrogate loss.
            monitor='val_trajectory_score'
            class TrajectoryCheckpoint(keras.callbacks.Callback):
                best_accepted_score=float('inf'); best_accepted_weights=None; best_accepted_epoch=None
                def on_epoch_end(self,epoch,logs=None):
                    tablet=aggregate(score_rows(self.model,val,stage,name,'tablet')[0])
                    if expanded:
                        score=criterion(tablet); passed=acceptable(tablet)
                        logs['val_tablet_pearson']=tablet['pearson']; logs['val_tablet_position_rmse']=tablet['position_rmse']
                        if passed and score<self.best_accepted_score:
                            self.best_accepted_score=score; self.best_accepted_weights=self.model.get_weights(); self.best_accepted_epoch=epoch+1
                    else:
                        button=aggregate(score_rows(self.model,val,stage,name,'button')[0]); score=(criterion(tablet)+criterion(button))/2; passed=acceptable(tablet) and acceptable(button)
                        logs['val_button_pearson']=button['pearson']; logs['val_button_position_rmse']=button['position_rmse']
                    logs['val_trajectory_score']=float(score if (passed or expanded) else score+100.)
            trajectory_callback=TrajectoryCheckpoint(); callbacks.append(trajectory_callback)
        callbacks.extend([keras.callbacks.ReduceLROnPlateau(monitor=monitor,mode='min',factor=.5,patience=5,min_lr=1e-6),keras.callbacks.EarlyStopping(monitor=monitor,mode='min',patience=10,restore_best_weights=True)])
        dataset=batches
        if keras.backend.backend()=='tensorflow':
            # Explicit variable-length signatures prevent fixed-length inference
            # if the first two batches happen to have equal lengths.
            import tensorflow as tf
            def generator():
                for j in range(len(batches)): yield batches[j]
            dataset=tf.data.Dataset.from_generator(generator,output_signature=(tf.TensorSpec((None,None,nf),tf.float32),tf.TensorSpec((None,None,6),tf.float32)))
            dataset=dataset.apply(tf.data.experimental.assert_cardinality(len(batches)))
            class Refresh(keras.callbacks.Callback):
                def on_epoch_end(self,epoch,logs=None): batches.on_epoch_end()
            callbacks.append(Refresh())
        hist=net.fit(dataset,validation_data=(vx,vy),epochs=epochs,verbose=2,shuffle=False,callbacks=callbacks)
        if expanded and revised and stage!='source' and trajectory_callback.best_accepted_weights is not None:
            net.set_weights(trajectory_callback.best_accepted_weights)
            print('Restored best accepted tablet checkpoint, epoch',trajectory_callback.best_accepted_epoch,flush=True)
        histories[name]={k:[float(x) for x in v] for k,v in hist.history.items()}
        rows,_=score_rows(net,val,stage,name); agg=aggregate(rows); allrows.extend(rows)
        if expanded:
            c=dict(name=name,stage=stage,weights=[w.copy() for w in net.get_weights()],validation=agg,score=criterion(agg),accepted=acceptable(agg) and not bool(args.source_limit))
        else:
            button_rows,_=score_rows(net,val,stage,name,'button'); allrows.extend(button_rows); button_agg=aggregate(button_rows)
            c=dict(name=name,stage=stage,weights=[w.copy() for w in net.get_weights()],validation=agg,button_validation=button_agg,score=(criterion(agg)+criterion(button_agg))/2,accepted=acceptable(agg) and acceptable(button_agg) and not bool(args.source_limit))
        candidates.append(c)
        print(f'Validation {name}: position={agg["position_rmse"]:.3f} mm shape={agg["shape_rmse"]:.3f} Pearson={agg["pearson"]:.3f}; acceptance={c["accepted"]}',flush=True)
        return c

    if args.target_only:
        keras.utils.set_random_seed(seed)
        net=network()
        run_stage(net,'target',30,args.finetune_lr,args.finetune_epochs,'target_only_scratch')
    else:
        for branch_i,init in enumerate(('scratch','pretrained') if args.initializer=='both' else (args.initializer,)):
            keras.utils.set_random_seed(seed+branch_i); net=network()
            if init=='pretrained': pretrained(net)
            # Same augmentation seeds for both branches, to make the comparison fair.
            c=run_stage(net,'source',10,args.source_lr,args.source_epochs,f'{init}_source')
            c['source_validation']=source_validation(net)
            print('Augmented German validation:',c['source_validation'],flush=True)
            # Convert normalized displacement head to metric units with the median
            # TRAINING letter size, exactly preserving its predicted physical path.
            ww=net.get_weights(); factor=shape_scale*size_med/metric_scale; ww[-2]*=factor; ww[-1]*=factor; net.set_weights(ww)
            run_stage(net,'mixed',20,args.mixed_lr,args.mixed_epochs,f'{init}_mixed')
            run_stage(net,'target',30,args.finetune_lr,args.finetune_epochs,f'{init}_target')

    eligible=[c for c in candidates if c['accepted']]
    best=min(eligible or candidates,key=lambda c:c['score'])
    print(f'Validation-selected model: {best["name"]}; passes zero-motion acceptance: {best["accepted"]}',flush=True)
    # Compare stages on the already-used exploratory holdout ONLY after choosing.
    eval_net=network(); paths={}
    for c in candidates:
        eval_net.set_weights(c['weights'])
        for pressure in pressure_modes:
            rows,ps=score_rows(eval_net,test,c['stage'],c['name'],pressure,'test'); allrows.extend(rows)
            if c is best and pressure==('button' if args.target_only and not expanded else 'tablet'): paths[c['name']]=ps
    if cv_split is not None and not expanded:
        # Never calibrate on the outer holdout, nor export a deployment model.
        # Train and inner validation use the same target-only procedure as before.
        for pressure in ('tablet','button'):
            rows,_=score_rows(eval_net,train,best['stage'],best['name'],pressure,'train'); allrows.extend(rows)
        df=pd.DataFrame(allrows); df.to_csv(out/'metrics.csv',index=False)
        plot(test,paths,out/'trajectories.png',all_trials=True)
        cfg=dict(mode=cv_split['mode'],fold=cv_split['fold'],train=[r['id'] for r in train],validation=[r['id'] for r in val],test=[r['id'] for r in test],selected=best['name'],inner_accepted=best['accepted'],history=histories,mean=mean.tolist(),std=std.tolist(),metric_scale=metric_scale,learning_rate=args.finetune_lr,notes='Exploratory outer holdout; checkpoints selected only on inner validation. No source data, pretrained weights or baseline calibration. No deployment export. Trial contact and known start/end used only for offline scoring/cropping, tablet pressure oracle evaluated separately.')
        (out/'split.json').write_text(json.dumps(cfg,indent=2))
        return df
    # For expanded runs any baseline scale is fitted only on training directions.
    base=fit('original_baseline',m,[r for r in train if r.get('direction',bool(DIR.match(r['label']))) ] if expanded else dirs,'raw',args.scales,cal,False)
    for pressure in pressure_modes:
        for rr,split in [(val,'validation'),(test,'test')]:
            rows,ps=evaluate(m,base,rr,pressure,args.scales,cal)
            for row in rows: row.update(stage='original',split=split)
            allrows.extend(rows)
    fixed=network(True); fixed.set_weights(best['weights']); fixed.save(out/'tcn.keras')
    selected_scale=shape_scale*size_med if best['stage']=='source' else metric_scale
    norm=dict(m.n); norm.update(mean=mean,std=std,output_scale=np.full(2,selected_scale,np.float32),features=np.array(nf),input_units=np.array('Arduino g, deg/s, uT, binary' if use_mag else 'Arduino g, deg/s, binary'),output_units=np.array('approximate mm' if best['stage']=='source' else 'mm'),reverse_adapted=np.array(not args.target_only),target_only=np.array(args.target_only),accepted=np.array(best['accepted']),selected_stage=np.array(best['name']),trajectory_weight=np.array(.08),direction_weight=np.array(.15))
    norm.update(filters=np.array(filters),lookahead=np.array(lookahead))
    if expanded: norm.update(pressure_source=np.array('tablet_contact_only'),paper_validated=np.array(False),deployment_ready=np.array(False))
    np.savez(out/'normalization.npz',**norm)
    # Verify exact fixed-window export against full-sequence training network.
    exported=Model(out); r=val[0]; s=raw(r); exported.check(s[:min(333,len(s))]); eval_net.set_weights(best['weights'])
    full=np.cumsum(exported.predict(s).astype(float),axis=0); a,b=r['a'],r['b']; expected=infer(eval_net,r,selected_scale,'tablet',best['stage']=='source')
    np.testing.assert_allclose(full[a:b+1]-full[a],expected,rtol=1e-3,atol=2e-3)
    df=pd.DataFrame(allrows)
    if expanded:
        byid={r['id']:r['group'] for r in train+val+test}; unseen=set(cv_split['unseen_groups'])
        df['group']=df.id.map(byid); df['evaluation_kind']=np.where(df.split=='test',np.where(df.group.isin(unseen),'unseen_type','unseen_repetition'),df.split)
        # Also report training fit for the selected model, not used for selection.
        rr,_=score_rows(eval_net,train,best['stage'],best['name'],'tablet','train'); tf=pd.DataFrame(rr); tf['group']=tf.id.map(byid); tf['evaluation_kind']='train'; df=pd.concat([df,tf],ignore_index=True)
        sub=[]
        for (kind,exp),g in df.groupby(['evaluation_kind','experiment']):
            row=dict(evaluation_kind=kind,experiment=exp,trials=len(g),**summarize(g)); row.update({k:g[k].mean() for k in g if k.startswith('local_')}); sub.append(row)
        sub=pd.DataFrame(sub); sub.to_csv(out/'generalization_summary.csv',index=False); print('Expanded holdout breakdown:\n',sub.round(4).to_string(index=False),flush=True)
    df.to_csv(out/'metrics.csv',index=False)
    summary=pd.DataFrame([dict(split=s,experiment=e,pressure=p,trials=len(g),**summarize(g)) for (s,e,p),g in df.groupby(['split','experiment','pressure'],sort=False)])
    if expanded: summary.to_csv(out/'summary.csv',index=False)
    print('\nEXPANDED RESULTS (exploratory same-writer holdout; mm except shape/nDTW/Pearson/coverage):' if expanded else '\nREVERSE ADAPTATION RESULTS (test already inspected in earlier experiments; mm except shape/nDTW/Pearson/coverage):')
    print(summary.round(4).to_string(index=False))
    if expanded:
        # Pages keep each plot readable. All test recordings are plotted.
        for i in range(0,len(test),25): plot(test[i:i+25],paths,out/('trajectories.png' if i==0 else f'trajectories_{i//25+1}.png'),all_trials=True)
    else: plot(test,paths,out/'trajectories.png',all_trials=True)
    cfg=dict(train=[r['id'] for r in train],validation=[r['id'] for r in val],test=[r['id'] for r in test],selected=best['name'],accepted=best['accepted'],zero_validation=zero_val,candidates=[{k:v for k,v in c.items() if k!='weights'} for c in candidates],history=histories,source_y_sign=args.source_y_sign,source_gravity=source_gravity.tolist(),target_gravity=target_gravity.tolist(),source_to_target_rotation=R.tolist(),yaw_deg=float(np.rad2deg(yaw)),yaw_signature_similarity=float(scores.max()),stretch_bounds=[args.stretch_min,args.stretch_max],median_stretch=k_med,median_size_mm=size_med,training_size_mm=sizes.tolist(),target_noise=noise.tolist(),mean=mean.tolist(),std=std.tolist(),shape_scale=shape_scale,metric_scale=metric_scale,scales=list(args.scales),source_train_count=len(src),source_val_count=len(srcval),copies=args.copies,source_epochs=args.source_epochs,mixed_epochs=args.mixed_epochs,finetune_epochs=args.finetune_epochs,mixed_source=args.mixed_source,target_repeats=args.target_repeats,button_mix=args.button_mix,notes='Source-to-target approximation: gravity track from gyro and accelerometer; uncertain unit conversion/yaw; synthetic metric sizes; source target timing approximate. Target-only statistics and train-only geometry. Test letters already inspected, exploratory, same writer. Acceptance requires lower validation position RMSE, shape RMSE and normalized DTW than zero motion, positive Pearson with both tablet and button pressure. Limited-source smoke runs are never accepted. A saved rejected model is not suitable for deployment. No per-test GT alignment or resizing. Model input is raw Arduino g, deg/s and binary pressure; normalization externally applied.')
    if revised: cfg.update(motion_v2=True,residual_gains=gains.tolist(),local_weight=args.local_weight,source_validation_monitor='transformed German validation loss',mixed_validation_monitor='joint tablet/button trajectory score with acceptance penalty')
    if args.target_only:
        for key in ('source_y_sign','source_gravity','source_to_target_rotation','yaw_deg','yaw_signature_similarity','stretch_bounds','median_stretch','shape_scale','copies','source_epochs','mixed_epochs','mixed_source','residual_gains','source_validation_monitor','mixed_validation_monitor'):
            cfg.pop(key,None)
        cfg.update(target_only=True, initializer='scratch', target_learning_rate=args.finetune_lr,
                   source_train_count=0, source_val_count=0,
                   notes='Target-only from random initialization. No German dataset or pretrained weights used for training; reference config supplies architecture only. Original model evaluated separately as a comparator. Target statistics fit on train only. Validation selects checkpoint using tablet and button trajectory metrics. Test letters already inspected; exploratory, same writer. No per-test GT alignment or resizing.')
    if expanded:
        cfg.update(expanded=True,pressure_source='tablet_contact_only',button_mix=0.,features=nf,unseen_groups=cv_split['unseen_groups'],known_test_ids=cv_split['known_test_ids'],split_seed=args.split_seed,mixed_validation_monitor='tablet trajectory score, smooth checkpoint objective; independent acceptance gate',notes='New tablet recordings; same writer, exploratory holdout. No button input or fallback. Unknown contact encoded as zero and unknown coordinates masked. Acceptance is on tablet validation only, not evidence of paper deployment. Train-only normalization, no test alignment/resizing. Old session excluded unless explicitly supplied. Source transforms approximate when used.')
    cfg.update(window=m.w,filters=filters,lookahead=lookahead,lookahead_ms=1000*lookahead/m.hz,
               hop=m.h,hz=m.hz,dilations=list(m.d),features=nf,trainable_parameters=int(fixed.count_params()),
               reference_model=dict(path=str(m.folder),filters=m.filters,lookahead=m.la,window=m.w,features=m.f))
    (out/'split.json').write_text(json.dumps(cfg,indent=2))
    if revised:
        localcols=[c for c in df if c.startswith('local_')]
        if localcols: print('Local displacement RMSE (mm; per-trial mean):\n',df.groupby(['split','experiment','pressure'])[localcols].mean().round(4).to_string(),flush=True)
    print('Saved model, normalization, metrics, trajectories and split in',out,flush=True)
    if not best['accepted']: print('WARNING: no candidate passed validation acceptance; do not deploy this model.',flush=True)
    if expanded: print('Tablet-only offline evaluation. Paper deployment is NOT validated, even if acceptance is True.',flush=True)



def generalization(m, dirs, letters, recs, cal, args):
    """Exploratory grouped CV on the original development pool only.
    A/O/Z and H/S are excluded; new named motions/letters are included only if
    present in the supplied recordings and not in those reserved groups.
    """
    import copy, keras
    group=lambda r:r['label'].rsplit('_',1)[0].upper()
    # Existing directional groups use the name before the first underscore.
    key=lambda r: (r['label'].split('_',1)[0].upper() if DIR.match(r['label']) else group(r))
    pool=dirs+[r for r in letters if group(r) not in {'A','O','Z','H','S'}]
    groups={}
    for r in sorted(pool,key=lambda r:r['id']): groups.setdefault(key(r),[]).append(r)
    direction_keys=sorted({key(r) for r in dirs})
    character_keys=sorted(k for k in groups if len(k)==1 and k.isalpha() and k not in direction_keys)
    jobs=[]
    def add(mode, fold, test, inner_group=None):
        excluded={r['id'] for r in test}; rest=[r for r in pool if r['id'] not in excluded]
        if inner_group is not None:
            val=[r for r in rest if key(r)==inner_group]
        else:
            # Separate inner repetitions; never remove the last training example
            # of a group. Select up to four groups deterministically per fold.
            by={}
            for r in rest: by.setdefault(key(r),[]).append(r)
            eligible=sorted(k for k,v in by.items() if len(v)>=2)
            rng=np.random.default_rng([int(m.n['seed']),len(jobs),83]); rng.shuffle(eligible)
            val=[by[k][int(rng.integers(len(by[k])))] for k in eligible[:4]]
        vid={r['id'] for r in val}; train=[r for r in rest if r['id'] not in vid]
        if not test or not val or not any(not DIR.match(r['label']) for r in train): raise ValueError(f'Insufficient independent recordings for {mode}/{fold}')
        jobs.append(dict(mode=mode,fold=fold,train=train,validation=val,test=test))
    modes=['repetition','direction','character'] if args.generalization=='all' else [args.generalization]
    if 'repetition' in modes:
        # For the original dataset every group has three repetitions. With
        # additional data distribute all repetitions across up to three folds.
        eligible={k:v for k,v in groups.items() if len(v)>=3}
        if not eligible: raise ValueError('Need groups with >=3 repetitions')
        for i in range(3):
            test=[r for v in eligible.values() for j,r in enumerate(v) if j%3==i]
            add('repetition',f'fold_{i+1}',test)
    if 'direction' in modes:
        for k in direction_keys: add('direction',k.lower(),groups[k])
    if 'character' in modes:
        if len(character_keys)<3: raise ValueError('Need >=3 character groups for separate train/validation/test')
        for i,k in enumerate(character_keys):
            add('character',k,groups[k],character_keys[(i+1)%len(character_keys)])
    if args.cv_max_folds:
        jobs=[j for mode in modes for j in [x for x in jobs if x['mode']==mode][:args.cv_max_folds]]
    args=copy.copy(args); args.target_only=True; args.initializer='scratch'
    root=args.out; root.mkdir(parents=True,exist_ok=True)
    frames=[]
    for i,j in enumerate(jobs):
        print(f'GENERALIZATION {i+1}/{len(jobs)} {j["mode"]}/{j["fold"]}: train={len(j["train"])} inner val={len(j["validation"])} outer test={len(j["test"])}',flush=True)
        keras.backend.clear_session()
        frame=reverse_adapt(m,dirs,letters,recs,cal,args,cv_split=j)
        frame['mode']=j['mode']; frame['fold']=j['fold']; frames.append(frame)
        pd.concat(frames,ignore_index=True).to_csv(root/'metrics.csv',index=False)
    df=pd.concat(frames,ignore_index=True); rows=[]
    for (mode,split,experiment,pressure),g in df.groupby(['mode','split','experiment','pressure']):
        row=dict(mode=mode,split=split,experiment=experiment,pressure=pressure,trials=len(g),folds=g.fold.nunique(),**summarize(g))
        row.update({k:g[k].mean() for k in g if k.startswith('local_')}); rows.append(row)
    summary=pd.DataFrame(rows); summary.to_csv(root/'summary.csv',index=False)
    print('OUTER HOLDOUT RESULTS (no outer checkpoint selection):\n',summary.query('split == "test" and pressure == "button"').round(4).to_string(index=False),flush=True)
    print('Saved exploratory cross-validation metrics and fold plots in',root,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,default=default_model()); p.add_argument('--recordings',type=Path,default=HERE/'smart_pen_gt'/'recordings'); p.add_argument('--data',type=Path,default=ROOT/'dataset'); p.add_argument('--out',type=Path,default=HERE/'real_pen_results')
    for flag in ('compare','baseline','calibrate','evaluate','no-mag','train-no-mag','adapt','reverse-adapt','diagnose-motion','motion-v2','target-only','all'): p.add_argument('--'+flag,action='store_true')
    p.add_argument('--expanded',action='store_true',help='New tablet dataset: case-sensitive labels, tablet-only pressure and fixed grouped split')
    p.add_argument('--with-mag',action='store_true',help='Expanded target-only magnetometer ablation (10 inputs)')
    p.add_argument('--lookahead',type=int,default=None,help='Future samples for expanded target-only scratch training (default: reference; 0 is causal)')
    p.add_argument('--filters',type=int,default=None,help='Conv1D filters per layer for expanded target-only scratch training (default: reference)')
    p.add_argument('--older-recordings',type=Path,help='Optional older recording archive; training only, excluding held-out types')
    p.add_argument('--split-seed',type=int,default=149,help='Fixed expanded development split seed; do not tune on test')
    p.add_argument('--generalization',choices=('all','repetition','direction','character'),help='Target-only grouped exploratory cross-validation; no model export')
    p.add_argument('--cv-max-folds',type=int,default=0,help='Limit folds per mode for smoke tests (0=all)')
    p.add_argument('--diagnostic-epochs',type=int,default=300,help='Training-only overfit check; no deployment model exported')
    p.add_argument('--residual-gains',nargs=2,type=float,metavar=('ACC','GYRO'),help='Override empirical gains for motion-v2 only')
    p.add_argument('--local-weight',type=float,default=1.,help='Weight of multiscale local displacement supervision')
    p.add_argument('--copies',type=int,default=10,help='Synthetic source variants per source recording per pretraining epoch')
    p.add_argument('--source-epochs',type=int,default=20); p.add_argument('--mixed-epochs',type=int,default=20); p.add_argument('--finetune-epochs',type=int,default=60)
    p.add_argument('--source-lr',type=float,default=1e-3); p.add_argument('--mixed-lr',type=float,default=3e-4); p.add_argument('--finetune-lr',type=float,default=1e-4)
    p.add_argument('--initializer',choices=('both','scratch','pretrained'),default='both'); p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--stretch-min',type=float,default=1.5); p.add_argument('--stretch-max',type=float,default=12.); p.add_argument('--yaw-jitter',type=float,default=15.); p.add_argument('--tilt-jitter',type=float,default=10.)
    p.add_argument('--source-y-sign',type=int,choices=(-1,1),default=-1); p.add_argument('--mixed-source',type=int,default=256); p.add_argument('--target-repeats',type=int,default=8); p.add_argument('--button-mix',type=float,default=.25)
    p.add_argument('--source-limit',type=int,default=0,help='Limit German train and validation for a smoke test only'); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--adapt-lr',type=float,default=1e-3); p.add_argument('--epochs',type=int); p.add_argument('--pressure',choices=('tablet','button','both'),default='both'); p.add_argument('--scales',nargs=3,type=float,default=SCALES,metavar=('ACC','GYRO','MAG')); a=p.parse_args()
    architecture_override = a.lookahead is not None or a.filters is not None
    if architecture_override and not (a.expanded and a.target_only and not a.reverse_adapt):
        p.error('--lookahead and --filters currently support --expanded --target-only only (scratch training)')
    if a.lookahead is not None and a.lookahead < 0: p.error('--lookahead must be nonnegative')
    if a.filters is not None and a.filters < 1: p.error('--filters must be positive')
    if a.expanded:
        if not (a.target_only ^ a.reverse_adapt) or any((a.generalization,a.compare,a.baseline,a.calibrate,a.evaluate,a.no_mag,a.train_no_mag,a.adapt,a.diagnose_motion,a.all)): p.error('--expanded requires exactly one of --target-only or --reverse-adapt')
        if a.with_mag and not a.target_only: p.error('--with-mag is a target-only ablation')
        if a.target_only and (a.initializer=='pretrained' or a.source_limit): p.error('Expanded target-only must start from scratch')
        a.motion_v2=True; a.button_mix=0.
        auto_expanded_out = a.out == HERE/'real_pen_results'
        if a.recordings==HERE/'smart_pen_gt'/'recordings': a.recordings=HERE/'smart_pen_gt'/'new_recordings.zip'
        # New sessions have much shorter contact intervals; allow compression as well.
        if a.stretch_min==1.5 and a.stretch_max==12.: a.stretch_min,a.stretch_max=.5,4.
        if min(a.finetune_epochs,a.source_epochs,a.mixed_epochs,a.copies,a.batch_size,a.target_repeats,a.mixed_source,a.threads)<1 or min(a.source_lr,a.mixed_lr,a.finetune_lr)<=0 or not 0<a.stretch_min<=a.stretch_max or a.local_weight<0: p.error('Invalid expanded training settings')
    elif a.with_mag or a.older_recordings: p.error('--with-mag and --older-recordings require --expanded')
    if not any((a.compare,a.baseline,a.calibrate,a.evaluate,a.no_mag,a.train_no_mag,a.adapt,a.reverse_adapt,a.diagnose_motion,a.target_only,a.generalization,a.all)): a.all=True
    if not a.expanded and (a.motion_v2 or a.diagnose_motion or a.target_only) and a.out==HERE/'real_pen_results': a.out=a.out/'motion_v2'
    if a.generalization:
        if any((a.compare,a.baseline,a.calibrate,a.evaluate,a.no_mag,a.train_no_mag,a.adapt,a.reverse_adapt,a.diagnose_motion,a.target_only,a.all,a.source_limit,a.residual_gains is not None)) or a.initializer=='pretrained': p.error('--generalization is a standalone scratch control')
        if min(a.finetune_epochs,a.batch_size,a.target_repeats,a.threads)<1 or a.finetune_lr<=0 or a.local_weight<0 or a.cv_max_folds<0 or not 0<=a.button_mix<=1: p.error('Invalid generalization settings')
        if a.out==HERE/'real_pen_results': a.out=a.out/'generalization'
    m=Model(a.model_dir); assert m.f==10
    if a.expanded:
        la = m.la if a.lookahead is None else a.lookahead
        filters = m.filters if a.filters is None else a.filters
        if not 0 <= la <= m.ctx: p.error(f'--lookahead must be between 0 and {m.ctx} for this receptive field')
        if auto_expanded_out:
            name = 'physical_mag' if a.with_mag else 'physical' if a.target_only else 'reverse_'+a.initializer
            if architecture_override: name += f'_F{filters}_L{la}'
            if a.older_recordings: name += '_with_older'
            a.out = HERE/'real_pen_results'/'expanded'/name
        # Refuse any pre-existing contents, including partial earlier runs.
        if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
            p.error(f'Output already exists and is not empty: {a.out}. Choose a fresh --out directory.')
        print('Expanded output:', a.out, flush=True)
    if (m.w,m.filters,m.la)!=(144,12,30): print('WARNING: reference differs from confirmed best 144/12/30 model')
    print(f'Model {m.folder}: window={m.w}, filters={m.filters}, lookahead={m.la}, hop={m.h}, Hz={m.hz}',flush=True)
    print('Nominal unit scales:',a.scales)
    rec=load_recordings(a.recordings); cal=sensor_cal(rec)
    if a.expanded:
        dirs,letters,audit=prepare_expanded(rec)
        if a.with_mag:
            bad={r['id'] for r in dirs+letters if not np.isfinite(r['s'][:,6:9]).all()}
            if bad: raise ValueError('Nonfinite magnetometer in base split; resolve before comparing: '+str(sorted(bad)))
        job=expanded_split(dirs,letters,a.split_seed)
        if a.older_recordings:
            od,ol,oa=prepare_expanded(load_recordings(a.older_recordings)); reserved=set(job['unseen_groups']); ids={r['id'] for r in dirs+letters}
            additional=[r for r in od+ol if r['group'] not in reserved and r['id'] not in ids]
            if a.with_mag and any(not np.isfinite(r['s'][:,6:9]).all() for r in additional): raise ValueError('Nonfinite older magnetometer data')
            job['train']+=additional; print('Older training-only examples added:',len(additional),flush=True)
            audit=pd.concat([audit.assign(session='new'),oa.assign(session='older')],ignore_index=True)
        a.out.mkdir(parents=True,exist_ok=True)
        manifest=dict(seed=a.split_seed,unseen_groups=job['unseen_groups'],known_test_ids=job['known_test_ids'],**{k:[r['id'] for r in job[k]] for k in ('train','validation','test')})
        mp=a.out/'dataset_split.json'
        if mp.exists(): raise ValueError('Expanded output already has a split; choose a new --out folder to preserve past results')
        # Exclusive creation also prevents simultaneous runs sharing a directory.
        with mp.open('x',encoding='utf-8') as f: json.dump(manifest,f,indent=2)
        audit.to_csv(a.out/'dataset_audit.csv',index=False)
        print(f'Expanded dataset: {len(rec)} recordings, {len(dirs)+len(letters)} usable; train/val/test: '+str([len(job[k]) for k in ('train','validation','test')]),flush=True)
        print('Unseen types:',job['unseen_groups'],'; known repetitions:',len(job['known_test_ids']),flush=True)
        print('Pressure: stylus only; all physical button readings ignored; magnetometer inputs:',a.with_mag,flush=True)
        reverse_adapt(m,dirs,letters,rec,cal,a,cv_split=job); return
    dirs,letters=prepare(rec); print(len(rec),'recordings;',len(dirs),'directions;',len(letters),'handwriting trials')
    m.check(features(dirs[0],m,np.eye(3),'raw','tablet',a.scales,cal,False)[:333]); print('Window equivalence check passed')
    if a.generalization:
        generalization(m,dirs,letters,rec,cal,a); return
    if a.motion_v2 and not (a.reverse_adapt or a.diagnose_motion or a.target_only): p.error('--motion-v2 requires --reverse-adapt, --diagnose-motion or --target-only')
    if a.target_only and (a.reverse_adapt or a.diagnose_motion or a.adapt or a.train_no_mag or a.all or a.initializer=='pretrained' or a.source_limit): p.error('--target-only is a standalone scratch experiment; do not combine with other training modes or --source-limit')
    if a.diagnostic_epochs<1 or a.local_weight<0 or (a.residual_gains is not None and (not (a.motion_v2 or a.diagnose_motion) or min(a.residual_gains)<=0)): p.error('Invalid diagnostic epochs, local loss weight or residual gains')
    if a.diagnose_motion:
        reverse_adapt(m,dirs,letters,rec,cal,a)
        return
    if a.reverse_adapt or a.target_only:
        if a.epochs is not None: p.error('For --reverse-adapt use --source-epochs, --mixed-epochs and --finetune-epochs, not --epochs.')
        if min(a.copies,a.source_epochs,a.mixed_epochs,a.finetune_epochs,a.batch_size,a.mixed_source,a.target_repeats,a.threads)<1 or not (0<=a.button_mix<=1) or not (0<a.stretch_min<=a.stretch_max) or a.source_limit<0 or min(a.source_lr,a.mixed_lr,a.finetune_lr)<=0 or min(a.scales)<=0:
            p.error('Reverse adaptation requires positive epochs, batch size, rates, counts, scales and ordered positive stretch bounds; button mix must be between 0 and 1.')
        reverse_adapt(m,dirs,letters,rec,cal,a)
        if a.target_only: return
        if not any((a.compare,a.baseline,a.calibrate,a.evaluate,a.no_mag,a.train_no_mag,a.adapt,a.all)): return
    if a.adapt:
        adapt_model(m,dirs,letters,cal,a)
        if not any((a.compare,a.baseline,a.calibrate,a.evaluate,a.no_mag,a.train_no_mag,a.all)): return
    if a.compare or a.all: compare(m,dirs,letters,a.data,a.scales,cal)
    ex=[]
    if a.all or a.baseline or a.evaluate: ex.append((m,fit('baseline',m,dirs,'raw',a.scales,cal,False)))
    if a.all or a.calibrate or a.evaluate:
        for name,mag in [('axis_output_calibrated','raw'),('mag_calibrated','corrected')]: ex.append((m,fit(name,m,dirs,mag,a.scales,cal)))
    if a.all or a.no_mag or a.evaluate: ex.append((m,fit('mag_suppressed',m,dirs,'suppressed',a.scales,cal)))
    if a.train_no_mag:
        mm=train_no_mag(m,a.data,a.out/'no_mag_model',a.epochs or int(m.n['max_epochs'])); ex.append((mm,fit('trained_no_mag',mm,dirs,'none',a.scales,cal)))
    elif (a.all or a.evaluate) and (a.out/'no_mag_model'/'tcn.keras').exists():
        mm=Model(a.out/'no_mag_model'); ex.append((mm,fit('trained_no_mag',mm,dirs,'none',a.scales,cal)))
    if not ex: return
    a.out.mkdir(parents=True,exist_ok=True)
    config=dict(scales=list(a.scales),reference=str(m.folder),gyro_bias=cal[0].tolist(),mag_offset=cal[1].tolist(),mag_scale=cal[2].tolist(),calibration_ids=[r['id'] for r in dirs],heldout_ids=[r['id'] for r in letters],experiments=[e for _,e in ex],notes='Provisional raw-count conversion. One shared proper sensor-axis rotation; one output similarity (reflection allowed). Fit only on directions. LOO used for selection, not independent validation. Baseline fits scale only. Unknown tablet contact falls back to button. Missing ground truth not interpolated or scored.')
    (a.out/'calibration.json').write_text(json.dumps(config,indent=2)); rows=[]; paths={}
    for model,e in ex:
        for pressure in (['tablet','button'] if a.pressure=='both' else [a.pressure]):
            rr,pp=evaluate(model,e,letters,pressure,a.scales,cal); rows.extend(rr)
            if pressure==('button' if a.pressure=='button' else 'tablet'): paths[e['name']]=pp
    df=pd.DataFrame(rows); df.to_csv(a.out/'metrics.csv',index=False)
    print('\nHELD-OUT RESULTS (mm except shape RMSE, normalized DTW, Pearson, coverage):')
    print(pd.DataFrame([dict(experiment=e,pressure=p,trials=len(g),**summarize(g)) for (e,p),g in df.groupby(['experiment','pressure'],sort=False)]).round(4).to_string(index=False))
    plot(letters,paths,a.out/'trajectories.png'); print('Saved calibration.json, metrics.csv, trajectories.png in',a.out)

if __name__=='__main__': main()
