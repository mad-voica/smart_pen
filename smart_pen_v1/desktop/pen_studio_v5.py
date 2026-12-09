"""Smart Pen V1: live orientation and experimental inertial drawing.
Run with the existing 20-byte SmartPenV1 BLE firmware.
Requires bleak and a Python installation with Tk support.
"""
import asyncio
import csv
from pathlib import Path
from datetime import datetime
import math
import queue
import struct
import threading
import time
import tkinter as tk
from tkinter import ttk
from bleak import BleakScanner, BleakClient

NAME = 'SmartPenV1'
UUID = '19b10001-e8f2-537e-4f6c-d104768a1214'
G = 9.80665

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def scale(a,k): return tuple(x*k for x in a)
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def norm(a): return math.sqrt(dot(a,a))
def unit(a):
    n=norm(a)
    return scale(a,1/n) if n>1e-12 else a

def mul(a,b):
    w,x,y,z=a; v,i,j,k=b
    return (w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v)
def conj(q): return (q[0],-q[1],-q[2],-q[3])
def rotate(q,v): return mul(mul(q,(0,*v)),conj(q))[1:]
def from_to(a,b):
    a,b=unit(a),unit(b); d=max(-1,min(1,dot(a,b)))
    if d < -0.99999:
        axis=unit(cross(a,(1,0,0) if abs(a[0])<0.9 else (0,1,0)))
        return (0,*axis)
    return unit((1+d,*cross(a,b)))

def attitude_step(q, a, g, bias, gmag, dt):
    omega=scale(sub(g,bias),math.pi/180)
    # Do not gate recovery on the existing orientation error: that locks out
    # gravity correction precisely when the estimate has drifted.
    near_g=abs(norm(a)-gmag)
    trust=max(0.,1.-near_g/.12)
    gain=2.5*trust
    predicted=rotate(conj(q),(0,0,1))
    omega=add(omega,scale(cross(unit(a),predicted),gain))
    angle=norm(omega)*dt
    if angle>1e-9:
        q=unit(mul(q,(math.cos(angle/2),*scale(unit(omega),math.sin(angle/2)))))
    return q

def rest_candidate(window, bias, gmag):
    if len(window)<8 or window[-1][0]-window[0][0]<.20: return False
    aa=average([x[1] for x in window]); gg=average([x[2] for x in window])
    ar=math.sqrt(sum(norm(sub(x[1],aa))**2 for x in window)/len(window))
    gr=math.sqrt(sum(norm(sub(x[2],gg))**2 for x in window)/len(window))
    return abs(norm(aa)-gmag)<.035 and ar<.018 and gr<2.5 and norm(sub(gg,bias))<5.

def reconstruct(rows):
    # Trapezoidal integration with a zero-velocity constraint at both ends.
    if len(rows)<3: return []
    t0=rows[0][0]; duration=rows[-1][0]-t0
    if duration<=0: return []
    velocity=[(0.,0.)]
    for (t,a),(u,b) in zip(rows,rows[1:]):
        dt=u-t
        velocity.append(add(velocity[-1],scale(add(a,b),dt/2)))
    end=velocity[-1]
    corrected=[sub(v,scale(end,(t-t0)/duration)) for (t,_),v in zip(rows,velocity)]
    points=[(0.,0.)]
    for i in range(1,len(rows)):
        dt=rows[i][0]-rows[i-1][0]
        points.append(add(points[-1],scale(add(corrected[i-1],corrected[i]),dt/2)))
    return points

def reconstruct_local(rows, quiet, min_quiet=.30):
    # Only sustained low-motion windows are candidate zero-velocity anchors.
    # Constant-speed motion can look stationary to an IMU; this is a heuristic.
    anchors = [0]
    i = 0
    while i < len(rows):
        if not quiet[i]:
            i += 1
            continue
        j = i + 1
        while j < len(rows) and quiet[j]: j += 1
        if rows[j-1][0] - rows[i][0] >= min_quiet:
            anchors.extend([i, j-1])
        i = j
    anchors = sorted(set(anchors + [len(rows)-1]))
    points = [(0.,0.)]
    for a,b in zip(anchors,anchors[1:]):
        if all(quiet[a:b+1]) and rows[b][0]-rows[a][0]>=min_quiet:
            seg = [(0.,0.)]*(b-a+1)
        else:
            seg = reconstruct(rows[a:b+1])
            if not seg: seg = [(0.,0.)]*(b-a+1)
        origin = points[-1]
        points.extend(add(origin,v) for v in seg[1:])
    return points

def average(rows): return tuple(sum(col)/len(rows) for col in zip(*rows))

def replay_stroke(raw, local=True):
    """Offline inertial reconstruction. No label or shape template is used.
    Uniform sequence timing is an approximation until firmware timestamps exist.
    Gyro propagation between quiet anchors avoids interpreting writing acceleration
    as gravity. Quiet anchors constrain tilt, not absolute yaw or position.
    """
    n=len(raw)
    if n<3: return [], 0, 0.
    dt=(raw[-1][0]-raw[0][0])/(n-1)
    if not .005<dt<.1: return [],0,0.
    a=[r[2:5] for r in raw]; g=[r[5:8] for r in raw]
    bias=raw[0][20:23]; gmag=raw[0][23]
    quiet=[bool(r[18]) for r in raw]
    runs=[]; i=0
    while i<n:
        if not quiet[i]: i+=1; continue
        j=i+1
        while j<n and quiet[j]: j+=1
        if (j-i)*dt>=.20: runs.append((i,j-1))
        i=j
    # Propagate gyro-only attitudes, beginning with live heading estimate.
    qs=[unit(raw[0][11:15])]
    for i in range(1,n):
        omega=scale(sub(scale(add(g[i-1],g[i]),.5),bias),math.pi/180)
        ang=norm(omega)*dt
        dq=(math.cos(ang/2),*scale(unit(omega),math.sin(ang/2)))
        qs.append(unit(mul(qs[-1],dq)))
    # Estimate world-frame tilt corrections from quiet windows; interpolate
    # smoothly between them instead of applying abrupt corrections in motion.
    anchors=[]
    for i,j in runs:
        k=(i+j)//2
        mean=average([rotate(qs[u],a[u]) for u in range(i,j+1)])
        anchors.append((k,from_to(mean,(0,0,1))))
    def correction(i):
        if not anchors: return (1.,0.,0.,0.)
        if i<=anchors[0][0]: return anchors[0][1]
        if i>=anchors[-1][0]: return anchors[-1][1]
        for (l,ql),(r,qr) in zip(anchors,anchors[1:]):
            if l<=i<=r:
                f=(i-l)/(r-l)
                if dot(ql,qr)<0: qr=scale(qr,-1)
                return unit(add(scale(ql,1-f),scale(qr,f)))
    rows=[]
    for i in range(n):
        q=mul(correction(i),qs[i])
        acc=scale(sub(rotate(q,a[i]),(0,0,gmag)),G)
        rows.append((i*dt,acc[:2]))
    # Preserve quiet windows only if local correction is enabled.
    flags=[False]*n
    for i,j in runs:
        for k in range(i,j+1): flags[k]=True
    points=reconstruct_local(rows,flags,min_quiet=.17) if local else reconstruct(rows)
    return points,len(runs),dt

class Studio:
    def __init__(self,root):
        self.root=root; root.title('Smart Pen Studio — experimental V5')
        root.geometry('1100x700'); root.minsize(760,480)
        self.events=queue.Queue(maxsize=512); self.stop=threading.Event()
        self.status=tk.StringVar(value='Searching for SmartPenV1…')
        self.info=tk.StringVar(value='Keep the pen still for calibration.')
        self.metrics=tk.StringVar(value='Waiting for readings…')
        self.axis=tk.StringVar(value='X')
        self.q=(1.,0.,0.,0.); self.bias=(0.,0.,0.); self.gmag=1.
        self.samples=[]; self.ready=False; self.draw=False
        self.last_t=None; self.last_seq=None; self.count=0; self.missing=0; self.first_t=None
        self.vel=(0.,0.); self.pos=None; self.acc=(0.,0.,0.)
        self.stroke=[]; self.stroke_bad=False; self.paths=[]; self.raw=[]; self.quiet=[]; self.previous_a=None; self.rest_window=[]; self.rest=False
        self.label=tk.StringVar(value="M")
        self.local=tk.BooleanVar(value=True)
        self.logdir=Path(__file__).resolve().parents[2]/"data"/"strokes"
        self.logdir.mkdir(parents=True,exist_ok=True)
        top=ttk.Frame(root,padding=10); top.pack(fill='x')
        ttk.Label(top,textvariable=self.status,font=('TkDefaultFont',14,'bold')).pack(anchor='w')
        ttk.Label(top,textvariable=self.info).pack(anchor='w')
        ttk.Label(top,textvariable=self.metrics).pack(anchor='w')
        bar=ttk.Frame(root,padding=(10,0,10,8)); bar.pack(fill='x')
        ttk.Button(bar,text='Calibrate (hold still)',command=self.calibrate).pack(side='left',padx=3)
        self.draw_btn=ttk.Button(bar,text='Start stroke',command=self.toggle,state='disabled'); self.draw_btn.pack(side='left',padx=3)
        ttk.Button(bar,text='Clear canvas',command=self.clear).pack(side='left',padx=3)
        ttk.Label(bar,text='Board long axis (display):').pack(side='left',padx=(15,3))
        ttk.Combobox(bar,textvariable=self.axis,values=['X','Y','Z'],width=4,state='readonly').pack(side='left')
        opts=ttk.Frame(root,padding=(10,0,10,5)); opts.pack(fill='x')
        ttk.Label(opts,text='Trial label:').pack(side='left')
        ttk.Combobox(opts,textvariable=self.label,values=['Stationary','Vertical','Horizontal','L','M','Other'],width=12).pack(side='left',padx=5)
        ttk.Checkbutton(opts,text='Local zero-velocity correction (experimental)',variable=self.local).pack(side='left',padx=5)
        panels=ttk.Panedwindow(root,orient='horizontal'); panels.pack(fill='both',expand=True,padx=10,pady=8)
        left=ttk.Frame(panels); right=ttk.Frame(panels)
        panels.add(left,weight=1); panels.add(right,weight=2)
        ttk.Label(left,text='Live board orientation (relative heading)').pack(anchor='w')
        self.view=tk.Canvas(left,bg='#101923',highlightthickness=0,width=340); self.view.pack(fill='both',expand=True)
        ttk.Label(right,text='Offline gyro / quiet-anchor reconstruction').pack(anchor='w')
        self.canvas=tk.Canvas(right,bg='white',highlightthickness=1,highlightbackground='#d0d0d0',width=600); self.canvas.pack(fill='both',expand=True); self.canvas.bind('<Configure>',lambda e:self.show_paths())
        ttk.Label(root,text='Start and finish each letter at rest. Result appears on Stop stroke; green = start, red = end.',padding=8).pack(anchor='w')
        root.protocol('WM_DELETE_WINDOW',self.close)
        threading.Thread(target=self.worker,daemon=True).start()
        root.after(20,self.tick)

    def emit(self,kind,payload):
        try: self.events.put_nowait((kind,payload))
        except queue.Full:
            # Preserve recent readings. A sequence gap resets integration.
            try: self.events.get_nowait()
            except queue.Empty: pass
            try: self.events.put_nowait((kind,payload))
            except queue.Full: pass

    def worker(self):
        try: asyncio.run(self.ble())
        except Exception as e: self.emit('status',f'Bluetooth error: {e}')

    async def ble(self):
        device=await BleakScanner.find_device_by_name(NAME,timeout=15)
        if device is None:
            self.emit('status','SmartPenV1 not found — reset board and reopen app.'); return
        async with BleakClient(device) as client:
            def receive(_,data):
                if len(data)!=20: return
                p=struct.unpack('<H9h',data)
                self.emit('data',(time.monotonic(),p[0],scale(p[1:4],.0001),scale(p[4:7],.1),scale(p[7:10],.1)))
            await client.start_notify(UUID,receive)
            self.emit('status','Connected — receiving wireless IMU data')
            while client.is_connected and not self.stop.is_set(): await asyncio.sleep(.1)
            if client.is_connected: await client.stop_notify(UUID)
        self.emit('status','Disconnected')

    def calibrate(self):
        self.rest_window=[]; self.rest=False; self.samples=[]; self.ready=False; self.draw=False; self.vel=(0.,0.); self.last_t=None
        self.draw_btn.configure(text='Start stroke',state='disabled')
        self.info.set('Calibration: hold the pen completely still for about 3 seconds.')

    def toggle(self):
        if not self.ready: return
        self.draw=not self.draw
        if self.draw:
            self.stroke=[]; self.stroke_bad=False; self.raw=[]; self.quiet=[]
            self.info.set('Recording: begin still, draw one letter, finish still, then Stop stroke.')
        else:
            logname=self.save_log()
            if self.stroke_bad or len(self.stroke)<3:
                self.info.set(f'Stroke rejected: timing gap or insufficient data. Saved {logname}')
            else:
                points,anchors,dt=replay_stroke(self.raw,self.local.get())
                if points:
                    self.paths.append(points)
                    self.show_paths()
                    self.info.set(f'{len(points)} samples; {anchors} quiet windows; dt≈{dt*1000:.1f} ms; saved {logname}.')
        self.draw_btn.configure(text='Stop stroke' if self.draw else 'Start stroke')

    def save_log(self):
        label=''.join(c for c in self.label.get() if c.isalnum() or c in '-_') or 'trial'
        path=self.logdir/f'{datetime.now():%Y%m%d_%H%M%S_%f}_{label}.csv'
        try:
            with path.open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['host_monotonic_s','sequence','ax_g','ay_g','az_g','gx_dps','gy_dps','gz_dps','mx_uT','my_uT','mz_uT','qw','qx','qy','qz','lin_x_mps2','lin_y_mps2','lin_z_mps2','quiet_candidate','timing_gap','gyro_bias_x','gyro_bias_y','gyro_bias_z','gravity_g'])
                w.writerows(self.raw)
            return path.name
        except OSError as e:
            return f'LOG ERROR: {e}'

    def show_paths(self):
        self.canvas.delete('all')
        if not self.paths: return
        # Display each trial separately; do not pretend to know pen-up displacement.
        points=self.paths[-1]
        xs,ys=zip(*points)
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        factor=min(1800,max(1,w-80)/max(max(xs)-min(xs),.001),max(1,h-80)/max(max(ys)-min(ys),.001))
        cx=(max(xs)+min(xs))/2; cy=(max(ys)+min(ys))/2
        xy=[(w/2+(x-cx)*factor,h/2-(y-cy)*factor) for x,y in points]
        self.canvas.create_line(*[v for pt in xy for v in pt],fill='#174d9b',width=2,capstyle='round')
        for (x,y),color in [(xy[0],'#16a34a'),(xy[-1],'#dc2626')]:
            self.canvas.create_oval(x-4,y-4,x+4,y+4,fill=color,outline='')

    def clear(self):
        self.paths=[]; self.canvas.delete('all')

    def process(self,s):
        t,seq,a,g,m=s
        gap=1 if self.last_seq is None else (seq-self.last_seq)%65536
        if gap==0: return
        if self.first_t is None: self.first_t=t
        self.count+=1; self.missing+=max(0,gap-1); self.last_seq=seq
        dt=0 if self.last_t is None else t-self.last_t; self.last_t=t
        if not self.ready:
            self.samples.append((a,g))
            self.info.set(f'Calibration: hold still ({len(self.samples)}/120)')
            if len(self.samples)>=120:
                aa=average([s[0] for s in self.samples]); gg=average([s[1] for s in self.samples])
                ar=math.sqrt(sum(norm(sub(s[0],aa))**2 for s in self.samples)/len(self.samples))
                gr=math.sqrt(sum(norm(sub(s[1],gg))**2 for s in self.samples)/len(self.samples))
                if not .8<norm(aa)<1.2 or ar>.045 or gr>3.0:
                    self.samples=[]; self.info.set('Motion detected — keep still; retrying calibration.'); return
                self.bias=gg; self.gmag=norm(aa); self.q=from_to(aa,(0,0,1)); self.ready=True
                self.info.set('Calibrated. Move/tilt the board; use Start stroke for experimental drawing.')
                self.draw_btn.configure(state='normal')
            return
        # Host arrival timing is approximate; skip long gaps instead of inventing motion.
        if dt<=0 or dt>.15 or gap!=1:
            self.vel=(0.,0.)
            self.rest_window=[]; self.rest=False
            if self.draw:
                self.stroke_bad=True
                self.raw.append((t,seq,*a,*g,*m,*self.q,*self.acc,False,True,*self.bias,self.gmag))
            return
        self.rest_window.append((t,a,g))
        self.rest_window=[x for x in self.rest_window if t-x[0]<=.32]
        self.rest=rest_candidate(self.rest_window,self.bias,self.gmag)
        self.q=attitude_step(self.q,a,g,self.bias,self.gmag,dt)
        if self.rest:
            # Correct tilt in world coordinates while preserving relative heading.
            aa=average([x[1] for x in self.rest_window])
            self.q=unit(mul(from_to(rotate(self.q,aa),(0,0,1)),self.q))
        self.acc=scale(sub(rotate(self.q,a),(0,0,self.gmag)),G)
        if self.draw:
            self.stroke.append((t,self.acc[:2]))
            quiet=self.rest
            self.quiet.append(quiet)
            self.raw.append((t,seq,*a,*g,*m,*self.q,*self.acc,quiet,False,*self.bias,self.gmag))

    def render(self):
        c=self.view; c.delete('all'); w=c.winfo_width(); h=c.winfo_height()
        cx,cy=w/2,h/2; s=min(w,h)*.31
        def proj(v): return (cx+s*(.85*v[0]-.45*v[1]),cy+s*(.30*v[0]+.38*v[1]-.90*v[2]))
        for v,col,label in [((1,0,0),'#ff7070','X'),((0,1,0),'#70df95','Y'),((0,0,1),'#79baff','Z')]:
            x,y=proj(v); c.create_line(cx,cy,x,y,fill=col,arrow='last',width=2); c.create_text(x,y-10,text=label,fill=col)
        axis={'X':(1,0,0),'Y':(0,1,0),'Z':(0,0,1)}[self.axis.get()]
        side=(0,1,0) if axis[0] else (1,0,0)
        vertices=[add(scale(axis,l),scale(side,b)) for l,b in [(-.85,-.18),(.85,-.18),(.85,.18),(-.85,.18)]]
        pts=[p for v in vertices for p in proj(rotate(self.q,v))]
        c.create_polygon(*pts,fill='#197d9c',outline='#8cdbf4',width=2)
        p1=proj(rotate(self.q,scale(axis,-.85))); p2=proj(rotate(self.q,scale(axis,-1.08)))
        c.create_line(*p1,*p2,fill='white',width=3)
        c.create_text(12,15,anchor='nw',fill='white',text='Relative orientation\nYaw may drift (no compass correction)')

    def tick(self):
        for _ in range(256):
            try: kind,p=self.events.get_nowait()
            except queue.Empty: break
            if kind=='status':
                self.status.set(p)
                if p.startswith(('Disconnected','Bluetooth error','SmartPenV1 not found')):
                    self.draw=False; self.vel=(0.,0.); self.draw_btn.configure(text='Start stroke',state='disabled')
            else: self.process(p)
        elapsed=0 if self.first_t is None else max(0,(self.last_t or self.first_t)-self.first_t)
        hz=(self.count-1)/elapsed if elapsed>.5 else 0
        self.metrics.set(f'Rate: {hz:.1f} Hz | Missing: {self.missing} | Linear acceleration (m/s²): '+', '.join(f'{v:+.2f}' for v in self.acc))
        self.render(); self.root.after(25,self.tick)

    def close(self):
        if self.draw and self.raw: self.save_log()
        self.stop.set(); self.root.destroy()

if __name__=='__main__':
    root=tk.Tk(); Studio(root); root.mainloop()
