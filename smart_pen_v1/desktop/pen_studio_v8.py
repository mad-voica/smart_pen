"""Smart Pen Studio V8 — all sensors (accel + gyro + mag [+ pressure]).

HOW TO USE (in order)
  1. "1. Still cal"    : put the pen down, don't touch it for 3 s.
  2. "2. Mag cal"      : pick the pen up and slowly wave it in all directions
                         (figure-8s, roll it, flip it) for ~15 s. Saved to disk,
                         so next time you can skip this step.
  3. "3. Direction cal": click Right, then do one stroke moving the pen ~10 cm to
                         the right on the paper. Same for Left, Front (away from
                         you), Back (toward you). The status line says when
                         all 4 are OK. Also saved to disk.
  4. Write. Hold the pen button (or SPACE bar) while writing a letter, release
     at the end. Start and end each stroke still for a moment.

PEN DOWN
  Pressure sensor present -> pen down when pressure > threshold (or button).
  No pressure sensor      -> pen down = button (or SPACE bar).

PACKETS (auto-detected by length)
  20 bytes  <H9h      old firmware: no button, no pressure
  21 bytes  <H9hB     current firmware: + button
  23 bytes  <H9hBh    future firmware: + button + int16 pressure (raw)
  If the pressure firmware uses another format, change PACKETS below.

SENSORS
  Accel + gyro + mag -> Mahony 9-axis orientation filter (mag is fully
  calibrated in 3-D and used for heading, so direction does not drift).
  Accel (rotated to the world frame, gravity removed) -> stroke displacement,
  zero-velocity corrected at rest, then rotated into the paper frame learned
  from the Right/Left/Front/Back calibration.
  Every stroke is saved with all raw sensor columns for the model:
  ax ay az gx gy gz mx my mz pressure (pressure = blank when not fitted).

FULL-LETTER MODE
  After calibration, select Button (for current firmware), enter a letter label,
  click Start recording, write all strokes (release button when lifting), then
  click Stop & save. Every received sample is saved to data/letters_v8/.
  The original stroke demo and data/strokes_v8/ are unchanged.

Requires: pip install bleak   (and a Python with Tk)
"""
import asyncio
import csv
import json
import math
import queue
import struct
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import ttk, messagebox

from bleak import BleakClient, BleakScanner

NAME = 'SmartPenV1'
UUID = '19b10001-e8f2-537e-4f6c-d104768a1214'
G = 9.80665
DT = 0.020                                  # firmware sends every 20 ms

# length -> (struct, has_button, has_pressure)
PACKETS = {
    20: (struct.Struct('<H9h'), False, False),
    21: (struct.Struct('<H9hB'), True, False),
    23: (struct.Struct('<H9hBh'), True, True),
}
PRESSURE_SCALE = 1.0                        # raw -> your units
PRESSURE_FILL = 0.0                         # value given to the model when no sensor

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / 'data' / 'strokes_v8'
LETTER_DIR = ROOT / 'data' / 'letters_v8'
CAL_FILE = ROOT / 'data' / 'calibration' / 'pen_cal_v8.json'
DIRECTIONS = ('Right', 'Left', 'Front', 'Back')
PREROLL = 15                                # samples kept before pen-down (0.3 s)


# ------------------------------------------------------------------ math
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def add(a, b): return tuple(x + y for x, y in zip(a, b))
def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def scale(a, k): return tuple(x * k for x in a)
def norm(a): return math.sqrt(dot(a, a))
def unit(a):
    n = norm(a)
    return scale(a, 1 / n) if n > 1e-12 else a
def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def average(rows): return tuple(sum(c) / len(rows) for c in zip(*rows))
def spread(rows):
    m = average(rows)
    return math.sqrt(sum(norm(sub(r, m)) ** 2 for r in rows) / len(rows))

def qmul(a, b):
    w, x, y, z = a; v, i, j, k = b
    return (w * v - x * i - y * j - z * k, w * i + x * v + y * k - z * j,
            w * j - x * k + y * v + z * i, w * k + x * j - y * i + z * v)
def conj(q): return (q[0], -q[1], -q[2], -q[3])
def rotate(q, v): return qmul(qmul(q, (0, *v)), conj(q))[1:]     # body -> world
def from_to(a, b):
    a, b = unit(a), unit(b)
    d = max(-1.0, min(1.0, dot(a, b)))
    if d < -0.99999:
        return (0, *unit(cross(a, (1, 0, 0) if abs(a[0]) < 0.9 else (0, 1, 0))))
    return unit((1 + d, *cross(a, b)))


# ------------------------------------------------------- orientation (AHRS)
class Mahony:
    """9-axis Mahony filter. q maps body -> world (x = magnetic north, z = up)."""

    def __init__(self, kp_acc=2.0, kp_mag=1.5, ki=0.05):
        self.q = (1.0, 0.0, 0.0, 0.0)
        self.kp_acc, self.kp_mag, self.ki = kp_acc, kp_mag, ki
        self.integral = (0.0, 0.0, 0.0)

    def reset(self, acc, mag):
        """Start level with gravity, heading from the magnetometer."""
        self.q = from_to(acc, (0, 0, 1))
        if mag is not None:
            h = rotate(self.q, mag)
            yaw = math.atan2(h[1], h[0])               # rotate so field points to +x
            self.q = qmul((math.cos(-yaw / 2), 0, 0, math.sin(-yaw / 2)), self.q)
        self.integral = (0.0, 0.0, 0.0)

    def update(self, gyro_rad, acc_g, mag, gmag, mag_norm, dt):
        err = (0.0, 0.0, 0.0)
        # Accelerometer: trust only when the magnitude is close to 1 g.
        trust = max(0.0, 1.0 - abs(norm(acc_g) - gmag) / 0.15)
        if trust > 0:
            up_body = rotate(conj(self.q), (0, 0, 1))
            err = add(err, scale(cross(unit(acc_g), up_body), self.kp_acc * trust))
        # Magnetometer: skip when the field magnitude says it's disturbed.
        if mag is not None and mag_norm and abs(norm(mag) - mag_norm) < 0.3 * mag_norm:
            m = unit(mag)
            h = rotate(self.q, m)
            ref = rotate(conj(self.q), (math.hypot(h[0], h[1]), 0.0, h[2]))
            err = add(err, scale(cross(m, ref), self.kp_mag))
        self.integral = add(self.integral, scale(err, self.ki * dt))
        w = add(add(gyro_rad, err), self.integral)
        ang = norm(w) * dt
        if ang > 1e-9:
            ax = unit(w)
            s = math.sin(ang / 2)
            self.q = unit(qmul(self.q, (math.cos(ang / 2), ax[0] * s, ax[1] * s, ax[2] * s)))
        return self.q


# ------------------------------------------------- stroke reconstruction
def integrate(acc_xy):
    """Double integrate with zero velocity at both ends (linear drift removed)."""
    n = len(acc_xy)
    if n < 3:
        return [(0.0, 0.0)] * n
    vel = [(0.0, 0.0)]
    for a, b in zip(acc_xy, acc_xy[1:]):
        vel.append(add(vel[-1], scale(add(a, b), DT / 2)))
    end = vel[-1]
    vel = [sub(v, scale(end, i / (n - 1))) for i, v in enumerate(vel)]
    pos = [(0.0, 0.0)]
    for a, b in zip(vel, vel[1:]):
        pos.append(add(pos[-1], scale(add(a, b), DT / 2)))
    return pos


def quiet_flags(rows, bias, gmag):
    """Per-sample 'pen is not moving' flag over ±0.1 s. Strict on purpose:
    a false 'still' in the middle of a movement deletes that movement."""
    n, half, flags = len(rows), 5, []
    for i in range(n):
        win = rows[max(0, i - half):i + half + 1]
        acc = [r['a'] for r in win]; gyr = [r['g'] for r in win]
        lin = max(norm(r['lin']) for r in win) / G          # in g
        flags.append(lin < 0.03 and spread(acc) < 0.012
                     and spread(gyr) < 3.0 and norm(sub(average(gyr), bias)) < 5)
    return flags


def reconstruct(rows, bias, gmag):
    """World-frame XY path (metres). Quiet runs (>0.2 s) are zero-velocity anchors."""
    if len(rows) < 3:
        return []
    acc = [scale(sub(rotate(r['q'], r['a']), (0, 0, gmag)), G)[:2] for r in rows]
    quiet = quiet_flags(rows, bias, gmag)
    anchors, i, n = [0], 0, len(rows)
    while i < n:
        if not quiet[i]:
            i += 1; continue
        j = i
        while j < n and quiet[j]:
            j += 1
        if (j - i) * DT >= 0.24:
            anchors += [i, j - 1]
        i = j
    anchors = sorted(set(anchors + [n - 1]))
    path = [(0.0, 0.0)]
    for a, b in zip(anchors, anchors[1:]):
        if all(quiet[a:b + 1]):
            seg = [(0.0, 0.0)] * (b - a + 1)        # standing still
        else:
            seg = integrate(acc[a:b + 1])
        path += [add(path[-1], p) for p in seg[1:]]
    return path


def paper_basis(refs):
    """Paper x/y axes (world XY unit vectors) from the 4 calibration moves."""
    if not all(k in refs for k in DIRECTIONS):
        return None
    r, l, f, b = (unit(refs[k]) for k in DIRECTIONS)
    if dot(r, l) > -0.5 or dot(f, b) > -0.5:
        return None
    x = unit(sub(r, l)); y = unit(sub(f, b))
    if abs(dot(x, y)) > 0.55:
        return None
    sign = 1 if x[0] * y[1] - x[1] * y[0] > 0 else -1   # handedness
    x = unit(add(x, (sign * y[1], -sign * y[0])))       # average both estimates
    return x, (-sign * x[1], sign * x[0])


# ------------------------------------------------------------------- app
class Studio:
    def __init__(self, root):
        self.root = root
        root.title('Smart Pen Studio V8')
        root.geometry('1150x760')
        self.events = queue.Queue(maxsize=4096)
        self.stop = threading.Event()

        self.status = tk.StringVar(value='Searching for SmartPenV1…')
        self.info = tk.StringVar(value='Step 1: put the pen down and press "1. Still cal".')
        self.live = tk.StringVar(value='')
        self.calinfo = tk.StringVar()
        self.label = tk.StringVar(value='A')
        self.pen_source = tk.StringVar(value='Auto')
        self.threshold = tk.DoubleVar(value=50.0)

        # stream
        self.last_seq = None; self.count = 0; self.missing = 0; self.t0 = None; self.tl = None
        self.packet_len = None; self.last = None
        self.ahrs = Mahony()
        self.history = deque(maxlen=PREROLL)

        # calibration
        self.mode = 'idle'           # idle | still | mag | ready
        self.buf = []
        self.bias = (0.0, 0.0, 0.0); self.gmag = 1.0; self.have_still = False
        self.mag_off = None; self.mag_scale = (1.0, 1.0, 1.0); self.mag_norm = None
        self.refs = {}; self.basis = None; self.pending_dir = None
        self.load_cal()

        # strokes
        self.space_down = False; self.pen = False
        self.rows = []; self.paths = []; self.saved = 0

        # Full-letter recording is independent of pen contact.
        self.recording = False
        self.letter_rows = []
        self.letter_label = ''
        self.record_info = tk.StringVar(value='Not recording a full letter')

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        LETTER_DIR.mkdir(parents=True, exist_ok=True)
        self.build_ui()
        root.bind('<KeyPress-space>', lambda e: setattr(self, 'space_down', True))
        root.bind('<KeyRelease-space>', lambda e: setattr(self, 'space_down', False))
        root.protocol('WM_DELETE_WINDOW', self.close)
        threading.Thread(target=lambda: asyncio.run(self.ble_safe()), daemon=True).start()
        root.after(25, self.tick)

    # ---------------------------------------------------------------- UI
    def build_ui(self):
        top = ttk.Frame(self.root, padding=10); top.pack(fill='x')
        ttk.Label(top, textvariable=self.status, font=('TkDefaultFont', 14, 'bold')).pack(anchor='w')
        ttk.Label(top, textvariable=self.info, font=('TkDefaultFont', 13)).pack(anchor='w')
        ttk.Label(top, textvariable=self.calinfo).pack(anchor='w')
        ttk.Label(top, textvariable=self.live, font=('Menlo', 11)).pack(anchor='w')
        self.progress = ttk.Progressbar(top, length=400, maximum=1.0); self.progress.pack(anchor='w', pady=4)

        row = ttk.Frame(self.root, padding=(10, 0)); row.pack(fill='x')
        ttk.Button(row, text='1. Still cal', command=self.start_still).pack(side='left', padx=2)
        ttk.Button(row, text='2. Mag cal', command=self.start_mag).pack(side='left', padx=2)
        ttk.Label(row, text='  3. Direction cal:').pack(side='left')
        for d in DIRECTIONS:
            ttk.Button(row, text=d, width=6, command=lambda d=d: self.arm_direction(d)).pack(side='left', padx=1)
        ttk.Button(row, text='Reset directions', command=self.reset_dirs).pack(side='left', padx=6)

        row2 = ttk.Frame(self.root, padding=(10, 6)); row2.pack(fill='x')
        ttk.Label(row2, text='Letter label:').pack(side='left')
        ttk.Entry(row2, textvariable=self.label, width=8).pack(side='left', padx=4)
        ttk.Label(row2, text='Pen down from:').pack(side='left', padx=(12, 2))
        ttk.Combobox(row2, textvariable=self.pen_source, width=9, state='readonly',
                     values=['Auto', 'Button', 'Pressure']).pack(side='left')
        ttk.Label(row2, text='Pressure threshold:').pack(side='left', padx=(12, 2))
        ttk.Entry(row2, textvariable=self.threshold, width=7).pack(side='left')
        ttk.Button(row2, text='Clear canvas', command=self.clear).pack(side='left', padx=12)
        ttk.Label(row2, text='(SPACE = pen down too)').pack(side='left')

        row3 = ttk.Frame(self.root, padding=(10, 6)); row3.pack(fill='x')
        self.record_start_btn = ttk.Button(row3, text='Start recording', command=self.start_recording)
        self.record_start_btn.pack(side='left', padx=2)
        self.record_stop_btn = ttk.Button(row3, text='Stop & save', command=self.stop_recording, state='disabled')
        self.record_stop_btn.pack(side='left', padx=2)
        ttk.Label(row3, textvariable=self.record_info).pack(side='left', padx=10)

        self.canvas = tk.Canvas(self.root, bg='white', highlightthickness=1, highlightbackground='#ccc')
        self.canvas.pack(fill='both', expand=True, padx=10, pady=8)
        self.canvas.bind('<Configure>', lambda e: self.draw())
        self.update_calinfo()

    # --------------------------------------------------------------- BLE
    def emit(self, kind, payload):
        try:
            self.events.put_nowait((kind, payload))
        except queue.Full:
            pass

    async def ble_safe(self):
        try:
            await self.ble()
        except Exception as e:
            self.emit('status', f'Bluetooth error: {e}')

    async def ble(self):
        device = await BleakScanner.find_device_by_name(NAME, timeout=15)
        if device is None:
            self.emit('status', 'SmartPenV1 not found — reset the board and reopen the app.')
            return
        async with BleakClient(device) as client:
            def receive(_, data):
                fmt = PACKETS.get(len(data))
                if fmt is None:
                    return
                st, has_button, has_pressure = fmt
                p = st.unpack(data)
                self.emit('data', dict(
                    t=time.monotonic(), seq=p[0], n=len(data),
                    a=scale(p[1:4], 1e-4), g=scale(p[4:7], 0.1), m=scale(p[7:10], 0.1),
                    button=bool(p[10]) if has_button else False,
                    pressure=p[11] * PRESSURE_SCALE if has_pressure else None))
            await client.start_notify(UUID, receive)
            self.emit('status', 'Connected')
            while client.is_connected and not self.stop.is_set():
                await asyncio.sleep(0.1)
            if client.is_connected:
                await client.stop_notify(UUID)
        self.emit('status', 'Disconnected')

    # ------------------------------------------------------- calibration
    def load_cal(self):
        try:
            d = json.loads(CAL_FILE.read_text())
            if d.get('mag_off'):
                self.mag_off, self.mag_scale, self.mag_norm = tuple(d['mag_off']), tuple(d['mag_scale']), d['mag_norm']
            self.refs = {k: tuple(v) for k, v in d.get('refs', {}).items()}
            self.basis = paper_basis(self.refs)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def save_cal(self):
        CAL_FILE.parent.mkdir(parents=True, exist_ok=True)
        CAL_FILE.write_text(json.dumps(dict(mag_off=self.mag_off, mag_scale=self.mag_scale,
                                            mag_norm=self.mag_norm, refs=self.refs), indent=2))

    def update_calinfo(self):
        mag = 'OK' if self.mag_off else 'not done (heading will drift)'
        dirs = ', '.join(d + (' ✓' if d in self.refs else ' ·') for d in DIRECTIONS)
        paper = 'READY' if self.basis else 'not ready'
        self.calinfo.set(f'Still: {"OK" if self.have_still else "not done"}   |   Mag: {mag}   |   '
                         f'Directions: {dirs} → paper frame {paper}')

    def cal_mag(self, m):
        if self.mag_off is None:
            return m
        return tuple((v - o) * s for v, o, s in zip(m, self.mag_off, self.mag_scale))

    def start_still(self):
        if self.recording:
            self.record_info.set('Stop & save the letter before changing calibration.')
            return
        self.mode, self.buf = 'still', []
        self.info.set('Still calibration: don\'t touch the pen…')

    def start_mag(self):
        if self.recording:
            self.record_info.set('Stop & save the letter before changing calibration.')
            return
        if not self.have_still:
            self.info.set('Do "1. Still cal" first.'); return
        self.mode, self.buf = 'mag', []
        self.info.set('Mag calibration: slowly wave/roll/flip the pen in ALL directions (~15 s)…')

    def arm_direction(self, d):
        if self.recording:
            self.record_info.set('Stop & save the letter before changing calibration.')
            return
        if self.mode != 'ready':
            self.info.set('Do "1. Still cal" first.'); return
        self.pending_dir = d
        self.info.set(f'{d}: hold the button, keep still a moment, move ~10 cm {d.upper()}, '
                      'stop and keep still, release.')

    def reset_dirs(self):
        if self.recording:
            self.record_info.set('Stop & save the letter before changing calibration.')
            return
        self.refs, self.basis = {}, None
        self.save_cal(); self.update_calinfo()

    def calibrate(self, s):
        if self.mode == 'still':
            self.buf.append(s)
            self.progress['value'] = len(self.buf) / 150
            if len(self.buf) < 150:
                return
            acc = [r['a'] for r in self.buf]; gyr = [r['g'] for r in self.buf]
            if not 0.8 < norm(average(acc)) < 1.2 or spread(acc) > 0.03 or spread(gyr) > 2.0:
                self.buf = []
                self.info.set('Pen moved — keep it still. Retrying…'); return
            self.bias, self.gmag = average(gyr), norm(average(acc))
            self.ahrs.reset(average(acc), self.cal_mag(average([r['m'] for r in self.buf]))
                            if self.mag_off else None)
            self.have_still, self.mode = True, 'ready'
            self.info.set('Still cal done. ' + ('Mag cal loaded from disk. ' if self.mag_off else
                          'Now press "2. Mag cal". ') +
                          ('Directions loaded — you can write.' if self.basis else
                           'Then do the 4 direction strokes.'))
        elif self.mode == 'mag':
            self.buf.append(s['m'])
            self.progress['value'] = len(self.buf) / 750
            if len(self.buf) < 750:
                return
            lo = [min(c) for c in zip(*self.buf)]; hi = [max(c) for c in zip(*self.buf)]
            radii = [(h - l) / 2 for h, l in zip(hi, lo)]
            if min(radii) < 0.5 * max(radii) or min(radii) < 10:
                self.buf = []
                self.info.set(f'Not enough rotation (axis ranges {[round(2*r) for r in radii]} µT). '
                              'Wave it in MORE directions — retrying…'); return
            avg = sum(radii) / 3
            self.mag_off = tuple((h + l) / 2 for h, l in zip(hi, lo))
            self.mag_scale = tuple(avg / r for r in radii)
            self.mag_norm = sum(norm(self.cal_mag(m)) for m in self.buf) / len(self.buf)
            self.save_cal()
            self.mode = 'ready'
            self.info.set(f'Mag cal saved (|B|≈{self.mag_norm:.0f} µT). Put the pen down and redo '
                          '"1. Still cal", then do the 4 direction strokes.')
            self.have_still = False
        self.update_calinfo()

    # ------------------------------------------------ full-letter recording
    def start_recording(self):
        if self.recording:
            return
        if self.mode != 'ready' or not self.have_still:
            self.record_info.set('Finish still calibration before recording.')
            return
        if self.pending_dir is not None:
            self.record_info.set('Finish the pending direction calibration first.')
            return
        if self.pen:
            self.record_info.set('Release the pen button before recording.')
            return
        self.letter_label = ''.join(c for c in self.label.get() if c.isalnum() or c in '-_') or 'trial'
        self.letter_rows = []
        self.recording = True
        self.record_start_btn.configure(state='disabled')
        self.record_stop_btn.configure(state='normal')
        self.record_info.set(f'Recording {self.letter_label}: pen up AND pen down')
        self.canvas.focus_set()

    def stop_recording(self):
        if not self.recording:
            return True
        rows = self.letter_rows
        if rows:
            try:
                name = self.save_letter(rows)
            except OSError as e:
                self.record_info.set(f'Save failed: {e}. Data kept; try Stop & save again.')
                return False
            self.record_info.set(f'Saved {name} ({len(rows)} samples)')
        else:
            self.record_info.set('No samples received; nothing saved.')
        self.recording = False
        self.letter_rows = []
        self.record_start_btn.configure(state='normal')
        self.record_stop_btn.configure(state='disabled')
        self.canvas.focus_set()
        return True

    def save_letter(self, rows):
        # No estimated trajectory is used as ground truth in this file.
        f = LETTER_DIR / f'{datetime.now():%Y%m%d_%H%M%S_%f}_{self.letter_label}.csv'
        with f.open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['t', 'seq', 'dropped', 'pen_down', 'button', 'has_pressure',
                        'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'mx', 'my', 'mz', 'pressure',
                        'pressure_binary', 'mx_cal', 'my_cal', 'mz_cal', 'qw', 'qx', 'qy', 'qz',
                        'lin_x', 'lin_y', 'lin_z'])
            for r in rows:
                w.writerow([f"{r['t']:.4f}", r['seq'], r['dropped'], int(r['pen']), int(r['button']),
                            int(r['pressure'] is not None), *r['a'], *r['g'], *r['m'],
                            '' if r['pressure'] is None else r['pressure'], int(r['pen']),
                            *(r['mc'] or ('', '', '')), *r['q'], *r['lin']])
        return f.name

    # ------------------------------------------------------------ stream
    def pen_is_down(self, s):
        src = self.pen_source.get()
        has_p = s['pressure'] is not None
        by_pressure = has_p and s['pressure'] > self.threshold.get()
        if src == 'Pressure':
            return by_pressure or self.space_down
        if src == 'Button':
            return s['button'] or self.space_down
        return s['button'] or by_pressure or self.space_down

    def process(self, s):
        gap = 1 if self.last_seq is None else (s['seq'] - self.last_seq) % 65536
        if gap == 0:
            return
        self.last_seq = s['seq']; self.count += 1; self.missing += gap - 1
        self.t0 = self.t0 or s['t']; self.tl = s['t']
        self.packet_len = s['n']; self.last = s
        s['dropped'] = gap - 1

        if self.mode in ('still', 'mag'):
            self.calibrate(s); return
        if self.mode != 'ready':
            return

        m = self.cal_mag(s['m']) if self.mag_off else None
        # Gravity correction only when the pen is at rest: while it moves, the
        # accelerometer also sees the writing motion and would tilt the estimate.
        recent = list(self.history)[-9:] + [s]
        at_rest = len(recent) == 10 and spread([r['a'] for r in recent]) < 0.01 \
            and spread([r['g'] for r in recent]) < 2.0
        self.ahrs.kp_acc = 2.0 if at_rest else 0.05
        q = self.ahrs.update(scale(sub(s['g'], self.bias), math.pi / 180), s['a'], m,
                             self.gmag, self.mag_norm, DT * min(gap, 10))
        s['q'] = q; s['mc'] = m
        s['lin'] = scale(sub(rotate(q, s['a']), (0, 0, self.gmag)), G)

        down = self.pen_is_down(s)
        s['pen'] = down

        # Save every received sample in a full-letter session, regardless of contact.
        if self.recording:
            self.letter_rows.append(s.copy())
        if down and not self.pen:                       # pen down: start stroke with pre-roll
            self.rows = list(self.history)
        if down or self.pen:
            self.rows.append(s)
        if self.pen and not down:
            self.finish_stroke()
        self.pen = down
        self.history.append(s)

    def finish_stroke(self):
        rows, self.rows = self.rows, []
        if len(rows) < 20:
            self.info.set('Stroke too short — ignored.'); return
        path = reconstruct(rows, self.bias, self.gmag)
        name = self.save_stroke(rows, path)
        if self.pending_dir:
            d, self.pending_dir = self.pending_dir, None
            disp = sub(path[-1], path[0])
            if norm(disp) < 0.02:
                self.info.set(f'{d} rejected: only {norm(disp)*100:.1f} cm movement. Click {d} and retry.')
                return
            self.refs[d] = disp
            self.basis = paper_basis(self.refs)
            self.save_cal(); self.update_calinfo()
            if len(self.refs) == 4 and not self.basis:
                self.info.set('The 4 directions disagree — click "Reset directions" and redo them.')
            else:
                self.info.set(f'{d} OK ({norm(disp)*100:.1f} cm). ' +
                              ('Paper frame READY — write letters now!' if self.basis else
                               'Next direction: ' + ', '.join(x for x in DIRECTIONS if x not in self.refs)))
            return
        if self.basis:
            path = [(dot(p, self.basis[0]), dot(p, self.basis[1])) for p in path]
        self.paths = (self.paths + [path])[-1:]          # show latest stroke
        self.draw()
        self.info.set(f'Stroke {len(rows)*DT:.2f} s saved as {name}' +
                      ('' if self.basis else '  (no direction cal: shown in compass frame)'))

    def save_stroke(self, rows, path):
        label = self.pending_dir and f'cal_{self.pending_dir}' or \
            (''.join(c for c in self.label.get() if c.isalnum() or c in '-_') or 'trial')
        f = LOG_DIR / f'{datetime.now():%Y%m%d_%H%M%S_%f}_{label}.csv'
        with f.open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['t', 'seq', 'dropped', 'pen_down', 'button', 'has_pressure',
                        'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'mx', 'my', 'mz', 'pressure',
                        'mx_cal', 'my_cal', 'mz_cal', 'qw', 'qx', 'qy', 'qz',
                        'lin_x', 'lin_y', 'lin_z', 'path_x_m', 'path_y_m'])
            for r, p in zip(rows, path):
                w.writerow([f"{r['t']:.4f}", r['seq'], r['dropped'], int(r['pen']), int(r['button']),
                            int(r['pressure'] is not None), *r['a'], *r['g'], *r['m'],
                            '' if r['pressure'] is None else r['pressure'],
                            *(r['mc'] or ('', '', '')), *r['q'], *r['lin'], *p])
        self.saved += 1
        return f.name

    # -------------------------------------------------------------- draw
    def clear(self):
        self.paths = []; self.draw()

    def draw(self):
        c = self.canvas; c.delete('all')
        w, h = c.winfo_width(), c.winfo_height()
        c.create_text(10, 10, anchor='nw', fill='#555',
                      text=f"PEN {'DOWN' if self.pen else 'up'}   strokes saved: {self.saved}   "
                           f"({'paper frame' if self.basis else 'compass frame'}, green = start, red = end)")
        if not self.paths:
            return
        pts = self.paths[-1]
        xs, ys = zip(*pts)
        k = min((w - 80) / max(max(xs) - min(xs), 0.01), (h - 80) / max(max(ys) - min(ys), 0.01), 4000)
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        xy = [(w / 2 + (x - cx) * k, h / 2 - (y - cy) * k) for x, y in pts]
        c.create_line(*[v for p in xy for v in p], fill='#174d9b', width=3, capstyle='round')
        for (x, y), col in ((xy[0], '#16a34a'), (xy[-1], '#dc2626')):
            c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=col, outline='')
        c.create_text(w - 10, h - 10, anchor='se', fill='#888',
                      text=f'size ≈ {(max(xs)-min(xs))*100:.1f} × {(max(ys)-min(ys))*100:.1f} cm')

    def tick(self):
        for _ in range(600):
            try:
                kind, p = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'status':
                self.status.set(p)
            else:
                self.process(p)
        if self.last:
            s = self.last
            hz = (self.count - 1) / (self.tl - self.t0) if self.tl and self.tl - self.t0 > 0.5 else 0
            pr = 'not fitted' if s['pressure'] is None else f"{s['pressure']:.0f}"
            head = ''
            if self.mode == 'ready' and self.mag_off:
                fwd = rotate(self.ahrs.q, (1, 0, 0))
                head = f" | heading {math.degrees(math.atan2(fwd[1], fwd[0])):+6.1f}°"
            self.live.set(f"{s['n']}-byte packets {hz:4.1f} Hz dropped {self.missing} | "
                          f"button {'ON ' if s['button'] else 'off'} | pressure {pr}{head}\n"
                          f"acc {s['a'][0]:+.2f} {s['a'][1]:+.2f} {s['a'][2]:+.2f} g | "
                          f"gyro {s['g'][0]:+6.1f} {s['g'][1]:+6.1f} {s['g'][2]:+6.1f} °/s | "
                          f"mag {s['m'][0]:+6.1f} {s['m'][1]:+6.1f} {s['m'][2]:+6.1f} µT")
        if self.recording:
            self.record_info.set(f'Recording {self.letter_label}: {len(self.letter_rows)} samples (pen up AND down)')
        self.root.after(25, self.tick)

    def close(self):
        if self.recording and not self.stop_recording():
            if not messagebox.askyesno('Unsaved recording', 'Saving failed. Close and discard the recording?'):
                return
        self.stop.set(); self.root.destroy()


def model_input(csv_path):
    """Rows of [ax ay az gx gy gz mx my mz pressure] for the model.
    Full-letter files use their explicit binary contact feature. Older files
    fall back to raw pressure, or pen_down if no pressure sensor is fitted."""
    with open(csv_path, newline='') as f:
        return [[float(r[k]) for k in ('ax', 'ay', 'az', 'gx', 'gy', 'gz', 'mx', 'my', 'mz')] +
                [float(r.get('pressure_binary') or r.get('pressure') or r.get('pen_down')
                       or r.get('button') or PRESSURE_FILL)]
                for r in csv.DictReader(f)]


if __name__ == '__main__':
    root = tk.Tk()
    Studio(root)
    root.mainloop()