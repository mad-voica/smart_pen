"""
This demo version takes input over BLE and shows that the pen can transmit data and write
on a writing surface over BLE.

Problems to Fix:
    1. Frequency of sending IMU updates - maybe see how often IMU actually
    updates values
    2. Latency - include before/after timestamps as a test, then do a blank test with no
    function to see time delay in order to see if latency matches specs

Serial Input Taken:
    accelx, accely, accelz, gx, gy, gz, magx, magy, magz
"""

import asyncio
import queue
import struct
import threading
import time
from time import sleep

import cv2
import numpy as np
from datetime import datetime
from bleak import BleakScanner, BleakClient
import math

DEVICE_NAME = "SmartPenV1"  # must match BLE.setLocalName() on the Arduino
CHAR_UUID = "19b10001-e8f2-537e-4f6c-d104768a1214"  # your characteristic's UUID

readings = []
seq = 0  # SmartPenV1 packet sequence number (lets us detect dropped packets)

def on_notify(sender, data: bytearray):
    global readings, seq
    # SmartPenV1 packet: uint16 sequence + 9 int16s (accel x1e-4 g, gyro x0.1 dps, mag x0.1 uT)
    p = struct.unpack("<H9h", data)  # little-endian float, global variable updates I think
    seq = p[0]
    readings = (*[v * 0.0001 for v in p[1:4]],   # accelx, accely, accelz  (g)
                *[v * 0.1 for v in p[4:7]],      # gx, gy, gz              (deg/s)
                *[v * 0.1 for v in p[7:10]])     # magx, magy, magz        (uT)


# Parameters, feel free to change, this is kinda arbitrary
IMG_LEN = 1024
IMG_WIDTH = 1024

image = np.zeros((IMG_LEN, IMG_WIDTH, 3), dtype=np.uint8)

color = (0, 255, 0)
thickness = 2

# New tuning parameters for the merged version
G = 9.80665              # m/s^2 per g
PX_PER_M = 2000          # canvas pixels per metre of integrated motion (both integrated traces)
BLEND_W = 0.5            # my trace: weight of direct step (1 - BLEND_W goes to the integrated step)
GROUPMATE_COLOR = (0, 140, 255)  # orange (BGR) for groupmate's trace
PANEL_W = 340            # width of the orientation side panel
BOARD_AXIS = (1, 0, 0)   # board long axis for the orientation display ('X' in groupmate's app)
RENDER_EVERY = 4         # redraw the window every N samples (~25 fps at 100 Hz)
DEADBAND = 0.15          # m/s^2: horizontal accelerations smaller than this are treated as 0 before integrating
GYRO_W = 0.01            # my still check: 1 deg/s of gyro counts like 0.01 g of accel (magnetometer left out)
STILL_THRESH = 0.03      # my still check threshold on the weighted magnitude
SETTLE_S = 2.0           # length of the automatic hold-still period after calibration


class Sample(tuple):
    """The 9 IMU values in the same order as before (so vals[j], norms, etc. work
    unchanged), plus the arrival time .t and the packet sequence number .seq."""
    def __new__(cls, values, t, seq_num):
        s = super().__new__(cls, values)
        s.t = t
        s.seq = seq_num
        return s


class PenStream:
    def __init__(self, name, char_uuid):
        self.name, self.uuid = name, char_uuid
        self.q = queue.Queue()
        self.first_sample = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)

    def start(self, timeout=20.0):
        self._thread.start()
        if not self.first_sample.wait(timeout):
            raise RuntimeError("Nano not found. Is it advertising?")

    def stop(self):
        self._stop.set()
        self._thread.join()

    async def _run(self):
        device = await BleakScanner.find_device_by_name(self.name, timeout=10.0)
        if device is None:
            print("SmartPen not found"); return
        async with BleakClient(device) as client:
            # print(client.mtu_size)
            await client.start_notify(self.uuid, self._on_notify)
            while not self._stop.is_set() and client.is_connected:
                await asyncio.sleep(0.05)
            if client.is_connected:
                await client.stop_notify(self.uuid)

    def _on_notify(self, sender, data):
        if len(data) != 20:  # not a SmartPenV1 packet
            return
        on_notify(sender, data)
        self.q.put(Sample(readings, time.monotonic(), seq))
        self.first_sample.set()



def drain(q, orient=None):
    # If an orientation filter is passed in, it still sees every drained sample
    # (gyro integration needs all of them), but nothing else uses them.
    while True:
        try:
            s = q.get_nowait()
        except queue.Empty:
            break
        if orient is not None:
            orient.update(s)

######### HELPER FUNCTIONS ##################

def instructions_image(text):
    image = np.zeros((IMG_LEN, IMG_WIDTH, 3), dtype=np.uint8) # reset image
    position = (IMG_LEN//2, IMG_WIDTH//2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    color = (255, 255, 255)
    thickness = 2
    cv2.putText(image, text, position, font, font_scale, color, thickness, cv2.LINE_AA)
    cv2.imshow("Image with Text", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        cv2.destroyAllWindows()
    # print("DISPLAY SHOULD SHOW")

def five_countdown(text):
    for i in range(5):
        instruction = text + f" in {5 - i}"
        instructions_image(instruction)
        sleep(1)

def calibrate_dir(text, pen, orient=None):
    arr = np.zeros(9)
    # display that the user should hold pen in certain way
    five_countdown(text)
    drain(pen.q, orient) # tosses out stale values from user reading instruction
    # store that in arr
    for i in range(50):
        vals = pen.q.get()
        if orient is not None:
            orient.update(vals)  # keep tracking orientation during calibration
        for j in range(len(arr)):
            arr[j] += vals[j]
    arr = [a/50 for a in arr] # averages it out in the end
    # print(still)
    print(arr) # prints it to make sure it's not ridiculous
    return arr

def calibrate(pen, orient=None):
    # still calibration
    still = calibrate_dir("Please Hold Pen Still", pen, orient)
    if orient is not None:
        orient.seed(still)  # start orientation tracking from the still reading
    # display that user should move pen to the right, holding upright, in 3, 2, 1...
    right = calibrate_dir("Please draw to the right", pen, orient)
    # display that user should move pen left, in 3, 2, 1...
    left = calibrate_dir("Please draw to the left", pen, orient)
    # repeat up/down
    up = calibrate_dir("Please Draw Upwards, Away from you", pen, orient)
    down = calibrate_dir("Please draw downwards, towards you", pen, orient)

    return still, right, left, up, down

def calc_rms(arr1, arr2):
    arr1_norm = arr1 / np.linalg.norm(arr1)
    arr2_norm = arr2 / np.linalg.norm(arr2)
    diff = np.subtract(arr1_norm, arr2_norm)
    return np.linalg.norm(diff)

######### GROUPMATE'S ORIENTATION MATH (from Smart Pen V1) ##################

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

def average(rows): return tuple(sum(col)/len(rows) for col in zip(*rows))

def rest_stats(window, bias, gmag):
    """The same quantities rest_candidate() tests, returned for the diagnostics panel."""
    if not window: return None
    aa=average([x[1] for x in window]); gg=average([x[2] for x in window])
    ar=math.sqrt(sum(norm(sub(x[1],aa))**2 for x in window)/len(window))
    gr=math.sqrt(sum(norm(sub(x[2],gg))**2 for x in window)/len(window))
    return {'n': len(window), 'span': window[-1][0]-window[0][0], 'dg': abs(norm(aa)-gmag),
            'ar': ar, 'gr': gr, 'gb': norm(sub(gg,bias))}


class Orientation:
    """Groupmate's live orientation filter (the process() logic from Smart Pen V1),
    seeded from my 'Please Hold Pen Still' calibration instead of a Calibrate button."""
    def __init__(self):
        self.ready = False
        self.q = (1., 0., 0., 0.); self.bias = (0., 0., 0.); self.gmag = 1.
        self.acc = (0., 0., 0.)           # world-frame linear acceleration (m/s^2)
        self.rest_window = []; self.rest = False; self.stats = None
        self.last_t = None; self.last_seq = None
        self.count = 0; self.missing = 0; self.first_t = None; self.resets = 0

    def seed(self, still):
        """Start tracking from my still calibration (average of 9 values)."""
        a0 = tuple(still[0:3])
        self.bias = tuple(still[3:6])     # gyro bias (deg/s) from the still step
        self.gmag = norm(a0)              # measured gravity magnitude (g)
        self.q = from_to(a0, (0, 0, 1))   # initial tilt; heading is relative
        self.last_t = None; self.last_seq = None
        self.ready = True

    def settle(self, accel_avg, gyro_avg):
        """After a still period: re-level tilt (keeping relative heading) and refresh gyro bias."""
        self.q = unit(mul(from_to(rotate(self.q, accel_avg), (0, 0, 1)), self.q))
        self.bias = tuple(gyro_avg)
        self.gmag = norm(accel_avg)

    def update(self, s):
        """Feed one Sample. Returns dt (s) if the sample can be integrated, else None."""
        if not self.ready: return None
        t = s.t
        a, g = tuple(s[0:3]), tuple(s[3:6])
        gap = 1 if self.last_seq is None else (s.seq - self.last_seq) % 65536
        if gap == 0: return None
        if self.first_t is None: self.first_t = t
        first = self.last_t is None
        self.count += 1; self.missing += max(0, gap-1); self.last_seq = s.seq
        dt = 0 if first else t - self.last_t; self.last_t = t
        # Host arrival timing is approximate; skip long gaps instead of inventing motion.
        if dt <= 0 or dt > .15 or gap != 1:
            self.rest_window = []; self.rest = False
            if not first: self.resets += 1
            return None
        self.rest_window.append((t, a, g))
        self.rest_window = [x for x in self.rest_window if t - x[0] <= .32]
        self.rest = rest_candidate(self.rest_window, self.bias, self.gmag)
        self.stats = rest_stats(self.rest_window, self.bias, self.gmag)
        self.q = attitude_step(self.q, a, g, self.bias, self.gmag, dt)
        if self.rest:
            # Correct tilt in world coordinates while preserving relative heading.
            aa = average([x[1] for x in self.rest_window])
            self.q = unit(mul(from_to(rotate(self.q, aa), (0, 0, 1)), self.q))
        self.acc = scale(sub(rotate(self.q, a), (0, 0, self.gmag)), G)
        return dt

    def rate_hz(self):
        elapsed = 0 if self.first_t is None else max(0, (self.last_t or self.first_t) - self.first_t)
        return (self.count - 1) / elapsed if elapsed > .5 else 0


def orientation_panel(orient):
    """OpenCV port of groupmate's Tk orientation view, plus a legend and live metrics."""
    panel = np.full((IMG_LEN, PANEL_W, 3), (35, 25, 16), dtype=np.uint8)  # '#101923'
    cx, cy = PANEL_W / 2, 640  # below the text block
    s = PANEL_W * .31
    def proj(v): return (int(cx + s*(.85*v[0] - .45*v[1])), int(cy + s*(.30*v[0] + .38*v[1] - .90*v[2])))
    for v, col, label in [((1,0,0), (112,112,255), 'X'), ((0,1,0), (149,223,112), 'Y'), ((0,0,1), (255,186,121), 'Z')]:
        x, y = proj(v)
        cv2.arrowedLine(panel, (int(cx), int(cy)), (x, y), col, 2, cv2.LINE_AA, tipLength=.12)
        cv2.putText(panel, label, (x - 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 1, cv2.LINE_AA)
    axis = BOARD_AXIS
    side = (0, 1, 0) if axis[0] else (1, 0, 0)
    vertices = [add(scale(axis, l), scale(side, b)) for l, b in [(-.85,-.18), (.85,-.18), (.85,.18), (-.85,.18)]]
    pts = np.array([proj(rotate(orient.q, v)) for v in vertices], dtype=np.int32)
    cv2.fillPoly(panel, [pts], (156, 125, 25))                          # '#197d9c'
    cv2.polylines(panel, [pts], True, (244, 219, 140), 2, cv2.LINE_AA)  # '#8cdbf4'
    p1 = proj(rotate(orient.q, scale(axis, -.85))); p2 = proj(rotate(orient.q, scale(axis, -1.08)))
    cv2.line(panel, p1, p2, (255, 255, 255), 3, cv2.LINE_AA)
    lines = [('Relative orientation', (255,255,255)),
             ('Yaw may drift (no compass correction)', (200,200,200)),
             ('', None),
             (f'Rate: {orient.rate_hz():.1f} Hz   Missing: {orient.missing}', (200,200,200)),
             ('Lin. accel (m/s^2): ' + ', '.join(f'{v:+.2f}' for v in orient.acc), (200,200,200)),
             ('AT REST (velocity reset)' if orient.rest else 'moving', (0,220,0) if orient.rest else (0,165,255)),
             ('', None),
             ('Green  = mine (blended)', color),
             ('Orange = groupmate (integrated)', GROUPMATE_COLOR),
             ("Press 'q' to quit", (200,200,200)),
             ('', None),
             ('Rest detector (all must pass):', (255,255,255))]
    # Diagnostics: each rest_candidate() condition, its value and threshold
    st = orient.stats
    ok_col, bad_col = (0, 220, 0), (80, 80, 255)
    if st is None:
        lines.append(('  (no valid window yet)', bad_col))
    else:
        for label, val, fmt, limit, ok in [
                ('samples', st['n'], '{:d}', '>= 8', st['n'] >= 8),
                ('span s', st['span'], '{:.2f}', '>= 0.20', st['span'] >= .20),
                ('| |a|-g | g', st['dg'], '{:.3f}', '< 0.035', st['dg'] < .035),
                ('accel RMS g', st['ar'], '{:.3f}', '< 0.018', st['ar'] < .018),
                ('gyro RMS dps', st['gr'], '{:.2f}', '< 2.5', st['gr'] < 2.5),
                ('gyro-bias dps', st['gb'], '{:.2f}', '< 5', st['gb'] < 5.)]:
            lines.append((f'  {label}: {fmt.format(val)}  ({limit})', ok_col if ok else bad_col))
    lines.append((f'Window resets (gaps/drops): {orient.resets}', (200,200,200)))
    y = 22
    for text, col in lines:
        if text: cv2.putText(panel, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .45, col, 1, cv2.LINE_AA)
        y += 20
    return panel


def show(orient, canvas, msg=None):
    """Draw the side panel + canvas in the 'Draw' window. Returns the key pressed (or 255)."""
    frame = np.hstack([orientation_panel(orient), canvas])
    if msg:
        cv2.putText(frame, msg, (PANEL_W + 30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow('Draw', frame)
    return cv2.waitKey(1) & 0xFF


def deadband(v):
    """Treat horizontal accelerations below DEADBAND (m/s^2) as zero."""
    return v if np.linalg.norm(v) >= DEADBAND else np.zeros(2)


def settle(pen, orient):
    """Automatic hold-still period after calibration (no button): re-level the tilt
    estimate and refresh the gyro bias, retrying if the pen moved."""
    blank = np.zeros((IMG_LEN, IMG_WIDTH, 3), dtype=np.uint8)
    while True:
        drain(pen.q, orient)
        accs, gyros = [], []
        t_end = time.monotonic() + SETTLE_S
        while time.monotonic() < t_end:
            s = pen.q.get()
            orient.update(s)
            accs.append(tuple(s[0:3])); gyros.append(tuple(s[3:6]))
            if len(accs) % RENDER_EVERY == 0:
                show(orient, blank, f'Hold pen still... {max(0, t_end - time.monotonic()):.1f} s')
        aa = average(accs); gg = average(gyros)
        ar = math.sqrt(sum(norm(sub(x, aa))**2 for x in accs) / len(accs))
        gr = math.sqrt(sum(norm(sub(x, gg))**2 for x in gyros) / len(gyros))
        if .8 < norm(aa) < 1.2 and ar < .045 and gr < 3.0:
            orient.settle(aa, gg)
            return
        show(orient, blank, 'Motion detected - keep still; retrying')
        sleep(1)

########### MAIN FUNCTION ############


def main():
    pen = PenStream(DEVICE_NAME, CHAR_UUID)
    pen.start()  # blocks until the first sample arrives

    pos = np.array([IMG_LEN / 2, IMG_WIDTH / 2])

    orient = Orientation()  # groupmate's orientation filter, tracked from the still step onward

    try:
        still, right, left, up, down = calibrate(pen, orient)
        cv2.destroyWindow("Image with Text")  # calibration prompts are done
        settle(pen, orient)                   # automatic ~2 s hold-still, no button
        pos = np.array([IMG_LEN/2, IMG_WIDTH/2])

        timelast = datetime.now()
        init_line = pen.q.get()

        image = np.zeros((IMG_LEN, IMG_WIDTH, 3), dtype=np.uint8)

        # Groupmate's state: their integrated trace
        orient.update(init_line)
        pos_g = pos.copy()
        vel_g = np.zeros(2)   # m/s, world frame
        # Integrated part of my blended trace
        vel_m = np.zeros(2)   # m/s
        frame = 0


        while True:
            lat = False # Left for False, Right For True
            long = False # Down for False, Up For True
            values = pen.q.get()
            print("----------------------- \n")
            if values is None:
                continue
            print(values)
            print("\n")

            ###### Groupmate's computation ######
            # Runs before my stillness 'continue' below so the orientation filter and
            # zero-velocity detection see every sample (skipping samples = gyro drift).
            dt = orient.update(values)
            if dt is None:
                vel_g[:] = 0; vel_m[:] = 0      # timing gap: don't invent motion
            else:
                vel_g += deadband(np.array(orient.acc[:2])) * dt
                if orient.rest:
                    vel_g[:] = 0; vel_m[:] = 0  # zero-velocity update
                pos_g_new = pos_g + np.array([vel_g[0], -vel_g[1]]) * dt * PX_PER_M
                cv2.line(image, tuple(pos_g.astype(int)), tuple(pos_g_new.astype(int)), GROUPMATE_COLOR, thickness)
                pos_g = pos_g_new

            # Display (moved up here so the window keeps refreshing while the pen is still)
            frame += 1
            if frame % RENDER_EVERY == 0:
                if show(orient, image) == ord('q'):
                    break

            ###### My computation ######

            # Magnitude of Still
            # (accel + weighted gyro; magnetometer left out. Also skips when groupmate's detector says rest)
            val_mag = np.linalg.norm(np.concatenate([values[0:3], GYRO_W * np.array(values[3:6])]))
            still_mag = np.linalg.norm(np.concatenate([still[0:3], GYRO_W * np.array(still[3:6])]))
            if(abs(still_mag - val_mag) < STILL_THRESH or orient.rest): #@TODO: Tune this value a lot
                continue # that means that pen is probably still


            #Left or Right?
            lrms = calc_rms(values, left)
            rrms = calc_rms(values, right)
            if(lrms < rrms):
                lat = False
            else:
                lat = True

            # Up or Down?
            urms = calc_rms(values, up)
            drms = calc_rms(values, down)
            if(urms < drms):
                long = True
            else:
                long = False

            # And by how much to refine @TODO @Gauri Mutha - refine + test my crazy idea part 2

            rad = 0

            mag = abs(np.linalg.norm(np.array([values[0], values[1], values[2]])) - np.linalg.norm(still[0:3])) # magnitude based on accelerometer vector

            # Think of the unit circle
            if(lat and long): # right and up, 1st quadrant
                rad = math.atan(urms / lrms) # in radians, be careful
            if((not lat) and long): # left and up, 2nd quadrant
                rad = math.pi - math.atan(urms / rrms)
            if((not lat) and (not long)): # left and down
                rad = math.atan(drms / rrms) + math.pi
            if(lat and (not long)): # right and down
                rad = 2 * math.pi - math.atan(drms / lrms)

            deltax = mag * np.cos(rad)
            deltay = mag * np.sin(rad)

            pos_new = np.add(pos, np.array([deltax, -deltay]))

            ###### Coupling: blend my direct step with an integrated step ######
            direct_step = pos_new - pos
            integrated_step = np.zeros(2)
            if dt is not None:
                vel_m += deadband(np.array([deltax, deltay]) * G) * dt   # mag is in g -> m/s^2
                integrated_step = np.array([vel_m[0], -vel_m[1]]) * dt * PX_PER_M
            pos_new = pos + BLEND_W * direct_step + (1 - BLEND_W) * integrated_step

            # Draw a line to the new position
            cv2.line(image, tuple(pos.astype(int)), tuple(pos_new.astype(int)), color, thickness)
            # Update the new position
            pos = pos_new

        cv2.destroyAllWindows()


    finally:
        pen.stop()






if __name__ == "__main__":
    main()
