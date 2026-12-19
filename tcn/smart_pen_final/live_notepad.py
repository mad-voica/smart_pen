
import argparse
import asyncio
import csv
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog
from dataclasses import dataclass
from pathlib import Path

import struct
import math
import hashlib
import json
import re
import shutil


# Communication protocol
MAGIC = b"\xa5\x5a"
SIZE = 20
VERSION = 1
HOP = 5

SERVICE_UUID = "19b10000-e8f2-537e-4f6c-d104768a1214"
PRED_UUID = "19b10002-e8f2-537e-4f6c-d104768a1214"
DEVICE_NAME = "SmartPenTCN"


# Repository paths and verified model profiles
REPO = Path(__file__).resolve().parent
FIRMWARE_DIR = REPO / "embedded" / "live_pen"
PROFILES = {'mag': {'folder': 'mag_int8',
         'mean': [-0.9213465452194214,
                  -0.20480193197727203,
                  0.32790425419807434,
                  4.880413055419922,
                  0.9630825519561768,
                  1.7131706476211548,
                  52.88669204711914,
                  29.181283950805664,
                  -15.400079727172852,
                  0.8501400947570801],
         'meta': {'features': 10,
                  'hop': 5,
                  'hz': 100,
                  'input_quant_scale': 0.17111623287200928,
                  'input_zero_point': 8,
                  'lookahead': 30,
                  'model_sha256': '0ab5e4b02aa306fc4a92c9ecee551dea036b5544af8f87d854e8b6a2239c1c33',
                  'output_quant_scale': 0.0326555110514164,
                  'output_scale': [0.6885146498680115, 0.6885146498680115],
                  'output_units': 'mm',
                  'output_zero_point': 11,
                  'protocol_version': 1,
                  'window': 144},
         'size': 12440,
         'std': [0.09543081372976303,
                 0.13453783094882965,
                 0.12347287684679031,
                 19.28902816772461,
                 33.91474151611328,
                 19.536876678466797,
                 63.04376220703125,
                 58.045448303222656,
                 36.95698547363281,
                 0.35693544149398804],
         'train': 'physical_mag'},
 'no_mag': {'folder': 'physical_int8',
            'mean': [-0.9213465452194214,
                     -0.20480193197727203,
                     0.32790425419807434,
                     4.880413055419922,
                     0.9630825519561768,
                     1.7131706476211548,
                     0.8501400947570801],
            'meta': {'features': 7,
                     'hop': 5,
                     'hz': 100,
                     'input_quant_scale': 0.17111623287200928,
                     'input_zero_point': 8,
                     'lookahead': 30,
                     'output_quant_scale': 0.03141474351286888,
                     'output_scale': [0.6885146498680115, 0.6885146498680115],
                     'output_units': 'mm',
                     'output_zero_point': 25,
                     'protocol_version': 1,
                     'window': 144},
            'size': 12336,
            'std': [0.09543081372976303,
                    0.13453783094882965,
                    0.12347287684679031,
                    19.28902816772461,
                    33.91474151611328,
                    19.536876678466797,
                    0.35693544149398804],
            'train': 'physical'}}
ACTIVE_MODEL = "mag"


def crc8(data):
    c = 0

    for b in data:
        c ^= b

        for _ in range(8):
            if c & 128:
                c = ((c << 1) ^ 0x07) & 255
            else:
                c = (c << 1) & 255

    return c


@dataclass(frozen=True)
class Prediction:
    seq: int
    reset: bool
    values: tuple
    mask: int
    no_mag: bool = False

    def points(self, meta):

        q = meta["output_quant_scale"]
        z = meta["output_zero_point"]

        sx, sy = meta["output_scale"]

        for i in range(HOP):

            dx = (self.values[2 * i] - z) * q * sx
            dy = (self.values[2 * i + 1] - z) * q * sy

            # Binary contact received from D3
            down = bool(self.mask & (1 << i))

            yield dx, dy, down


@dataclass(frozen=True)
class Stats:
    seq: int
    samples: int
    missed: int
    inferences: int
    max_invoke_ms: float
    mag_fresh: int
    drops: int


@dataclass(frozen=True)
class ContactStats:
    seq: int
    samples: int
    pressed: int
    current: bool
    stationary: int
    stationary_suppressed: int
    deadband_suppressed: int


def decode(raw):

    if (
        len(raw) != SIZE
        or raw[:2] != MAGIC
        or raw[2] != VERSION
        or crc8(raw[:-1]) != raw[-1]
    ):
        raise ValueError("Invalid frame")

    seq = struct.unpack_from("<I", raw, 4)[0]
    flags = raw[3]

    if flags == 0x80:

        a, b, c, d, e = struct.unpack_from(
            "<5H", raw, 8
        )

        return Stats(
            seq, a, b, c, d / 10, e, raw[18]
        )

    if flags == 0x81:

        a, b = struct.unpack_from("<2H", raw, 8)

        return ContactStats(
            seq, a, b, bool(raw[12]), *struct.unpack_from("<3H", raw, 13)
        )

    if flags not in (0, 1, 2, 3) or raw[18] & 0xe0:
        raise ValueError("Unknown packet flags/mask")

    return Prediction(
        seq,
        bool(flags & 1),
        struct.unpack_from("<10b", raw, 8),
        raw[18],
        bool(flags & 2)
    )


class USBParser:

    def __init__(self):
        self.buf = bytearray()
        self.errors = 0

    def feed(self, data):

        self.buf.extend(data)

        while True:

            i = self.buf.find(MAGIC)

            if i < 0:

                self.buf[:] = (
                    self.buf[-1:]
                    if self.buf.endswith(MAGIC[:1])
                    else b""
                )

                return

            del self.buf[:i]

            if len(self.buf) < SIZE:
                return

            try:
                p = decode(self.buf[:SIZE])

            except ValueError:
                self.errors += 1
                del self.buf[:1]
                continue

            del self.buf[:SIZE]

            yield p


class SequenceTracker:

    def __init__(self):
        self.last = None
        self.last_time = None

    def accept(self, packet, now):

        if (
            self.last is None
            or now - self.last_time > 2.0
        ):
            self.last = packet.seq
            self.last_time = now

            return True, True, 0

        advance = (packet.seq - self.last) & 0xffffffff

        # Ignore duplicate or old packets
        if advance == 0 or advance >= 0x80000000:
            return False, False, 0

        self.last = packet.seq
        self.last_time = now

        return (
            True,
            packet.reset or advance != HOP,
            max(0, advance - HOP)
        )


def validate_metadata(meta):

    keys = (
        "protocol_version",
        "window",
        "hop",
        "lookahead",
        "hz"
    )

    if tuple(meta.get(k) for k in keys) != (
        1, 144, 5, 30, 100
    ):
        raise ValueError("Incorrect model configuration")

    scale = meta["output_quant_scale"]
    out = meta["output_scale"]
    z = meta["output_zero_point"]

    if (
        len(out) != 2
        or not all(
            math.isfinite(x) and x > 0
            for x in [scale, *out]
        )
        or type(z) is not int
        or not -128 <= z <= 127
    ):
        raise ValueError("Invalid quantization metadata")

    return meta


def prepare_firmware(model):

    profile = PROFILES[model]
    MODEL_METADATA = profile["meta"]
    EXPECTED_MEAN, EXPECTED_STD = profile["mean"], profile["std"]
    MODEL_DIR = REPO / "benchmarks" / profile["folder"] / "tcn_micro_benchmark"
    NORMALIZATION = REPO / "ml/real_pen_results/expanded" / profile["train"] / "target_only/normalization.npz"
    features = MODEL_METADATA["features"]

    import numpy as np

    source = MODEL_DIR / "model_data.h"
    binary = (MODEL_DIR / "tcn.tflite").read_bytes()

    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_content=binary)
    interpreter.allocate_tensors()
    for detail, shape, scale, zero in (
        (interpreter.get_input_details()[0], [1, 144, features],
         MODEL_METADATA["input_quant_scale"], MODEL_METADATA["input_zero_point"]),
        (interpreter.get_output_details()[0], [1, 5, 2],
         MODEL_METADATA["output_quant_scale"], MODEL_METADATA["output_zero_point"]),
    ):
        if (detail["shape"].tolist() != shape or detail["dtype"] != np.int8
                or not math.isclose(detail["quantization"][0], scale, rel_tol=1e-6)
                or detail["quantization"][1] != zero):
            raise ValueError("Unexpected TFLite tensor configuration")
    if len(binary) != profile["size"]:
        raise ValueError("Unexpected model size")
    digest = hashlib.sha256(binary).hexdigest()
    if MODEL_METADATA.get("model_sha256", digest) != digest:
        raise ValueError("Unexpected model SHA256")
    print(model, "model SHA256:", digest)

    initializer = (
        source.read_text(encoding="utf-8")
        .split("{", 1)[1]
        .split("}", 1)[0]
    )

    header_bytes = bytes(
        int(x, 16)
        for x in re.findall(
            r"0x[0-9a-fA-F]{2}\b", initializer
        )
    )

    if header_bytes != binary:
        raise ValueError(
            "model_data.h does not match tcn.tflite"
        )

    report = json.loads(
        (MODEL_DIR / "conversion_report.json")
        .read_text(encoding="utf-8")
    )

    if (
        report["dtype"],
        report["input_shape"],
        report["output_shape"],
        report["model_bytes"]
    ) != (
        "int8", [1, 144, features], [1, 5, 2], len(binary)
    ):
        raise ValueError("Unexpected conversion report")

    with np.load(NORMALIZATION, allow_pickle=False) as norm:

        for key, expected in [
            ("mean", EXPECTED_MEAN),
            ("std", EXPECTED_STD),
            ("output_scale", MODEL_METADATA["output_scale"])
        ]:

            if not np.array_equal(
                norm[key],
                np.asarray(expected, dtype=norm[key].dtype)
            ):
                raise ValueError(
                    f"Normalization {key} does not match"
                )

        for key in [
            "window", "features", "hop", "lookahead", "hz"
        ]:

            if int(norm[key]) != MODEL_METADATA[key]:
                raise ValueError(
                    f"Normalization {key} does not match"
                )

        if (
            not bool(norm["binary_pressure"])
            or bool(norm["gravity_compensation"])
        ):
            raise ValueError(
                "Unexpected model preprocessing"
            )

        if not bool(norm["deployment_ready"]):
            print(
                "Warning: physical deployment validation "
                "is still required."
            )

    target = FIRMWARE_DIR / "model_data.h"

    target.parent.mkdir(parents=True, exist_ok=True)
    def floats(values):
        return ", ".join(f"{float(v):.12e}f" for v in values)
    config = (
        "#pragma once\n"
        f"constexpr bool USE_MAG = {'true' if model == 'mag' else 'false'};\n"
        f"constexpr int FEATURES = {features};\n"
        f"constexpr float FEATURE_MEAN[FEATURES] = {{{floats(EXPECTED_MEAN)}}};\n"
        f"constexpr float FEATURE_STD[FEATURES] = {{{floats(EXPECTED_STD)}}};\n"
        f"constexpr float INPUT_SCALE = {MODEL_METADATA['input_quant_scale']:.12e}f;\n"
        f"constexpr int INPUT_ZERO = {MODEL_METADATA['input_zero_point']};\n"
        f"constexpr float OUTPUT_QUANT_SCALE = {MODEL_METADATA['output_quant_scale']:.12e}f;\n"
        f"constexpr int OUTPUT_ZERO = {MODEL_METADATA['output_zero_point']};\n"
    )
    shutil.copyfile(source, target)
    (FIRMWARE_DIR / "model_config.h").write_text(config, encoding="utf-8")

    print(f"Validated model and staged {target}")


# USB communication
def usb_worker(args, emit, stop):

    import serial
    from serial.tools import list_ports

    while not stop.is_set():

        try:

            port = args.port

            if not port:

                choices = [
                    p.device
                    for p in list_ports.comports()
                    if p.vid in (0x2341, 0x2a03)
                    or "Arduino" in (p.description or "")
                ]

                if len(choices) != 1:
                    raise RuntimeError(
                        f"Specify --port. Candidates: {choices}"
                    )

                port = choices[0]

            with serial.Serial(
                port, 115200, timeout=0.2
            ) as conn:

                parser = USBParser()

                emit("USB", "status", f"Connected: {port}")

                while not stop.is_set():

                    data = conn.read(
                        min(conn.in_waiting or 1, 4096)
                    )

                    for frame in parser.feed(data):
                        emit("USB", "packet", frame)

        except Exception as exc:

            emit(
                "USB",
                "status",
                f"{type(exc).__name__}: {exc}"
            )

        stop.wait(1.5)


# Bluetooth communication
async def ble_loop(args, emit, stop):

    from bleak import BleakClient, BleakScanner

    while not stop.is_set():

        try:

            emit("BLE", "status", "Scanning...")

            def match(device, advertisement):

                if args.address:
                    return (
                        device.address.lower()
                        == args.address.lower()
                    )

                return (
                    advertisement.local_name == DEVICE_NAME
                    or device.name == DEVICE_NAME
                    or SERVICE_UUID in [
                        s.lower()
                        for s in advertisement.service_uuids
                    ]
                )

            device = await BleakScanner.find_device_by_filter(
                match, timeout=6
            )

            if stop.is_set():
                return

            if not device:
                raise RuntimeError("Smart pen not found")

            async with BleakClient(
                device, timeout=12
            ) as client:

                def receive(_, data):

                    try:
                        emit("BLE", "packet", decode(data))

                    except ValueError:
                        emit(
                            "BLE",
                            "status",
                            "Invalid BLE packet ignored"
                        )

                await client.start_notify(
                    PRED_UUID, receive
                )

                emit(
                    "BLE",
                    "status",
                    f"Connected: {device.name or device.address}"
                )

                while (
                    client.is_connected
                    and not stop.is_set()
                ):
                    await asyncio.sleep(0.2)

                if client.is_connected:
                    await client.stop_notify(PRED_UUID)

                emit("BLE", "status", "Disconnected")

        except Exception as exc:

            emit(
                "BLE",
                "status",
                f"{type(exc).__name__}: {exc}"
            )

        for _ in range(8):

            if stop.is_set():
                return

            await asyncio.sleep(0.2)


def ble_worker(args, emit, stop):
    asyncio.run(ble_loop(args, emit, stop))


# Drawing interface
class Notepad:

    def __init__(self, root, args, meta):

        self.root = root
        self.args = args
        self.meta = meta

        self.events = queue.Queue(maxsize=512)
        self.stop = threading.Event()
        self.tracker = SequenceTracker()

        self.last_packet = 0
        self.missed = 0
        self.total = 0

        self.stats = None
        self.stats_time = 0

        self.contact_stats = None
        self.contact_time = 0

        self.down = False

        self.x = 450.0
        self.y = 300.0

        self.records = []
        self.links = {}

        root.title(f"Smart Pen | {args.model} INT8")
        root.geometry("1000x720")

        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")

        ttk.Button(
            bar,
            text="Clear / recenter",
            command=self.clear
        ).pack(side="left")

        ttk.Button(
            bar,
            text="Save CSV",
            command=self.save
        ).pack(side="left", padx=5)

        ttk.Label(
            bar,
            text="Pixels per mm:"
        ).pack(side="left", padx=(12, 4))

        self.scale = tk.DoubleVar(value=args.scale)

        ttk.Spinbox(
            bar,
            from_=1,
            to=10000,
            increment=1,
            textvariable=self.scale,
            width=8
        ).pack(side="left")

        self.flip = tk.BooleanVar(
            value=not args.no_flip_y
        )

        ttk.Checkbutton(
            bar,
            text="Invert Y",
            variable=self.flip
        ).pack(side="left", padx=8)

        # Freeze pen-up movement by default
        self.freeze = tk.BooleanVar(
            value=args.freeze_pen_up
        )

        ttk.Checkbutton(
            bar,
            text="Freeze when lifted",
            variable=self.freeze
        ).pack(side="left")

        self.status = ttk.Label(
            root,
            text="Waiting for smart pen...",
            padding=8,
            wraplength=960
        )

        self.status.pack(fill="x")

        self.canvas = tk.Canvas(
            root,
            bg="#fffef8",
            highlightthickness=0
        )

        self.canvas.pack(fill="both", expand=True)

        self.cursor = self.canvas.create_oval(
            self.x - 3,
            self.y - 3,
            self.x + 3,
            self.y + 3,
            fill="#cf572a",
            outline=""
        )

        self.canvas.bind("<Button-1>", self.recenter)

        for transport, worker in [
            ("USB", usb_worker),
            ("BLE", ble_worker)
        ]:

            if args.transport in (
                transport.lower(), "both"
            ):

                self.links[transport] = "Starting"

                threading.Thread(
                    target=worker,
                    args=(args, self.emit, self.stop),
                    daemon=True
                ).start()

        root.protocol("WM_DELETE_WINDOW", self.close)

        root.after(10, self.poll)


    def emit(self, source, kind, payload):

        event = (
            source,
            kind,
            payload,
            time.monotonic()
        )

        try:
            self.events.put_nowait(event)

        except queue.Full:

            try:
                self.events.get_nowait()
            except queue.Empty:
                pass

            try:
                self.events.put_nowait(event)
            except queue.Full:
                pass


    def recenter(self, event):

        self.x = float(event.x)
        self.y = float(event.y)

        self.down = False

        self.update_cursor()


    def update_cursor(self):

        self.canvas.coords(
            self.cursor,
            self.x - 3,
            self.y - 3,
            self.x + 3,
            self.y + 3
        )

        self.canvas.tag_raise(self.cursor)


    def clear(self):

        self.canvas.delete("stroke")

        self.x = self.canvas.winfo_width() / 2
        self.y = self.canvas.winfo_height() / 2

        self.down = False

        self.records.clear()

        self.missed = 0
        self.total = 0

        self.update_cursor()


    def save(self):

        name = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")]
        )

        if name:

            with open(name, "w", newline="") as f:

                w = csv.writer(f)

                w.writerow([
                    "seq",
                    "dx",
                    "dy",
                    "pen_down",
                    "canvas_x",
                    "canvas_y",
                    "discontinuity",
                    "transport"
                ])

                w.writerows(self.records)


    def draw(self, source, p, arrival):
        if p.no_mag != (self.args.model == "no_mag"):
            self.links[source] = "MODEL MISMATCH: upload selected firmware"
            self.down = False
            return


        accept, gap, missed = self.tracker.accept(
            p, arrival
        )

        if not accept:
            return

        self.missed += missed
        self.total += HOP

        self.last_packet = arrival

        if gap:
            self.down = False

        try:

            scale = max(
                1, min(10000, float(self.scale.get()))
            )

        except (tk.TclError, ValueError):
            scale = self.args.scale

        for i, (dx, dy, down) in enumerate(
            p.points(self.meta)
        ):

            ox, oy = self.x, self.y

            # When freezing is enabled, the pen can only
            # move on the canvas if the button is pressed.
            if down or not self.freeze.get():

                self.x += dx * scale

                self.y += (
                    dy * scale
                    * (-1 if self.flip.get() else 1)
                )

            # Only draw during continuous button contact.
            # Never connect strokes across missing packets.
            if down and self.down:

                self.canvas.create_line(
                    ox,
                    oy,
                    self.x,
                    self.y,
                    fill="#182635",
                    width=2.3,
                    capstyle=tk.ROUND,
                    tags="stroke"
                )

            elif down:

                self.canvas.create_oval(
                    self.x - 1,
                    self.y - 1,
                    self.x + 1,
                    self.y + 1,
                    fill="#182635",
                    outline="",
                    tags="stroke"
                )

            self.down = down

            self.records.append((
                (p.seq + i) & 0xffffffff,
                dx,
                dy,
                int(down),
                self.x,
                self.y,
                int(gap and i == 0),
                source
            ))

        self.update_cursor()


    def poll(self):

        for _ in range(100):

            try:

                source, kind, p, arrival = (
                    self.events.get_nowait()
                )

            except queue.Empty:
                break

            if kind == "status":

                self.links[source] = p

            elif isinstance(p, Stats):

                self.stats = p
                self.stats_time = arrival

            elif isinstance(p, ContactStats):

                self.contact_stats = p
                self.contact_time = arrival

            else:

                self.draw(source, p, arrival)

        now = time.monotonic()

        if now - self.last_packet > 0.5:
            self.down = False

        line = " | ".join(
            f"{k}: {v}"
            for k, v in self.links.items()
        )

        line += (
            f"\nPoints: {self.total}"
            f" | Missing samples: {self.missed}"
        )

        if self.stats and now - self.stats_time < 3:

            s = self.stats

            line += (
                f" | {s.samples} sensor rows"
                f" | {s.inferences} inferences"
                f" | No magnetometer"
                f" | {s.missed} missed ticks"
                f" | {s.drops} drops"
                f" | Max invoke: {s.max_invoke_ms:.1f} ms"
            )

        if (
            self.contact_stats
            and now - self.contact_time < 3
        ):

            c = self.contact_stats

            current = "PRESSED" if c.current else "RELEASED"

            delayed = "DOWN" if self.down else "UP"

            line += (
                f"\nD3 button: {current}"
                f" | {c.pressed}/{c.samples} samples pressed"
                f" | Delayed contact: {delayed}"
                f" | Stationary: {c.stationary}"
                f" | Suppressed: {c.stationary_suppressed}"
                f" | Deadband: {c.deadband_suppressed}"
            )

        if now - self.last_packet > 0.5:
            line += " | No recent stroke packets"

        self.status.configure(text=line)

        self.root.after(10, self.poll)


    def close(self):

        self.stop.set()

        self.root.destroy()


def main():

    p = argparse.ArgumentParser(
        description="Smart Pen live drawing interface"
    )

    p.add_argument(
        "--prepare-firmware",
        action="store_true"
    )

    p.add_argument(
        "--transport",
        choices=["usb", "ble", "both"],
        default="both"
    )

    p.add_argument("--port")
    p.add_argument("--address")

    p.add_argument(
        "--scale",
        type=float,
        default=4
    )

    p.add_argument(
        "--no-flip-y",
        action="store_true"
    )

    p.add_argument(
        "--freeze-pen-up",
        dest="freeze_pen_up",
        action="store_true",
        default=True
    )

    p.add_argument(
        "--track-pen-up",
        dest="freeze_pen_up",
        action="store_false"
    )

    p.add_argument("--model", choices=["mag", "no_mag"], default="mag")
    args = p.parse_args()

    if args.prepare_firmware:

        try:
            prepare_firmware(args.model)

        except (
            OSError, ValueError, KeyError, ImportError
        ) as exc:
            p.error(str(exc))

        return

    if args.transport in ("usb", "both"):

        try:
            import serial
        except ImportError:
            p.error("Install pyserial: pip install pyserial")

    if args.transport in ("ble", "both"):

        try:
            import bleak
        except ImportError:
            p.error("Install bleak: pip install bleak")

    meta = validate_metadata(PROFILES[args.model]["meta"])

    root = tk.Tk()

    Notepad(root, args, meta)

    root.mainloop()


if __name__ == "__main__":
    main()
