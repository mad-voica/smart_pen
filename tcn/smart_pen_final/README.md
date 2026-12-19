# Smart Pen — Embedded Handwriting Reconstruction

UC Berkeley EECS 149 Final Project

Real-time handwriting reconstruction on ordinary paper using an Arduino Nano 33 BLE, onboard motion sensors, and an embedded Temporal Convolutional Network (TCN).

The Arduino acquires sensor data, performs INT8 neural network inference locally, and transmits predicted pen displacements to a digital notepad over Bluetooth Low Energy (BLE), USB, or both.

## Model Specifications

| Specification | MAG | NO-MAG |
|---|---|---|
| Input features | 10 | 7 |
| Accelerometer | Yes | Yes |
| Gyroscope | Yes | Yes |
| Magnetometer | Yes | No |
| Binary contact | Yes | Yes |
| Feature sampling rate | 100 Hz | 100 Hz |
| Window size | 144 | 144 |
| Lookahead | 30 | 30 |
| Hop size | 5 | 5 |
| Inference frequency | 20 Hz | 20 Hz |
| Quantization | INT8 | INT8 |
| Quantized model size | 12,440 bytes | 12,336 bytes |

Both models predict five pairs of two-dimensional displacements per inference, producing a 100 Hz predicted trajectory stream.

Although both models are stored in the repository, only the selected model is loaded onto the microcontroller.

---

## 1. Repository Setup

Clone the repository and check out the TCN branch:

```bash
git fetch origin
git switch madalina/tcn
```

From the repository root, navigate to:

```bash
cd tcn/smart_pen_final
```

All remaining commands should be executed from this directory.

## 2. Python Environment

### Windows (PowerShell)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Debian/Ubuntu, install Tkinter if necessary:

```bash
sudo apt install python3-tk
```

### Verify dependencies

```bash
python -m pip check
python -c "import serial, bleak, numpy, tensorflow, tkinter; print('Deployment dependencies OK')"
```

## 3. Arduino Setup

Install Arduino IDE.

Install the following board package:

- Arduino Mbed OS Nano Boards

Select:

- Arduino Nano 33 BLE (original LSM9DS1 version)

Install the following libraries through Arduino Library Manager:

- Arduino_LSM9DS1
- ArduinoBLE
- Chirale_TensorFlowLite

### Button Wiring

- D3 and D4 are shorted together.
- Both pins must be configured as INPUT_PULLDOWN.
- The button connects to 3.3 V when pressed.
- HIGH represents pen contact.
- LOW represents no contact.

The contact signal is binary. There is no analog pressure threshold.

## 4. Prepare Firmware

Choose ONE of the following models.

### MAG Model (10 features)

```bash
python live_notepad.py --prepare-firmware --model mag
```

### NO-MAG Model (7 features)

```bash
python live_notepad.py --prepare-firmware --model no_mag
```

The preparation script validates the selected TFLite model, quantization parameters, normalization statistics, and embedded weights.

It prepares the following files:

```text
embedded/live_pen/model_data.h
embedded/live_pen/model_config.h
```

Do not manually mix headers from different models.

Firmware preparation does not automatically upload firmware to the Arduino.

## 5. Compile and Upload Firmware

1. Connect the Arduino to the computer using USB.
2. Open embedded/live_pen/live_pen.ino in Arduino IDE.
3. Select Arduino Nano 33 BLE.
4. Select the correct serial port.
5. Click Verify to compile.
6. Click Upload.
7. Close the Arduino Serial Monitor before launching the Python notepad.

Preparation and recompilation are required when switching models. Firmware modifications also require recompilation and uploading.

It is NOT necessary to recompile every time the notepad is launched or the communication method changes.

## 6. Find the USB Port

```bash
python -m serial.tools.list_ports
```

Example serial ports:

| Operating System | Example |
|---|---|
| Windows | COM5 |
| macOS | /dev/cu.usbmodem1101 |
| Linux | /dev/ttyACM0 |

Replace the example port in the commands below with the actual port.

## 7. Run MAG Model

### BLE Only

```bash
python live_notepad.py --model mag --transport ble
```

### USB Only

Windows:

```powershell
python live_notepad.py --model mag --transport usb --port COM5
```

macOS:

```bash
python live_notepad.py --model mag --transport usb --port /dev/cu.usbmodem1101
```

Linux:

```bash
python live_notepad.py --model mag --transport usb --port /dev/ttyACM0
```

### USB and BLE Simultaneously

```bash
python live_notepad.py --model mag --transport both --port COM5
```

### Automatic USB Port Detection

```bash
python live_notepad.py --model mag --transport usb
```

## 8. Run NO-MAG Model

### BLE Only

```bash
python live_notepad.py --model no_mag --transport ble
```

### USB Only

Windows:

```powershell
python live_notepad.py --model no_mag --transport usb --port COM5
```

macOS:

```bash
python live_notepad.py --model no_mag --transport usb --port /dev/cu.usbmodem1101
```

Linux:

```bash
python live_notepad.py --model no_mag --transport usb --port /dev/ttyACM0
```

### USB and BLE Simultaneously

```bash
python live_notepad.py --model no_mag --transport both --port COM5
```

### Automatic USB Port Detection

```bash
python live_notepad.py --model no_mag --transport usb
```

The model selected in the Python interface must match the model uploaded to the Arduino.

The BLE advertising names are:

- MAG: SmartPenTCN
- NO-MAG: SmartPenNoMag

## 9. Additional Notepad Options

### Track movement while pen is lifted

Useful for repositioning between letters, adding dots, and writing disconnected strokes.

```bash
python live_notepad.py --model mag --transport ble --track-pen-up
```

### Freeze movement while pen is lifted

Reduces accumulated cursor drift while the button is released.

```bash
python live_notepad.py --model mag --transport ble --freeze-pen-up
```

### Change Drawing Scale

```bash
python live_notepad.py --model mag --transport ble --scale 6
```

### Disable Y-Axis Inversion

```bash
python live_notepad.py --model mag --transport ble --no-flip-y
```

### Connect to a Specific BLE Device

Replace YOUR_BLE_ADDRESS with the actual device address or macOS BLE UUID.

```bash
python live_notepad.py --model mag --transport ble --address YOUR_BLE_ADDRESS
```

### Display All Available Arguments

```bash
python live_notepad.py --help
```

### Command-Line Reference

| Argument | Description |
|---|---|
| --prepare-firmware | Prepare selected model for Arduino |
| --model mag | Select magnetometer model |
| --model no_mag | Select non-magnetometer model |
| --transport ble | Bluetooth Low Energy |
| --transport usb | USB serial communication |
| --transport both | USB and BLE simultaneously |
| --port | Specify USB serial port |
| --address | Specify BLE device address |
| --scale | Drawing scale in pixels/mm |
| --no-flip-y | Disable Y-axis inversion |
| --freeze-pen-up | Freeze motion when button is released |
| --track-pen-up | Track movement between strokes |

## 10. Relevant Repository Structure

```text
smart_pen_final/
│
├── live_notepad.py
├── requirements.txt
├── README.md
├── benchmark_tcn.py
├── evaluate_int8.py
│
├── embedded/
│   └── live_pen/
│       ├── live_pen.ino
│       ├── model_data.h
│       └── model_config.h
│
├── benchmarks/
│   ├── mag_int8/
│   │   └── tcn_micro_benchmark/
│   │       ├── tcn.tflite
│   │       ├── model_data.h
│   │       └── conversion_report.json
│   │
│   └── physical_int8/
│       └── tcn_micro_benchmark/
│           ├── tcn.tflite
│           ├── model_data.h
│           └── conversion_report.json
│
└── ml/
    ├── tcn.py
    ├── real_pen.py
    └── real_pen_results/
        └── expanded/
            ├── physical_mag/
            │   └── target_only/
            │       ├── tcn.keras
            │       └── normalization.npz
            │
            └── physical/
                └── target_only/
                    ├── tcn.keras
                    └── normalization.npz
```

### Model File Descriptions

| File | Purpose |
|---|---|
| tcn.keras | Original unquantized trained model and weights |
| tcn.tflite | INT8 quantized TensorFlow Lite model |
| model_data.h | Embedded model weights |
| model_config.h | Feature normalization and quantization constants |
| normalization.npz | Original training normalization parameters |
| conversion_report.json | Quantized model metadata |

## 11. Training and Benchmarking

Display available commands:

```bash
python ml/real_pen.py --help
python benchmark_tcn.py --help
python evaluate_int8.py --help
```

### Evaluate Both Quantized Models

```bash
python evaluate_int8.py --model both
```

### Evaluate MAG

```bash
python evaluate_int8.py --model mag
```

### Evaluate NO-MAG

```bash
python evaluate_int8.py --model physical
```

Note that the offline evaluation script uses physical for NO-MAG, whereas the live notepad uses no_mag.

Offline evaluation requires the original recording archive and saved data splits. These are not necessary for live deployment.

The Arduino microbenchmark sketch is separate from the live firmware. After running the microbenchmark, upload live_pen.ino again before using the notepad.

## 12. Troubleshooting

### USB connection fails

- Close Arduino Serial Monitor and Serial Plotter.
- Verify the port using python -m serial.tools.list_ports.
- Ensure no other programs are accessing the Arduino.

### BLE connection fails

- Verify Bluetooth is enabled.
- Ensure the Arduino is powered.
- Confirm that the correct firmware has been uploaded.
- Close other programs connected to the device.

### Connected but nothing is drawn

- Allow approximately 1.44 seconds for initial window acquisition.
- Verify the D3 button state.
- Confirm the model selected in Python matches the uploaded firmware.

### Model mismatch

Stop the notepad, prepare the intended model, compile and upload the firmware, and restart the notepad with the matching model argument.

### Position Drift

The model predicts relative displacement rather than absolute position. Accumulated displacement errors can cause drift.

The stationary motion filter and pen-up freezing reduce drift, but absolute position tracking remains a limitation.

## 13. System Architecture

```text
IMU + Binary Contact
        |
        v
100 Hz Feature Acquisition
        |
        v
Normalization + INT8 Quantization
        |
        v
144-Sample TCN Input Window
        |
        v
Onboard TCN Inference
        |
        v
5 Predicted (dx, dy) Pairs
        |
        v
BLE and/or USB
        |
        v
Python Digital Notepad
```

All live neural network inference takes place on the Arduino. The computer receives and renders the predicted displacements.

