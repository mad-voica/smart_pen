# Smart Pen — Real-Time Handwriting Reconstruction

UC Berkeley | EECS 149/249A | Fall 2026

A smart ballpoint pen that digitizes handwriting on ordinary paper
using inertial sensors and embedded machine learning, without
requiring a specialized writing surface.

The Arduino Nano 33 BLE performs neural network inference directly
on the microcontroller and transmits predicted pen displacements
via Bluetooth Low Energy (BLE) or USB to a digital notepad.

## System Overview

- Custom-designed, 3D-printed pen housing.
- Three-axis accelerometer, gyroscope, and magnetometer (LSM9DS1).
- Mechanical button for detecting contact with paper.
- INT8-quantized Temporal Convolutional Network (TCN).
- Python-based digital handwriting interface.

## Model Specifications

| Parameter | Value |
|---|---|
| Trainable parameters (MAG) | 2,618 |
| Sampling frequency | 100 Hz |
| Input window | 144 samples |
| Inference frequency | 20 Hz |
| Output | 5 × (Δx, Δy) |
| Algorithmic delay | 300 ms |
| Quantized model size (MAG) | 12,440 bytes |
| Quantized model size (NO-MAG) | 12,336 bytes |

Both magnetometer-enabled (MAG) and magnetometer-free (NO-MAG)
models are included.

## Getting Started

### 1. Clone and install dependencies

```bash
git clone https://github.com/mad-voica/smart_pen.git
cd smart_pen/tcn/smart_pen_final
python -m pip install -r requirements.txt
```

### 2. Configure the Arduino

Install Arduino IDE, the Arduino Mbed OS Nano Boards package,
and the following libraries:

- Arduino_LSM9DS1
- ArduinoBLE
- Chirale_TensorFlowLite

### 3. Prepare and upload the firmware

```bash
python live_notepad.py --prepare-firmware --model mag
```

Open `embedded/live_pen/live_pen.ino` in Arduino IDE,
select Arduino Nano 33 BLE, compile, and upload.

### 4. Launch the digital notepad

**Bluetooth:**

```bash
python live_notepad.py --model mag --transport ble
```

**USB:**

```bash
python live_notepad.py --model mag --transport usb --port COM5
```

Replace `COM5` with your Arduino's serial port.
To use the magnetometer-free model, replace `mag` with `no_mag`
in both firmware preparation and notepad commands.

## Evaluation

The magnetometer-enabled model achieved the following results
during offline evaluation on held-out tablet recordings:

| Metric | FP32 | INT8 |
|---|---:|---:|
| Position RMSE (mm) | 10.154 | 10.171 |
| Displacement RMSE (mm) | 0.459 | 0.462 |
| Normalized DTW | 0.200 | 0.200 |
| Pearson correlation | 0.945 | 0.945 |

[Full evaluation results and trajectory plots](tcn/smart_pen_final/benchmarks/int8_accuracy/)

## Repository Structure

- `smart_pen_v1/` — Earlier sensor-processing and desktop implementations.
- `tcn/smart_pen_final/` — Final embedded ML implementation, trained models,
  firmware, training scripts, and evaluation results.

[Detailed setup, training, benchmarking, and troubleshooting guide](tcn/smart_pen_final/README.md)

Pretrained models are provided for deployment. Reproducing the
offline evaluation additionally requires the original recording dataset.

## Authors

Rishaan Bansal, Carly Sweeney, Gauri Mutha, and Madalina Voica.

UC Berkeley, EECS 149/249A, Fall 2026.
