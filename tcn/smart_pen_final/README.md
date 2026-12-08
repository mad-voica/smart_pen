# Smart Pen — lightweight TCN

Train on the German WACV 2022 inertial trajectory dataset, export INT8, then run on an ESP32-C6 Pocket (preferred) or original ESP32 Thing Plus. The Nano remains the sensor acquisition and BLE controller.

## Laptop (Windows PowerShell, from this directory)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python ml/tcn.py --train
python ml/tcn.py --evaluate
python ml/export.py
```

Python 3.11 is also supported by the specified TensorFlow releases. Use `py -3.11` to create that environment instead. Install dependencies before running. Put these trusted pickle files in `dataset/`:

- all_x_dat_train_imu.pkl
- all_y_dat_train.pkl
- all_x_dat_val_imu.pkl
- all_y_dat_val.pkl

Assumed input order: acc1 XYZ, acc2 XYZ, gyro XYZ, magnetometer XYZ, force. Default retains acc1; use `--accelerometer 2` if the second sensor is closer to your mounting location. Confirm the actual channel order with the dataset provider. Input is in dataset units; output is in dataset coordinate units, not necessarily millimeters. Target trajectories are interpolated to the original sensor sequence length assuming matching start/end times; exact temporal alignment is not available in the supplied README. Normalization is fitted on training only. Validation is separated before windowing. The validation split is not an independent test set.

## Architecture

64 samples × 10 features, 100 Hz target sampling, four valid causal-aligned Conv1D layers (16 filters, kernel 3, dilations 1/2/4/8), crop to last five outputs, dense 2. 2,882 trainable parameters; 31-sample receptive field. One inference every five samples (20 Hz), five displacement pairs per invocation. First window is padded with its first sensor sample. Huber loss; train and plot cumulative path error. INT8 input/output and weights. The exported file includes metadata and biases, so it is larger than raw weights. Try `--filters 32` only if accuracy warrants it. Output model and normalization are generated, not supplied as trained artifacts.

## ESP32 (ESP-IDF terminal)

After successful export:

```sh
cd embedded
idf.py set-target esp32c6
idf.py build
idf.py -p COM5 flash monitor
```

Replace COM5 with your port. For the original Thing Plus use `idf.py set-target esp32` instead. Start with the default BENCHMARK=true, which uses synthetic sensor values solely to test allocation and inference latency. Target <30 ms per invocation; check actual arena consumption (initial budget 80 KiB). If the converter emits an unregistered or unsupported operator, inspect the list printed by export.py and adjust the resolver or convolution implementation. Neither target has been compiled or benchmarked here.

## Live integration contract (not yet integrated into existing Nano firmware)

Set BENCHMARK=false only after confirming UART pins and wiring. C6 uses GPIO16 TX / GPIO17 RX; original ESP32 uses GPIO17 TX / GPIO16 RX (verify physical breakout). Connect TX to RX in both directions and common ground; 3.3 V logic. UART 230400 baud. Send one newline-terminated CSV line of ten calibrated finite floats at 100 Hz. The ESP returns `D,dx0,dy0,...,dx4,dy4\n` after five valid input samples. CSV is a prototype protocol without sequence IDs; a final version should carry timestamps and sequence numbers, detect loss, and associate pressure with each returned point. Do not draw when pressure indicates pen-up; motion between strokes still needs estimation. Default console routing on C6 may need USB Serial/JTAG configuration to avoid pin conflicts; verify before using UART.

The original Nano firmware sends only nine IMU floats over BLE, so it must be adapted to acquire pressure, keep sensor timestamps and forward calibrated samples via UART; the laptop drawing code must accept returned displacements. These changes depend on the real sensor wiring and calibration and are not included in this standalone ML implementation. Preserve the original firmware until the interfaces are tested.

Collect paired local trajectories for calibration and held-out evaluation. Fit per-axis unit conversion, offset, orientation and pressure scaling from independent calibration trials; do not fit using held-out trajectories. A global proportional scale alone cannot guarantee transfer between pens, and inertial sensing alone cannot recover arbitrary absolute position or eliminate drift. The German data consists of isolated characters, not continuous pages.
