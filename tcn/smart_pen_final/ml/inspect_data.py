import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset'

HZ = 100
SAMPLES = [5, 748]
SPLIT = 'val'

# Load sensor data and ground-truth trajectories
with open(DATA / f'all_x_dat_{SPLIT}_imu.pkl', 'rb') as f:
    signals = pickle.load(f)

with open(DATA / f'all_y_dat_{SPLIT}.pkl', 'rb') as f:
    paths = pickle.load(f)

CHANNELS = [
    'Acc1 X', 'Acc1 Y', 'Acc1 Z',
    'Acc2 X', 'Acc2 Y', 'Acc2 Z',
    'Gyro X', 'Gyro Y', 'Gyro Z',
    'Mag X', 'Mag Y', 'Mag Z',
    'Pressure'
]

# General dataset information
print("\n========== DATASET INFORMATION ==========")

print("Sensor data type:", type(signals))
print("Trajectory data type:", type(paths))
print("Number of sensor recordings:", len(signals))
print("Number of trajectories:", len(paths))
print("First sensor sample shape:", np.shape(signals[0]))
print("First trajectory shape:", np.shape(paths[0]))

if len(signals) != len(paths):
    raise ValueError("Sensor and trajectory counts differ")

# Inspect selected samples
for sample_number in SAMPLES:

    i = sample_number - 1

    s = np.asarray(signals[i], dtype=np.float32)
    p = np.asarray(paths[i], dtype=np.float32)

    print(f"\n========== SAMPLE {sample_number} ==========")

    print("Sensor shape:", s.shape)
    print("Trajectory shape:", p.shape)
    print("Number of sensor readings:", len(s))
    print(f"Estimated duration: {(len(s)-1)/HZ:.3f} seconds")

    print("\nFirst 5 sensor readings:")
    print(s[:5])

    print("\nFirst 5 ground-truth coordinates:")
    print(p[:5])

    print("\nSensor statistics:")
    print(f"{'Channel':<12}{'Mean':>12}{'Std':>12}"
          f"{'Min':>12}{'Max':>12}")

    for j, name in enumerate(CHANNELS):

        print(
            f"{name:<12}"
            f"{s[:, j].mean():>12.3f}"
            f"{s[:, j].std():>12.3f}"
            f"{s[:, j].min():>12.3f}"
            f"{s[:, j].max():>12.3f}"
        )

    # Ground-truth trajectory statistics
    displacement = np.diff(p, axis=0)
    distances = np.linalg.norm(displacement, axis=1)

    print("\nTrajectory statistics:")
    print("Total path length:", distances.sum())
    print("Mean step length:", distances.mean())
    print("Maximum step length:", distances.max())
    print("Width:", np.ptp(p[:, 0]))
    print("Height:", np.ptp(p[:, 1]))
    print("Endpoint displacement:", np.linalg.norm(p[-1] - p[0]))

    # Save sensor readings as a readable CSV
    np.savetxt(
        ROOT / f'sample_{sample_number}_sensors.csv',
        s,
        delimiter=',',
        header=','.join(CHANNELS),
        comments=''
    )

    # Save ground-truth coordinates as CSV
    np.savetxt(
        ROOT / f'sample_{sample_number}_trajectory.csv',
        p,
        delimiter=',',
        header='x,y',
        comments=''
    )


# Plot sensor measurements and trajectories
fig, axes = plt.subplots(
    6, len(SAMPLES),
    figsize=(15, 19),
    squeeze=False
)

colors = ['red', 'green', 'blue']

for col, sample_number in enumerate(SAMPLES):

    i = sample_number - 1

    s = np.asarray(signals[i], dtype=np.float32)
    p = np.asarray(paths[i], dtype=np.float32)

    t = np.arange(len(s)) / HZ

    # Front accelerometer
    for j in range(3):
        axes[0, col].plot(
            t, s[:, j],
            color=colors[j],
            label=['X', 'Y', 'Z'][j]
        )

    axes[0, col].set_title(
        f'Sample {sample_number}: Front Accelerometer'
    )
    axes[0, col].set_ylabel('Dataset values')

    # Rear accelerometer
    for j in range(3):
        axes[1, col].plot(
            t, s[:, j + 3],
            color=colors[j],
            label=['X', 'Y', 'Z'][j]
        )

    axes[1, col].set_title('Rear Accelerometer')
    axes[1, col].set_ylabel('Dataset values')

    # Gyroscope
    for j in range(3):
        axes[2, col].plot(
            t, s[:, j + 6],
            color=colors[j],
            label=['X', 'Y', 'Z'][j]
        )

    axes[2, col].set_title('Gyroscope')
    axes[2, col].set_ylabel('Dataset values')

    # Magnetometer
    for j in range(3):
        axes[3, col].plot(
            t, s[:, j + 9],
            color=colors[j],
            label=['X', 'Y', 'Z'][j]
        )

    axes[3, col].set_title('Magnetometer')
    axes[3, col].set_ylabel('Dataset values')

    # Pressure
    axes[4, col].plot(
        t, s[:, 12],
        color='purple',
        label='Pressure'
    )

    axes[4, col].set_title('Pressure')
    axes[4, col].set_ylabel('Dataset values')

    # Ground-truth trajectory relative to start
    p = p - p[0]

    axes[5, col].plot(
        p[:, 0], p[:, 1],
        color='blue',
        label='Ground truth'
    )

    axes[5, col].scatter(
        *p[0], color='green',
        s=50, label='Start'
    )

    axes[5, col].scatter(
        *p[-1], color='red',
        s=50, label='End'
    )

    # Mark direction of movement
    for k in range(0, len(p) - 1, 10):

        dx, dy = p[k + 1] - p[k]

        axes[5, col].annotate(
            '',
            xy=(p[k, 0] + dx, p[k, 1] + dy),
            xytext=(p[k, 0], p[k, 1]),
            arrowprops=dict(
                arrowstyle='->',
                color='black'
            )
        )

    axes[5, col].set_title('Ground-Truth Trajectory')
    axes[5, col].set_aspect('equal')
    axes[5, col].set_xlabel('X')
    axes[5, col].set_ylabel('Y')

    for row in range(6):

        ax = axes[row, col]
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

        if row < 5:
            ax.set_xlabel('Time (seconds)')


plt.tight_layout()

output = ROOT / 'sensor_comparison.png'
plt.savefig(output, dpi=150)

print("\n========== FILES SAVED ==========")
print(output)

for n in SAMPLES:
    print(ROOT / f'sample_{n}_sensors.csv')
    print(ROOT / f'sample_{n}_trajectory.csv')

plt.show()