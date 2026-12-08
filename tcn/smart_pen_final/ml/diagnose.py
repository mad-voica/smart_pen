import numpy as np
from tensorflow import keras
from tcn import ROOT, load_split, windows

MODEL_DIR = ROOT / "models_exp8"
MAX_LAG = 8

norm = dict(np.load(MODEL_DIR / "normalization.npz"))

model = keras.models.load_model(
    MODEL_DIR / "tcn.keras",
    compile=False
)

records = load_split(
    "val", int(norm["accelerometer"])
)

predictions = []

for s, d in records:
    x, _, _ = windows([(s, d)], norm)

    pred = model(x, training=False).numpy()
    pred = pred.reshape(-1, 2)[:len(d)]
    pred *= norm["output_scale"]

    predictions.append((d, pred))


results = []

for lag in range(-MAX_LAG, MAX_LAG + 1):

    step_errors = []
    position_errors = []

    for true, pred in predictions:

        if len(true) <= 2 * MAX_LAG:
            continue

        # Use identical evaluation intervals for every lag.
        t = np.arange(MAX_LAG, len(true) - MAX_LAG)

        actual = true[t]
        shifted = pred[t + lag]

        step_errors.extend(
            np.sum((actual - shifted)**2, axis=1)
        )

        actual_path = np.cumsum(actual, axis=0)
        predicted_path = np.cumsum(shifted, axis=0)

        position_errors.extend(
            np.sum(
                (actual_path - predicted_path)**2,
                axis=1
            )
        )

    step_rmse = np.sqrt(np.mean(step_errors))
    position_rmse = np.sqrt(np.mean(position_errors))

    results.append((lag, step_rmse, position_rmse))

    print(
        f"Lag {lag:+3d} | "
        f"{lag * 10:+4d} ms | "
        f"Displacement RMSE: {step_rmse:.6f} | "
        f"Position RMSE: {position_rmse:.6f}"
    )


best = min(results, key=lambda r: r[1])

print("\nBest displacement alignment:")
print(f"Lag: {best[0]} samples")
print(f"Delay: {best[0] * 10} ms")
print(f"RMSE: {best[1]:.6f}")