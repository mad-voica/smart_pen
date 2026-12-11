import numpy as np
import tcn

MODEL_DIR = tcn.ROOT / "models_binary_30_future_144w_32dil"

norm = dict(np.load(MODEL_DIR / "normalization.npz"))

# Match preprocessing to the trained model
tcn.BINARY_PRESSURE = bool(norm["binary_pressure"])
tcn.PRESSURE_THRESHOLD = float(norm["pressure_threshold"])
tcn.GRAVITY_COMPENSATION = bool(norm["gravity_compensation"])

WINDOW = int(norm["window"])
LOOKAHEAD = int(norm["lookahead"])
HOP = int(norm["hop"])

# Load real validation recordings
records = tcn.load_split(
    "val",
    int(norm["accelerometer"]),
    correct=False
)

lengths = [len(s) for s, d in records]

print("Number of recordings:", len(records))
print("Shortest recording:", min(lengths))
print("Longest recording:", max(lengths))
print("Average length:", np.mean(lengths))

# Select the longest recording
s, d = max(records, key=lambda record: len(record[0]))

# Normalize using the original training parameters
features = ((s - norm["mean"]) / norm["std"]).astype(np.float32)

print("Original shape:", features.shape)

# Apply the same edge padding as the original model
features = np.pad(
    features,
    ((WINDOW - 1 - LOOKAHEAD, LOOKAHEAD), (0, 0)),
    mode="edge"
)

assert features.shape[1] == 10
assert len(features) >= WINDOW
assert np.isfinite(features).all()

output = tcn.ROOT / "test_features.npy"
np.save(output, features)

print("Padded shape:", features.shape)
print("Saved to:", output)