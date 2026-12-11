"""Train and/or evaluate a compact, causal pen trajectory regressor."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset'

WINDOW, FEATURES, HOP, HZ = 144, 10, 5, 100 #64 or 80 windows usually
DILATIONS = (1, 2, 4, 8, 16, 32) #usually stop at 8 or 16
CONTEXT = 2 * sum(DILATIONS)
TRAJECTORY_WEIGHT = 0.0025 #usually .025 
LOOKAHEAD = 20
DIRECTION_WEIGHT = 0.0025 #usually 0.0025
GRAVITY_COMPENSATION = False
BINARY_PRESSURE = True
PRESSURE_THRESHOLD = 400
PEARSON_WEIGHT = 0
CORRECT_TARGETS = True
JUMP_THRESHOLD = 0.25
MAX_JUMP_DISTANCE = 5
OUTPUT_SCALE = None # Pearson should use original coordinate system, rather than a stretched/squeezed 
                    # normalized system

MODELS = ROOT / 'models_binary_20_future_144w_32dil'


def preprocess_sensors(s):
    s = s.copy()

    if BINARY_PRESSURE:
        s[:, 9] = (
            s[:, 9] >= PRESSURE_THRESHOLD
        ).astype(np.float32)

    return s

def correct_trajectory(p, aligned, pressure):

    corrected = aligned.copy()

    n = len(aligned)
    m = len(p)

    # Detect large jumps in the ORIGINAL trajectory.
    distances = np.linalg.norm(
        np.diff(p, axis=0),
        axis=1
    )

    jumps = np.where(
        distances > JUMP_THRESHOLD
    )[0]

    # Detect low-pressure intervals.
    pen_up = pressure < PRESSURE_THRESHOLD

    intervals = []
    i = 0

    while i < n:

        if not pen_up[i]:
            i += 1
            continue

        start = i

        while i < n and pen_up[i]:
            i += 1

        end = i - 1

        # Require at least two consecutive low readings.
        if end - start + 1 >= 2:
            intervals.append((start, end))

    corrected_intervals = set()

    for j in jumps:

        # Map original trajectory jump to sensor timeline.
        jump_start = j * (n - 1) / (m - 1)
        jump_end = (j + 1) * (n - 1) / (m - 1)

        jump_time = (jump_start + jump_end) / 2

        if not intervals:
            continue

        # Find the closest low-pressure interval.
        def distance(interval):
            a, b = interval
            return max(a - jump_time, jump_time - b, 0)

        start, end = min(intervals, key=distance)

        if distance((start, end)) > MAX_JUMP_DISTANCE:
            continue

        if (start, end) in corrected_intervals:
            continue

        # Anchor at the last position before lifting
        # and the first position after contact resumes.
        left = start - 1
        right = end + 1

        # Require both anchors to exist.
        if left < 0 or right >= n:
            continue

        # Avoid altering handwriting outside the interval.
        if jump_start < left or jump_end > right:
            continue

        # Interpolate between the two anchor positions.
        corrected[left:right + 1] = np.linspace(
            aligned[left],
            aligned[right],
            right - left + 1
        )

        corrected_intervals.add((start, end))

    return corrected, len(corrected_intervals)
def load_split(split, accelerometer=1, correct=None):
    if correct is None:
        correct = CORRECT_TARGETS
    # only load trusted pickle files. Channel order is an explicit assumption.
    with open(DATA / f'all_x_dat_{split}_imu.pkl', 'rb') as f:
        signals = pickle.load(f)
    with open(DATA / f'all_y_dat_{split}.pkl', 'rb') as f:
        paths = pickle.load(f)
    if len(signals) != len(paths):
        raise ValueError('Input/target sample counts differ')
    indices = list(range(3*(accelerometer-1), 3*accelerometer)) + list(range(6, 13))
    result = []
    corrected_recordings = 0
    corrected_intervals = 0
    for i, (s, p) in enumerate(zip(signals, paths)):
        s, p = np.asarray(s, np.float32), np.asarray(p, np.float32)
        if s.ndim != 2 or s.shape[1] != 13 or p.ndim != 2 or p.shape[1] != 2:
            raise ValueError(f'Sample {i}: unexpected shapes {s.shape}, {p.shape}')
        if len(s) < 2 or len(p) < 2 or not np.isfinite(s).all() or not np.isfinite(p).all():
            raise ValueError(f'Sample {i}: invalid or nonfinite data')
        # Approximate alignment: the released target has been resampled to 100 points.
        # Assumes matching recording start/end; not a verified timestamp alignment.
        aligned = np.stack([
        np.interp(
            np.linspace(0, 1, len(s)),
            np.linspace(0, 1, len(p)),
            p[:, j]
        )
        for j in range(2)
        ], axis=1).astype(np.float32)

        # Correct discontinuities BEFORE calculating displacements.
        if correct:

            aligned, count = correct_trajectory(
                p,
                aligned,
                s[:, 12]
            )

            corrected_intervals += count

            if count > 0:
                corrected_recordings += 1

        delta = np.diff(
            aligned,
            axis=0,
            prepend=aligned[:1]
        )

        s = preprocess_sensors(s[:, indices])

        result.append((s, delta))

    if correct:
        print(
            f"{split}: corrected {corrected_intervals} "
            f"pen-up intervals in "
            f"{corrected_recordings}/{len(result)} recordings"
        )
    return result


def fit_normalization(records):
    x = np.concatenate([s for s, _ in records]); y = np.concatenate([d for _, d in records])
    return dict(mean=x.mean(0), std=np.maximum(x.std(0), 1e-6), output_scale=np.maximum(np.sqrt(np.mean(y*y, axis=0)), 1e-6))


def windows(records, norm):
    xs, ys, masks = [], [], []
    for s, d in records:
        s = (s - norm['mean']) / norm['std']; d = d / norm['output_scale']
        padded = np.pad(s,  ((WINDOW - 1 - LOOKAHEAD, LOOKAHEAD), (0, 0)), mode='edge')
        for end in range(HOP, len(s)+HOP, HOP):
            # Repeat final sensor value for partial block; mask padded targets.
            k = min(end, len(s)); start = end-HOP
            a = padded[max(0,end-1):min(end-1+WINDOW,len(padded))]
            if len(a) < WINDOW:
                a = np.pad(a, ((0, WINDOW-len(a)), (0,0)), mode='edge')
            target = np.zeros((HOP,2), np.float32); target[:k-start] = d[start:k]
            mask = np.zeros(HOP, np.float32); mask[:k-start] = 1
            xs.append(a); ys.append(target)
            # Mask is supplied separately, so artificial tail labels do not train the model.
            masks.append(mask)
    return np.asarray(xs,np.float32), np.asarray(ys,np.float32), np.asarray(masks,np.float32)

def full_sequences(records, norm):
    max_len = max(len(s) for s, _ in records)

    xs = np.zeros(
        (len(records), max_len + CONTEXT, FEATURES),
        dtype=np.float32
    )

    ys = np.zeros(
        (len(records), max_len, 2),
        dtype=np.float32
    )

    masks = np.zeros(
        (len(records), max_len),
        dtype=np.float32
    )

    for i, (s, d) in enumerate(records):
        s = (s - norm['mean']) / norm['std']
        d = d / norm['output_scale']

        n = len(s)

        padded = np.pad(
            s,
            ((CONTEXT - LOOKAHEAD, LOOKAHEAD), (0, 0)),
            mode='edge'
        )

        xs[i, :n + CONTEXT] = padded

        # Pad shorter recordings with their last reading.
        xs[i, n + CONTEXT:] = s[-1]

        ys[i, :n] = d
        masks[i, :n] = 1.0

    return xs, ys, masks

def build_tcn(filters=16, full_sequence=False):

    input_length = None if full_sequence else WINDOW

    inp = keras.Input(
        (input_length, FEATURES),
        name='sensors'
    )

    x = inp

    for dilation in DILATIONS:
        x = keras.layers.Conv1D(
            filters,
            kernel_size=3,
            dilation_rate=dilation,
            padding='valid',
            activation='relu'
        )(x)

    if not full_sequence:
        x = keras.layers.Cropping1D(
            (WINDOW - CONTEXT - HOP, 0)
        )(x)

    out = keras.layers.Dense(
        2,
        name='delta'
    )(x)

    return keras.Model(inp, out)

"""Center and scale both GT and predicted handwriting to have common comparison grounds.
    Preserves aspect rations, orientation, curvature and relative geometry. 
    Needed for scale-invariant shape comparison
"""
def normalize_shape(path):

    path = np.asarray(path, dtype=np.float64)

    # remove translation
    centered = path - np.mean(path, axis=0)

    # calculate a common scale for both axes
    scale = np.sqrt(
        np.mean(np.sum(centered ** 2, axis=1))
    )

    if scale < 1e-8:
        return np.zeros_like(centered)

    return centered / scale
""" Same idea as posotion RMSE but with trajectories normalized. It assumes timesteps match, which
may or may not be true. Hence, Dynamic Time Warping (DTW) is implemented as evaluation parameter. 
"""
def shape_rmse(true_path, pred_path):

    true_normalized = normalize_shape(true_path)
    pred_normalized = normalize_shape(pred_path)

    return np.sqrt(
        np.mean(
            np.sum(
                (true_normalized - pred_normalized) ** 2,
                axis=1
            )
        )
    )

"""  Dynamic Time Warping (DTW) will find optimal sequential matching between GT timesteps and 
pred timesteps, allowing for better RMSE and correspondence calculations. Finds the path that 
minimizes the total matching cost. Then divide by the number of matched points to obtain 
a mean distance along that path. 
"""
def dtw_distance(true_path, pred_path):

    a = np.asarray(true_path, dtype=np.float64)
    b = np.asarray(pred_path, dtype=np.float64)

    n, m = len(a), len(b)

    distances = np.linalg.norm(
        a[:, None, :] - b[None, :, :],
        axis=2
    )

    cost = np.full((n + 1, m + 1), np.inf)

    steps = np.zeros(
        (n + 1, m + 1),
        dtype=np.int32
    )

    cost[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):

            candidates = [
                (cost[i - 1, j - 1], steps[i - 1, j - 1]),
                (cost[i - 1, j], steps[i - 1, j]),
                (cost[i, j - 1], steps[i, j - 1])
            ]

            best_cost, best_steps = min(candidates)

            cost[i, j] = (
                distances[i - 1, j - 1] + best_cost
            )

            steps[i, j] = best_steps + 1

    return cost[n, m] / max(steps[n, m], 1)

"""Calculate Pearson trajectory correlation. measures the correlation between the two centered 
trajectories, treating their combined X and Y coordinates as one vector.
"""
def trajectory_pearson(true_path, pred_path):

    a = np.asarray(true_path, dtype=np.float64)
    b = np.asarray(pred_path, dtype=np.float64)

    a = a - np.mean(a, axis=0)
    b = b - np.mean(b, axis=0)

    numerator = np.sum(a * b)

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator < 1e-8:
        return 0.0

    return np.clip(
        numerator / denominator,
        -1.0,
        1.0
    )

def evaluate(records, norm, predict, name, plot=True):
    import matplotlib.pyplot as plt
    errors, endpoints, step_errors = [], [], []
    shape_errors = []
    dtw_errors = []
    normalized_dtw_errors = []
    pearson_scores = []
    #fig, axes = plt.subplots(2, 3, figsize=(11,7)) if plot else (None, [])

    #NEW 
    N_PLOTS = min(36, len(records))

    rng = np.random.default_rng(42)

    selected = list(range(min(6, N_PLOTS)))

    selected += rng.choice(
        np.arange(6, len(records)),
        size=N_PLOTS - len(selected),
        replace=False
    ).tolist()

    plot_indices = {
        idx: j for j, idx in enumerate(selected)
    }

    fig, axes = (
        plt.subplots(6, 6, figsize=(22, 22))
        if plot else (None, [])
    )
    # UNTIL HERE
    for i, (s,d) in enumerate(records):
        x, _, _ = windows([(s,d)], norm)
        pred = predict(x).reshape(-1,2)[:len(d)] * norm['output_scale']
        # save predictions from the first sample
        if i == 0:
            if BINARY_PRESSURE:
                pen_down = s[:, 9].astype(np.int32)
            else:
                pen_down = (
                    s[:, 9] >= PRESSURE_THRESHOLD
                ).astype(np.int32)
            data = np.column_stack((pred, pen_down))

            np.savetxt(
                ROOT / 'pen_data.csv',
                data,
                delimiter=',',
                header='dx,dy,pen_down',
                comments=''
            )
        # Ground truth is relative to the start of each isolated recording.
        true_path = np.cumsum(d, axis=0); 
        path = np.cumsum(pred, axis=0)
                # Shape similarity independent of size.
        shape_errors.append(
            shape_rmse(true_path, path)
        )

        # DTW in original coordinates.
        dtw_errors.append(
            dtw_distance(true_path, path)
        )

        # DTW independent of size and translation.
        normalized_dtw_errors.append(
            dtw_distance(
                normalize_shape(true_path),
                normalize_shape(path)
            )
        )

        # Pearson trajectory correlation.
        pearson_scores.append(
            trajectory_pearson(true_path, path)
        )
        errors.append(np.sum((path-true_path)**2,axis=1)); endpoints.append(np.linalg.norm(path[-1]-true_path[-1])); step_errors.append(np.sum((pred-d)**2,axis=1))
        #if plot and i < 6:
            #ax = axes.flat[i]; ax.plot(*true_path.T,label='Ground truth'); ax.plot(*path.T,label='Prediction'); ax.set_aspect('equal'); ax.set_title(f'Sample {i+1}'); ax.legend(fontsize=7)
        #NEW
        if plot and i in plot_indices:

            ax = axes.flat[plot_indices[i]]

            ax.plot(*true_path.T, label='Ground truth')
            ax.plot(*path.T, label='Prediction')

            ax.set_aspect('equal')
            ax.set_title(
                f'Sample {i+1}\n'
                f'Shape RMSE: {shape_errors[-1]:.3f}\n'
                f'Norm. DTW: {normalized_dtw_errors[-1]:.3f}',
                fontsize=9
            )
            ax.legend(fontsize=6)
        #UNTIL HERE
    print(f'{name}: position RMSE={np.sqrt(np.mean(np.concatenate(errors))):.6g}; displacement RMSE={np.sqrt(np.mean(np.concatenate(step_errors))):.6g}; mean endpoint error={np.mean(endpoints):.6g} (dataset coordinate units)')
    print(
    f"{name}: "
    f"shape RMSE={np.mean(shape_errors):.6f}; "
    f"DTW={np.mean(dtw_errors):.6f}; "
    f"normalized DTW={np.mean(normalized_dtw_errors):.6f}; "
    f"Pearson={np.mean(pearson_scores):.6f}"
    )
    if plot:
        fig.tight_layout(); fig.savefig(MODELS / f'{name}_trajectories.png', dpi=150); plt.close(fig)

def masked_pearson_loss(true_path, pred_path, mask):

    epsilon = 1e-8

    mask = tf.cast(mask, pred_path.dtype)

    # Expand mask from (batch, time)
    # to (batch, time, 1).
    mask = mask[..., None]

    # Count valid timesteps.
    count = tf.reduce_sum(
        mask,
        axis=1,
        keepdims=True
    )

    count = tf.maximum(count, 1.0)

    # Compute means using valid timesteps only.
    true_mean = tf.reduce_sum(
        true_path * mask,
        axis=1,
        keepdims=True
    ) / count

    pred_mean = tf.reduce_sum(
        pred_path * mask,
        axis=1,
        keepdims=True
    ) / count

    # Center both trajectories.
    a = (true_path - true_mean) * mask
    b = (pred_path - pred_mean) * mask

    # Pearson numerator.
    numerator = tf.reduce_sum(
        a * b,
        axis=[1, 2]
    )

    # Norms of the centered trajectories.
    true_energy = tf.reduce_sum(
        tf.square(a),
        axis=[1, 2]
    )

    pred_energy = tf.reduce_sum(
        tf.square(b),
        axis=[1, 2]
    )

    denominator = (
        tf.sqrt(true_energy + epsilon)
        * tf.sqrt(pred_energy + epsilon)
    )

    correlation = numerator / denominator

    correlation = tf.clip_by_value(
        correlation,
        -1.0,
        1.0
    )

    loss = 1.0 - correlation

    # Ignore constant ground-truth trajectories,
    # for which Pearson correlation is undefined.
    loss = tf.where(
        true_energy > epsilon,
        loss,
        tf.zeros_like(loss)
    )

    return loss
@keras.utils.register_keras_serializable(package="SmartPen")
def trajectory_loss(y_true, y_pred):

    mask = y_true[..., 2]
    y_true = y_true[..., :2]

    # Individual displacement error
    displacement_loss = keras.losses.huber(
        y_true, y_pred
    )

    # Accumulated trajectory error
    true_path = tf.cumsum(y_true, axis=1)
    pred_path = tf.cumsum(y_pred, axis=1)

    position_loss = tf.reduce_mean(
        tf.square(true_path - pred_path),
        axis=-1
    )
    # Direction error
    epsilon = 1e-6

    true_norm = tf.sqrt(
        tf.reduce_sum(tf.square(y_true), axis=-1)
        + epsilon**2
    )

    pred_norm = tf.sqrt(
        tf.reduce_sum(tf.square(y_pred), axis=-1)
        + epsilon**2
    )

    dot_product = tf.reduce_sum(
        y_true * y_pred, axis=-1
    )

    cosine = dot_product / (true_norm * pred_norm)
    cosine = tf.clip_by_value(cosine, -1.0, 1.0)

    direction_loss = 1.0 - cosine

    # Ignore direction when actual movement is negligible
    valid = tf.cast(true_norm > 0.05, y_pred.dtype)

    direction_loss *= valid
        # Restore original coordinate proportions.
    true_path_original = true_path * OUTPUT_SCALE
    pred_path_original = pred_path * OUTPUT_SCALE

    pearson_loss = masked_pearson_loss(
        true_path_original,
        pred_path_original,
        mask
    )

    # Expand to (batch, 1) so that it can
    # broadcast across the timestep losses.
    pearson_loss = pearson_loss[:, None]

    return (
        displacement_loss
        + TRAJECTORY_WEIGHT * position_loss
        + DIRECTION_WEIGHT * direction_loss
        + PEARSON_WEIGHT * pearson_loss
    )

def main():

    global OUTPUT_SCALE
    p = argparse.ArgumentParser()

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', action='store_true')
    mode.add_argument('--evaluate', action='store_true')

    p.add_argument(
        '--accelerometer',
        type=int,
        choices=[1, 2],
        default=1
    )

    p.add_argument('--filters', type=int, default=16)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)

    args = p.parse_args()

    MODELS.mkdir(exist_ok=True)
    keras.utils.set_random_seed(args.seed)

    if args.train:

        train = load_split('train', args.accelerometer)
        val = load_split('val', args.accelerometer)

        norm = fit_normalization(train)
        OUTPUT_SCALE = tf.constant(
            norm['output_scale'],
            dtype=tf.float32
        )
        norm['accelerometer'] = np.array(args.accelerometer)
        norm['window'] = np.array(WINDOW)
        norm['features'] = np.array(FEATURES)
        norm['hop'] = np.array(HOP)
        norm['hz'] = np.array(HZ)
        norm['dilations'] = np.array(DILATIONS)
        norm['filters'] = np.array(args.filters)

        norm['trajectory_weight'] = np.array(TRAJECTORY_WEIGHT)
        norm['direction_weight'] = np.array(DIRECTION_WEIGHT)
        norm['lookahead'] = np.array(LOOKAHEAD)

        norm['gravity_compensation'] = np.array(GRAVITY_COMPENSATION)
        norm['binary_pressure'] = np.array(BINARY_PRESSURE)
        norm['pressure_threshold'] = np.array(PRESSURE_THRESHOLD)

        norm['seed'] = np.array(args.seed)
        norm['max_epochs'] = np.array(args.epochs)

        np.savez(
            MODELS / 'normalization.npz',
            **norm
        )

        # Train on complete character trajectories.
        x, y, w = full_sequences(train, norm)
        vx, vy, vw = full_sequences(val, norm)

        y = np.concatenate(
            (y, w[..., None]),
            axis=-1
        )

        vy = np.concatenate(
            (vy, vw[..., None]),
            axis=-1
        )
        training_model = build_tcn(
            args.filters,
            full_sequence=True
        )

        training_model.summary()

        training_model.compile(
            optimizer=keras.optimizers.Adam(1e-3),
            loss=trajectory_loss
        )

        training_model.fit(
            x,
            y,
            sample_weight=w,
            validation_data=(vx, vy, vw),
            epochs=args.epochs,
            batch_size=64,
            callbacks=[
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=15,
                    min_lr=1e-6,
                    verbose=1
                ),

                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=45,
                    restore_best_weights=True
                )
            ]
        )

        # Transfer the learned weights into the
        # fixed-size embedded inference model.
        model = build_tcn(
            args.filters,
            full_sequence=False
        )

        model.set_weights(
            training_model.get_weights()
        )

        print("\nEmbedded inference model:")
        model.summary()

        model.save(MODELS / 'tcn.keras')

    else:

        norm = dict(
            np.load(MODELS / 'normalization.npz')
        )

        val = load_split(
            'val',
            int(norm['accelerometer'])
        )

        model = keras.models.load_model(
            MODELS / 'tcn.keras',
            compile=False
        )

    # Evaluate against the original ground truth.
    val_original = load_split(
        'val',
        int(norm['accelerometer']),
        correct=False
    )

    evaluate(
        val_original,
        norm,
        lambda x: model(x, training=False).numpy(),
        'fp32_original'
    )

    # Evaluate against the corrected ground truth.
    if CORRECT_TARGETS:

        val_corrected = load_split(
            'val',
            int(norm['accelerometer']),
            correct=True
        )

        evaluate(
            val_corrected,
            norm,
            lambda x: model(x, training=False).numpy(),
            'fp32_corrected'
        )

if __name__ == '__main__':
    main()

