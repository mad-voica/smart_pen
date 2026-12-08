"""Train and/or evaluate a compact, causal pen trajectory regressor."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'dataset'
MODELS = ROOT / 'models_exp8'
WINDOW, FEATURES, HOP, HZ = 64, 10, 5, 100
DILATIONS = (1, 2, 4, 8)
CONTEXT = 2 * sum(DILATIONS)
TRAJECTORY_WEIGHT = 0.025
LOOKAHEAD = 0

def load_split(split, accelerometer=1):
    # only load trusted pickle files. Channel order is an explicit assumption.
    with open(DATA / f'all_x_dat_{split}_imu.pkl', 'rb') as f:
        signals = pickle.load(f)
    with open(DATA / f'all_y_dat_{split}.pkl', 'rb') as f:
        paths = pickle.load(f)
    if len(signals) != len(paths):
        raise ValueError('Input/target sample counts differ')
    indices = list(range(3*(accelerometer-1), 3*accelerometer)) + list(range(6, 13))
    result = []
    for i, (s, p) in enumerate(zip(signals, paths)):
        s, p = np.asarray(s, np.float32), np.asarray(p, np.float32)
        if s.ndim != 2 or s.shape[1] != 13 or p.ndim != 2 or p.shape[1] != 2:
            raise ValueError(f'Sample {i}: unexpected shapes {s.shape}, {p.shape}')
        if len(s) < 2 or len(p) < 2 or not np.isfinite(s).all() or not np.isfinite(p).all():
            raise ValueError(f'Sample {i}: invalid or nonfinite data')
        # Approximate alignment: the released target has been resampled to 100 points.
        # Assumes matching recording start/end; not a verified timestamp alignment.
        aligned = np.stack([np.interp(np.linspace(0, 1, len(s)), np.linspace(0, 1, len(p)), p[:, j]) for j in range(2)], axis=1).astype(np.float32)
        delta = np.diff(aligned, axis=0, prepend=aligned[:1])
        result.append((s[:, indices], delta))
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


def evaluate(records, norm, predict, name, plot=True):
    import matplotlib.pyplot as plt
    errors, endpoints, step_errors = [], [], []
    fig, axes = plt.subplots(2, 3, figsize=(11,7)) if plot else (None, [])
    for i, (s,d) in enumerate(records):
        x, _, _ = windows([(s,d)], norm)
        pred = predict(x).reshape(-1,2)[:len(d)] * norm['output_scale']
        # save predictions from the first sample
        if i == 0:
            pen_down = np.ones(len(pred))
            data = np.column_stack((pred, pen_down))

            np.savetxt(
                ROOT / 'pen_data.csv',
                data,
                delimiter=',',
                header='dx,dy,pen_down',
                comments=''
            )
        # Ground truth is relative to the start of each isolated recording.
        true_path = np.cumsum(d, axis=0); path = np.cumsum(pred, axis=0)
        errors.append(np.sum((path-true_path)**2,axis=1)); endpoints.append(np.linalg.norm(path[-1]-true_path[-1])); step_errors.append(np.sum((pred-d)**2,axis=1))
        if plot and i < 6:
            ax = axes.flat[i]; ax.plot(*true_path.T,label='Ground truth'); ax.plot(*path.T,label='Prediction'); ax.set_aspect('equal'); ax.set_title(f'Sample {i+1}'); ax.legend(fontsize=7)
    print(f'{name}: position RMSE={np.sqrt(np.mean(np.concatenate(errors))):.6g}; displacement RMSE={np.sqrt(np.mean(np.concatenate(step_errors))):.6g}; mean endpoint error={np.mean(endpoints):.6g} (dataset coordinate units)')
    if plot:
        fig.tight_layout(); fig.savefig(MODELS / f'{name}_trajectories.png', dpi=150); plt.close(fig)

@keras.utils.register_keras_serializable(package="SmartPen")
def trajectory_loss(y_true, y_pred):

    displacement_loss = keras.losses.huber(
        y_true, y_pred
    )

    true_path = tf.cumsum(y_true, axis=1)
    pred_path = tf.cumsum(y_pred, axis=1)

    position_loss = keras.losses.huber(
        true_path, pred_path
    )

    return (
        displacement_loss
        + TRAJECTORY_WEIGHT * position_loss
    )

def main():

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
        norm['accelerometer'] = np.array(args.accelerometer)

        np.savez(
            MODELS / 'normalization.npz',
            **norm
        )

        # Train on complete character trajectories.
        x, y, w = full_sequences(train, norm)
        vx, vy, vw = full_sequences(val, norm)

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
                keras.callbacks.EarlyStopping(
                    patience=12,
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

    evaluate(
        val,
        norm,
        lambda x: model(x, training=False).numpy(),
        'fp32'
    )


if __name__ == '__main__':
    main()

