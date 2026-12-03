
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import time

import numpy as np

from mytorch import Dataloader, DrivingLogDataset, Tensor, split_driving_log
from mytorch.loss import MSELoss
from mytorch.optim import Adam
from model.resnet import ResNet18Original


ROOT = Path(__file__).absolute().parent
FORMAT = "mytorch_driving_checkpoint_v1"
PREPROCESS = {"input": "RGB uint8 HWC", "crop_top": 60, "crop_bottom": 25,
              "color": "YUV", "normalization": "x / 127.5 - 1", "layout": "NCHW"}
RESUME_KEYS = ("data_root", "batch_size", "lr", "backend", "gemm_backend",
               "height", "width", "val_fraction", "gap", "seed", "no_augment",
               "overfit_samples", "max_train_steps", "max_val_steps", "patience",
               "turn_threshold")


def numpy_array(value):
    return value.get() if hasattr(value, "get") else np.asarray(value)


def sync(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


class RegressionMetrics:
    def __init__(self, turn_threshold=0.05):
        self.threshold = turn_threshold
        self.count = self.turn_count = 0
        self.squared = self.absolute = self.zero_squared = self.turn_absolute = 0.0

    def update(self, prediction, target):
        prediction, target = np.asarray(prediction), np.asarray(target)
        if prediction.shape != target.shape or target.ndim != 2 or target.shape[1] != 1:
            raise ValueError(f"Expected matching [N,1], got {prediction.shape}/{target.shape}")
        if not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise FloatingPointError("Nonfinite prediction or steering label")
        prediction, target = prediction.astype(np.float64), target.astype(np.float64)
        error = prediction - target
        turns = np.abs(target) > self.threshold
        self.count += target.size
        self.squared += float(np.square(error).sum())
        self.absolute += float(np.abs(error).sum())
        self.zero_squared += float(np.square(target).sum())
        self.turn_count += int(turns.sum())
        self.turn_absolute += float(np.abs(error[turns]).sum())

    def result(self):
        if not self.count:
            raise ValueError("No samples were processed")
        return dict(mse=self.squared / self.count, mae=self.absolute / self.count,
                    zero_mse=self.zero_squared / self.count,
                    turn_mae=self.turn_absolute / self.turn_count if self.turn_count else None,
                    turn_samples=self.turn_count, samples=self.count)


@contextmanager
def evaluation(model):
    """This framework has no global no_grad; disable parameter gradients temporarily."""
    training = model.training
    parameters = list(model.parameters())
    flags = [p.requires_grad for p in parameters]
    model.eval()
    for p in parameters:
        p.requires_grad = False
    try:
        yield
    finally:
        for p, flag in zip(parameters, flags):
            p.requires_grad = flag
        model.train() if training else model.eval()


def save_checkpoint(path, model, optimizer, metadata):
    """One atomically replaced NPZ: parameters, BN buffers, Adam moments and JSON."""
    payload = {"model/" + key: value for key, value in model.state_dict().items()}
    groups = optimizer.param_groups
    if len(groups) != 1:
        raise ValueError("Driving checkpoint expects one Adam parameter group")
    metadata = dict(metadata, format=FORMAT,
                    adam={key: value for key, value in groups[0].items() if key != "params"})
    payload["metadata"] = np.array(json.dumps(metadata, allow_nan=False))
    for name, param in model.named_parameters():
        state = optimizer.state[param]
        for key in ("v", "sum"):
            payload[f"adam/{name}/{key}"] = numpy_array(state[key].data)
        payload[f"adam/{name}/step"] = np.array(state["step"], dtype=np.int64)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(path)


def checkpoint_metadata(path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
    if metadata.get("format") != FORMAT:
        raise ValueError("Unsupported driving checkpoint format")
    return metadata


def load_checkpoint(path, model, optimizer=None):
    metadata = checkpoint_metadata(path)
    with np.load(path, allow_pickle=False) as archive:
        model.load_state_dict({k[6:]: archive[k] for k in archive.files if k.startswith("model/")})
        if optimizer is not None:
            optimizer.param_groups[0].update(metadata["adam"])
            for name, param in model.named_parameters():
                state = optimizer.state[param]
                for key in ("v", "sum"):
                    data = archive[f"adam/{name}/{key}"]
                    if data.shape != param.data.shape:
                        raise ValueError(f"Adam shape mismatch: {name}/{key}")
                    state[key].data = param.xp.asarray(data).copy()
                state["step"] = int(archive[f"adam/{name}/step"].item())
    return metadata


def verify_reload(path, model, images):
    with evaluation(model):
        reference = numpy_array(model(images).data).copy()
    load_checkpoint(path, model)
    with evaluation(model):
        restored = numpy_array(model(images).data)
    np.testing.assert_allclose(restored, reference, rtol=1e-5, atol=1e-6)
    return float(np.max(np.abs(restored - reference)))


def train_epoch(model, optimizer, loader, xp, args):
    model.train()
    metrics = RegressionMetrics(args.turn_threshold)
    criterion = MSELoss()
    parameters = list(model.named_parameters())
    sync(xp)
    start = time.perf_counter()
    steps = 0
    for images, labels in islice(loader, args.max_train_steps or None):
        if xp is not np:
            images, labels = images.cuda(), labels.cuda()
        optimizer.zero_grad()
        prediction = model(images)
        # Check shape BEFORE MSE, to prevent accidental [N,1] vs [N] broadcasting.
        metrics.update(numpy_array(prediction.data), numpy_array(labels.data))
        loss = criterion(prediction, labels)
        if not math.isfinite(float(loss.data)):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        finite = []
        for name, param in parameters:
            if param.grad is None:
                raise RuntimeError(f"Missing gradient: {name}")
            finite.append(xp.all(xp.isfinite(param.grad)))
        if not bool(xp.all(xp.stack(finite))):
            raise FloatingPointError("Nonfinite parameter gradients; checkpoint not saved")
        optimizer.step()
        steps += 1
        if steps == 1 or steps % args.log_every == 0:
            print(f"  step {steps}/{min(len(loader), args.max_train_steps or len(loader))}"
                  f" loss={float(loss.data):.6f}", flush=True)
        del loss, prediction, images, labels
    sync(xp)
    seconds = time.perf_counter() - start
    result = metrics.result()
    result.update(steps=steps, seconds=seconds, samples_per_sec=result["samples"] / seconds)
    return result


def validate(model, loader, xp, args):
    metrics = RegressionMetrics(args.turn_threshold)
    rows = []
    sync(xp)
    start = time.perf_counter()
    with evaluation(model):
        for images, labels in islice(loader, args.max_val_steps or None):
            if xp is not np:
                images = images.cuda()
            prediction = numpy_array(model(images).data)
            target = labels.data
            metrics.update(prediction, target)
            offset = len(rows)
            for i, (pred, truth) in enumerate(zip(prediction[:, 0], target[:, 0])):
                rows.append(dict(csv_row_index=loader.dataset.indices[offset+i],
                                 target=float(truth), prediction=float(pred),
                                 abs_error=float(abs(float(pred)-float(truth)))))
    sync(xp)
    result = metrics.result()
    result["seconds"] = time.perf_counter() - start
    return result, rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--output", help="New empty output directory (default: timestamped)")
    parser.add_argument("--resume", help="Resume last.npz; restores saved training settings and Adam")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--backend", choices=("cupy", "cuda"), default="cupy")
    parser.add_argument("--gemm-backend", choices=("cupy", "naive", "tiled16", "shared16", "tiled32", "shared32"), default="cupy")
    for name, default in (("epochs", 20), ("batch-size", 8), ("height", 66), ("width", 200),
                          ("gap", 20), ("seed", 2026), ("patience", 0), ("log-every", 25),
                          ("max-train-steps", 0), ("max-val-steps", 0), ("overfit-samples", 0)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--turn-threshold", type=float, default=0.05)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--check-data-only", action="store_true")
    args = parser.parse_args(argv)
    if args.resume:
        if Path(args.resume).name != "last.npz":
            parser.error("Resume from last.npz; best.npz is for evaluation/inference")
        metadata = checkpoint_metadata(args.resume)
        for key in RESUME_KEYS:
            setattr(args, key, metadata["config"][key])
        if args.output and Path(args.output).absolute() != Path(args.resume).absolute().parent:
            parser.error("Resume writes into the checkpoint directory")
        args.output = str(Path(args.resume).absolute().parent)
    for key in ("epochs", "batch_size", "height", "width", "log_every"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    for key in ("gap", "seed", "patience", "max_train_steps", "max_val_steps", "overfit_samples"):
        if getattr(args, key) < 0:
            parser.error(f"{key} must be nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be positive and finite")
    if not 0 < args.val_fraction < 1:
        parser.error("val-fraction must be between 0 and 1")
    if not math.isfinite(args.turn_threshold) or args.turn_threshold < 0:
        parser.error("turn-threshold must be finite and nonnegative")
    if args.device == "cpu" and (args.backend != "cupy" or args.gemm_backend != "cupy"):
        parser.error("CPU requires backend=cupy and gemm-backend=cupy (NumPy fallback)")
    return args


def main(argv=None):
    args = parse_args(argv)
    train, val = split_driving_log(args.data_root, val_fraction=args.val_fraction, gap=args.gap,
                                  height=args.height, width=args.width, seed=args.seed,
                                  augment=not args.no_augment)
    if args.overfit_samples:
        if args.overfit_samples > len(train):
            raise ValueError("overfit-samples exceeds the training partition")
        train = DrivingLogDataset(args.data_root, indices=train.indices[:args.overfit_samples],
                                  height=args.height, width=args.width, augment=False, seed=args.seed)
    train_loader = Dataloader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = Dataloader(val, batch_size=args.batch_size, shuffle=False)
    probe, _ = next(iter(val_loader))
    csv_hash = hashlib.sha256(train.csv_path.read_bytes()).hexdigest()
    print(f"Data: train={len(train)}, validation={len(val)}, gap={args.gap}; "
          f"input=[N,3,{args.height},{args.width}], target=[N,1]", flush=True)
    if args.check_data_only:
        for name, dataset in (("train", train), ("validation", val)):
            labels = np.array([row["steering"] for row in dataset.records])
            print(f"  {name}: turns={int((np.abs(labels)>args.turn_threshold).sum())}, "
                  f"zero-MSE={np.mean(labels**2):.6f}")
        print("Data check passed (paths and first validation batch; no training started).")
        return
    xp = np
    if args.device == "cuda":
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA GPU available; select --device cpu explicitly")
        xp = cp
        print("GPU:", cp.cuda.runtime.getDeviceProperties(0)["name"], flush=True)
    np.random.seed(args.seed)
    if xp is not np:
        xp.random.seed(args.seed)
    model = ResNet18Original(num_classes=1, backend=args.backend, gemm_backend=args.gemm_backend)
    if xp is not np:
        model.cuda()
        probe = probe.cuda()
    optimizer = Adam(model.parameters(), lr=args.lr)
    output = Path(args.output) if args.output else ROOT / "output" / "driving" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = output.absolute()
    history, start_epoch, best, bad_epochs = [], 1, None, 0
    if args.resume:
        metadata = checkpoint_metadata(args.resume)
        if metadata["csv_sha256"] != csv_hash:
            raise ValueError("CSV changed since checkpoint; refusing incompatible resume")
        load_checkpoint(args.resume, model, optimizer)
        history, best, bad_epochs = metadata["history"], metadata["best_mse"], metadata["bad_epochs"]
        start_epoch = metadata["epoch"] + 1
        print(f"Resumed epoch {start_epoch}; restored saved configuration and Adam moments.")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output is not empty: {output}; use a new directory or --resume")
        output.mkdir(parents=True, exist_ok=True)
    if start_epoch > args.epochs:
        raise ValueError("--epochs is the TOTAL target; it must exceed the resumed epoch")
    config = {key: value for key, value in vars(args).items()}
    config["data_root"], config["output"] = str(Path(args.data_root).absolute()), str(output)
    write_json(output / "config.json", dict(config, architecture="ResNet18Original", num_classes=1,
                                            preprocess=PREPROCESS, csv_sha256=csv_hash))
    write_json(output / "split.json", dict(train_indices=train.indices, val_indices=val.indices,
                                           gap=args.gap, csv_sha256=csv_hash))
    print(f"Output: {output}", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        # No stochastic model layers: per-epoch seeds make epoch-boundary resume reproducible.
        np.random.seed((args.seed + epoch) % (2**32))
        if xp is not np:
            xp.random.seed((args.seed + epoch) % (2**32))
        train.set_epoch(epoch)
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        training = train_epoch(model, optimizer, train_loader, xp, args)
        validation, predictions = validate(model, val_loader, xp, args)
        full = training["samples"] == len(train) and validation["samples"] == len(val)
        row = dict(epoch=epoch, full_epoch=full, overfit_run=bool(args.overfit_samples))
        row.update({"train_"+k: v for k, v in training.items()})
        row.update({"val_"+k: v for k, v in validation.items()})
        history.append(row)
        improved = best is None or validation["mse"] < best
        best, bad_epochs = (validation["mse"], 0) if improved else (best, bad_epochs+1)
        metadata = dict(epoch=epoch, config=config, csv_sha256=csv_hash, best_mse=best,
                        bad_epochs=bad_epochs, history=history, architecture="ResNet18Original",
                        num_classes=1, preprocess=PREPROCESS)
        if improved:
            save_checkpoint(output / "best.npz", model, optimizer, metadata)
            error = verify_reload(output / "best.npz", model, probe)
            write_csv(output / "best_predictions.csv", predictions)
            print(f"  Best checkpoint reloaded: max prediction error={error:.3e}", flush=True)
        save_checkpoint(output / "last.npz", model, optimizer, metadata)
        write_csv(output / "history.csv", history)
        print(f"  train MSE={training['mse']:.6f}; val MSE={validation['mse']:.6f}, "
              f"MAE={validation['mae']:.6f}, zero-MSE={validation['zero_mse']:.6f}; "
              f"train={training['seconds']:.2f}s, {training['samples_per_sec']:.1f} samples/s; "
              f"full_epoch={full}", flush=True)
        if args.patience and bad_epochs >= args.patience:
            print(f"Early stopping after {bad_epochs} epochs without validation improvement.")
            break
    print(f"Done. Best validation MSE={best:.6f}; checkpoint: {output / 'best.npz'}")


if __name__ == "__main__":
    main()
