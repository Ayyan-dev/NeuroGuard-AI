
"""NeuroGuard: exploratory pretrained 2.5D MRI ViT (TRAIN/VALIDATION only).

Install: python -m pip install timm nibabel pillow

Run:
python -u scripts/vit/train_neuroguard_mri_vit_pretrained_v2.py --audit
python -u scripts/vit/train_neuroguard_mri_vit_pretrained_v2.py --train
python -u scripts/vit/train_neuroguard_mri_vit_pretrained_v2.py --train --resume

Uses the existing mri_vit/patient_mri_manifest.csv.
Does not modify deployed models or evaluate TEST MRI images.
"""

import argparse
import json
import random
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    ROOT
    / "data/processed/mri_vit/patient_mri_manifest.csv"
)

OUT = (
    ROOT
    / "data/processed/mri_vit_pretrained_v2"
)

CACHE = OUT / "slice_cache"

NAMES = ["CN", "MCI", "AD"]

TO_INDEX = {
    name: i
    for i, name in enumerate(NAMES)
}

MODEL_NAME = (
    "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
)

SIZE = 224
SEED = 42

MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def read_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(
            f"Missing manifest: {MANIFEST}\n"
            "Run the original ViT manifest creation first."
        )

    df = pd.read_csv(
        MANIFEST,
        dtype=str,
    )

    needed = {
        "PTID",
        "DIAGNOSIS",
        "SPLIT",
        "MRI_PATH",
    }

    if not needed.issubset(df.columns):
        raise ValueError(
            f"Manifest missing: "
            f"{sorted(needed - set(df.columns))}"
        )

    for col in [
        "PTID",
        "DIAGNOSIS",
        "SPLIT",
        "MRI_PATH",
    ]:
        df[col] = df[col].str.strip()

    df["DIAGNOSIS"] = (
        df["DIAGNOSIS"].str.upper()
    )

    df["SPLIT"] = (
        df["SPLIT"].str.upper()
    )

    if len(df) != 384 or df.PTID.nunique() != 384:
        raise ValueError(
            f"Expected 384 unique patients; "
            f"found {len(df)} rows / "
            f"{df.PTID.nunique()} IDs"
        )

    expected_splits = {
        "TRAIN": 268,
        "VALIDATION": 58,
        "TEST": 58,
    }

    actual_splits = (
        df.SPLIT.value_counts().to_dict()
    )

    if actual_splits != expected_splits:
        raise ValueError(
            f"Unexpected split counts: {actual_splits}"
        )

    # TEST is excluded from development records.
    dev = df[
        df.SPLIT.isin(["TRAIN", "VALIDATION"])
    ].copy()

    if not dev.DIAGNOSIS.isin(NAMES).all():
        raise ValueError(
            "Unknown diagnosis in TRAIN or VALIDATION"
        )

    if dev.MRI_PATH.duplicated().any():
        raise ValueError(
            "Same MRI file assigned to "
            "multiple development patients"
        )

    missing = [
        str(p)
        for p in dev.MRI_PATH
        if not Path(p).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} missing MRIs. "
            f"Example: {missing[0]}"
        )

    if any(
        "_roi" in Path(p).name.lower()
        for p in dev.MRI_PATH
    ):
        raise ValueError(
            "Manifest includes cropped ROI files. "
            "This script requires full MRI volumes."
        )

    print(
        "Project:",
        ROOT,
        flush=True,
    )

    print(
        "DEV counts:",
        dev.SPLIT.value_counts().to_dict(),
        flush=True,
    )

    print(
        "Class counts:\n",
        pd.crosstab(
            dev.SPLIT,
            dev.DIAGNOSIS,
        ),
        flush=True,
    )

    if "MRI_SOURCE" in dev.columns:
        print(
            "MRI source types:",
            dev.MRI_SOURCE.value_counts().to_dict(),
            flush=True,
        )

        if dev.MRI_SOURCE.nunique() > 1:
            print(
                "WARNING: Mixed registered/raw MRI "
                "sources. Inspect acquisition consistency.",
                flush=True,
            )

    print(
        "TEST images are not opened or evaluated.",
        flush=True,
    )

    return dev


def prepare_slice_image(path):
    """Make three coronal MRI slices into a 3-channel image."""

    volume = nib.as_closest_canonical(
        nib.load(str(path))
    )

    data = np.asarray(
        volume.dataobj,
        dtype=np.float32,
    ).squeeze()

    if data.ndim != 3 or min(data.shape) < 30:
        raise ValueError(
            f"Unexpected MRI shape: "
            f"{data.shape} in {path}"
        )

    good = data[
        np.isfinite(data) & (data != 0)
    ]

    if good.size < 1000:
        good = data[
            np.isfinite(data)
        ]

    if good.size < 1000:
        raise ValueError(
            f"No usable MRI intensities: {path}"
        )

    low, high = np.percentile(
        good,
        [1, 99],
    )

    if high - low < 1e-6:
        raise ValueError(
            f"Near-constant MRI intensities: {path}"
        )

    # Axis 1 is anterior-posterior in canonical RAS.
    y_max = data.shape[1] - 1

    channels = []

    for fraction in (0.40, 0.50, 0.60):
        sl = data[
            :,
            round(y_max * fraction),
            :
        ].T

        sl = np.flipud(
            np.clip(
                (sl - low) / (high - low),
                0,
                1,
            )
        )

        image = Image.fromarray(
            (sl * 255).astype(np.uint8)
        )

        image = image.resize(
            (SIZE, SIZE),
            Image.Resampling.BILINEAR,
        )

        channels.append(
            np.asarray(
                image,
                dtype=np.uint8,
            )
        )

    return np.stack(
        channels,
        axis=0,
    )


class MRIData(Dataset):
    def __init__(self, frame, train=False):
        self.records = frame[
            ["PTID", "MRI_PATH", "DIAGNOSIS"]
        ].to_dict("records")

        self.train = train

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]

        path = CACHE / f"{r['PTID']}.npy"

        if path.is_file():
            x = np.load(
                path,
                allow_pickle=False,
            )
        else:
            x = prepare_slice_image(
                r["MRI_PATH"]
            )

            CACHE.mkdir(
                parents=True,
                exist_ok=True,
            )

            np.save(
                path,
                x,
                allow_pickle=False,
            )

        if x.shape != (3, SIZE, SIZE):
            raise ValueError(
                f"Invalid cache shape {x.shape} "
                f"for {r['PTID']}"
            )

        x = (
            torch.from_numpy(x.copy()).float()
            / 255.0
        )

        if self.train:
            x = (
                x * random.uniform(0.93, 1.07)
                + random.uniform(-0.03, 0.03)
            ).clamp(0, 1)

            if random.random() < 0.25:
                x = (
                    x + 0.01 * torch.randn_like(x)
                ).clamp(0, 1)

        x = (x - MEAN) / STD

        return (
            x,
            TO_INDEX[r["DIAGNOSIS"]],
            r["PTID"],
        )


def score(true, pred):
    return {
        "accuracy": float(
            accuracy_score(true, pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(true, pred)
        ),

        "macro_f1": float(
            f1_score(
                true,
                pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


def validate(model, loader, device):
    model.eval()

    true = []
    predicted = []
    rows = []

    with torch.no_grad():
        for images, targets, ptids in loader:
            images = images.to(device)

            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(images)

            probs = torch.softmax(
                logits.float(),
                1,
            ).cpu().numpy()

            pred = probs.argmax(1)

            true.extend(
                targets.tolist()
            )

            predicted.extend(
                pred.tolist()
            )

            for j, ptid in enumerate(ptids):
                rows.append(
                    {
                        "PTID": ptid,
                        "TRUE": NAMES[int(targets[j])],
                        "PREDICTION": NAMES[int(pred[j])],
                        "P_CN": float(probs[j, 0]),
                        "P_MCI": float(probs[j, 1]),
                        "P_AD": float(probs[j, 2]),
                    }
                )

    metrics = score(
        true,
        predicted,
    )

    matrix = confusion_matrix(
        true,
        predicted,
        labels=[0, 1, 2],
    )

    return (
        metrics,
        pd.DataFrame(rows),
        matrix,
    )


def train(args, dev):
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "Install timm: python -m pip install timm"
        ) from exc

    seed_all()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    CACHE.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df = dev[
        dev.SPLIT == "TRAIN"
    ].reset_index(drop=True)

    val_df = dev[
        dev.SPLIT == "VALIDATION"
    ].reset_index(drop=True)

    print(
        "Creating 2.5D MRI cache, "
        "TRAIN+VALIDATION only...",
        flush=True,
    )

    for i, row in enumerate(
        dev.itertuples(index=False),
        1,
    ):
        cache_file = (
            CACHE / f"{row.PTID}.npy"
        )

        if not cache_file.is_file():
            np.save(
                cache_file,
                prepare_slice_image(row.MRI_PATH),
                allow_pickle=False,
            )

        if (
            i == 1
            or i % 25 == 0
            or i == len(dev)
        ):
            print(
                f"Cached {i}/{len(dev)}",
                flush=True,
            )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
        flush=True,
    )

    print(
        "Loading pretrained ViT "
        "(first run requires internet)...",
        flush=True,
    )

    try:
        model = timm.create_model(
            MODEL_NAME,
            pretrained=True,
            num_classes=3,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load pretrained ViT. "
            "Check internet and run: "
            "python -m pip install -U timm"
        ) from exc

    model = model.to(device)

    counts = (
        train_df.DIAGNOSIS.value_counts()
    )

    weights = torch.tensor(
        [
            np.sqrt(
                len(train_df) / (3 * counts[x])
            )
            for x in NAMES
        ],
        dtype=torch.float32,
        device=device,
    )

    print(
        "Class weights:",
        dict(
            zip(
                NAMES,
                weights.cpu().tolist(),
            )
        ),
        flush=True,
    )

    loss_fn = nn.CrossEntropyLoss(
        weight=weights
    )

    head_params = list(
        model.get_classifier().parameters()
    )

    head_ids = {
        id(p)
        for p in head_params
    }

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p
                    for p in model.parameters()
                    if id(p) not in head_ids
                ],
                "lr": 1e-5,
            },
            {
                "params": head_params,
                "lr": 2e-4,
            },
        ],
        weight_decay=0.02,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    train_loader = DataLoader(
        MRIData(train_df, train=True),
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        MRIData(val_df),
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    best_path = (
        OUT / "best_validation_vit_tiny.pth"
    )

    last_path = (
        OUT / "last_checkpoint.pth"
    )

    history_path = (
        OUT / "training_history.csv"
    )

    start_epoch = 1
    best_f1 = -1.0
    patience_count = 0
    history = []

    if args.resume:
        if not last_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint to resume: {last_path}"
            )

        ckpt = torch.load(
            last_path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(
            ckpt["model"]
        )

        optimizer.load_state_dict(
            ckpt["optimizer"]
        )

        scaler.load_state_dict(
            ckpt["scaler"]
        )

        start_epoch = int(
            ckpt["epoch"]
        ) + 1

        best_f1 = float(
            ckpt["best_f1"]
        )

        patience_count = int(
            ckpt["patience_count"]
        )

        history = ckpt["history"]

        print(
            "Resuming from epoch",
            start_epoch,
            flush=True,
        )

    for epoch in range(
        start_epoch,
        args.epochs + 1,
    ):
        t0 = time.time()

        model.train()

        train_true = []
        train_pred = []
        losses = []

        for images, targets, _ in train_loader:
            images = images.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(images)

                loss = loss_fn(
                    logits,
                    targets,
                )

            scaler.scale(
                loss
            ).backward()

            scaler.unscale_(
                optimizer
            )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            scaler.step(
                optimizer
            )

            scaler.update()

            losses.append(
                float(loss.item())
            )

            train_true.extend(
                targets.cpu().tolist()
            )

            train_pred.extend(
                logits.detach()
                .argmax(1)
                .cpu()
                .tolist()
            )

        val_metrics, val_preds, matrix = validate(
            model,
            val_loader,
            device,
        )

        train_metrics = score(
            train_true,
            train_pred,
        )

        record = {
            "epoch": epoch,
            "train_loss": np.mean(losses),
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "seconds": round(time.time() - t0, 1),
        }

        history.append(record)

        pd.DataFrame(
            history
        ).to_csv(
            history_path,
            index=False,
        )

        print(
            f"EPOCH {epoch:02d} | "
            f"train acc={record['train_accuracy']:.3f} "
            f"F1={record['train_macro_f1']:.3f} | "
            f"VAL acc={record['val_accuracy']:.3f} "
            f"balanced={record['val_balanced_accuracy']:.3f} "
            f"F1={record['val_macro_f1']:.3f} | "
            f"{record['seconds']}s",
            flush=True,
        )

        print(
            "Validation predicted counts:",
            val_preds.PREDICTION.value_counts().to_dict(),
            flush=True,
        )

        if val_metrics["macro_f1"] > best_f1 + 1e-5:
            best_f1 = val_metrics["macro_f1"]
            patience_count = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "architecture": MODEL_NAME,
                    "epoch": epoch,
                    "classes": NAMES,
                    "validation_metrics": val_metrics,
                    "input": (
                        "three coronal slices at "
                        "40%, 50%, 60% in canonical RAS"
                    ),
                    "test_evaluated": False,
                },
                best_path,
            )

            val_preds.to_csv(
                OUT / "best_validation_predictions.csv",
                index=False,
            )

            pd.DataFrame(
                matrix,
                index=NAMES,
                columns=NAMES,
            ).to_csv(
                OUT / "best_validation_confusion_matrix.csv"
            )

            print(
                "NEW BEST validation checkpoint saved",
                flush=True,
            )

        else:
            patience_count += 1

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "patience_count": patience_count,
                "history": history,
            },
            last_path,
        )

        if patience_count >= args.patience:
            print(
                f"EARLY STOP after "
                f"{patience_count} non-improving epochs",
                flush=True,
            )
            break

    print(
        "Finished. Best VALIDATION macro F1:",
        round(best_f1, 4),
        flush=True,
    )

    print(
        "Results:",
        OUT,
        flush=True,
    )

    print(
        "TEST not evaluated. "
        "Do not deploy without further evaluation.",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--audit",
        action="store_true",
    )

    p.add_argument(
        "--train",
        action="store_true",
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    p.add_argument(
        "--batch",
        type=int,
        default=2,
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=25,
    )

    p.add_argument(
        "--patience",
        type=int,
        default=7,
    )

    args = p.parse_args()

    if not (args.audit or args.train):
        p.error(
            "Specify --audit or --train"
        )

    if (
        args.batch < 1
        or args.epochs < 1
        or args.patience < 1
    ):
        p.error(
            "batch, epochs and patience must be positive"
        )

    dev = read_manifest()

    if args.train:
        train(args, dev)


if __name__ == "__main__":
    main()
