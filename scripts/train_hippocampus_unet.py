import os
import numpy as np
import torch

from torch.optim import Adam
from torch.utils.data import DataLoader
from monai.losses import DiceCELoss

from msd_hippocampus_dataset import MSDHippocampusDataset
from hippocampus_unet3d import HippocampusUNet3D


# =========================================================
# PATHS
# =========================================================

TRAIN_CSV = os.path.join(
    "data",
    "processed",
    "msd_hippocampus_train.csv"
)

VAL_CSV = os.path.join(
    "data",
    "processed",
    "msd_hippocampus_val.csv"
)

MODEL_DIR = "models"

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_hippocampus_unet3d.pth"
)


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nHIPPOCAMPUS 3D U-NET FULL TRAINING")
print("=" * 76)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# =========================================================
# DATASETS
# =========================================================

print("\nLoading datasets...")

train_dataset = MSDHippocampusDataset(
    TRAIN_CSV,
    training=False
)

val_dataset = MSDHippocampusDataset(
    VAL_CSV,
    training=False
)

print(
    "\nTraining cases:",
    len(train_dataset)
)

print(
    "Validation cases:",
    len(val_dataset)
)


# =========================================================
# DATALOADERS
# =========================================================

BATCH_SIZE = 1

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# =========================================================
# MODEL
# =========================================================

model = HippocampusUNet3D(
    in_channels=1,
    out_channels=3
).to(device)

print(
    "\nModel parameters:",
    sum(
        p.numel()
        for p in model.parameters()
    )
)


# =========================================================
# LOSS
# =========================================================

criterion = DiceCELoss(
    include_background=False,
    to_onehot_y=True,
    softmax=True,
    lambda_dice=1.0,
    lambda_ce=1.0
)


# =========================================================
# OPTIMIZER
# =========================================================

optimizer = Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5
)


# =========================================================
# MIXED PRECISION
# =========================================================

use_amp = torch.cuda.is_available()

if use_amp:

    scaler = torch.amp.GradScaler(
        "cuda"
    )

else:

    scaler = None


print(
    "Mixed precision:",
    use_amp
)


# =========================================================
# DICE FUNCTION
# =========================================================

def dice_score_per_class(
    prediction,
    target,
    class_id
):

    pred_mask = (
        prediction
        ==
        class_id
    )

    target_mask = (
        target
        ==
        class_id
    )


    intersection = (
        pred_mask
        &
        target_mask
    ).sum().float()


    denominator = (
        pred_mask.sum().float()
        +
        target_mask.sum().float()
    )


    if denominator.item() == 0:

        return torch.tensor(
            1.0,
            device=prediction.device
        )


    return (
        2.0
        *
        intersection
        /
        denominator
    )


# =========================================================
# SETTINGS
# =========================================================

EPOCHS = 30

PATIENCE = 6

best_val_mean_dice = 0.0

best_val_anterior = 0.0

best_val_posterior = 0.0

epochs_without_improvement = 0


# =========================================================
# TRAINING LOOP
# =========================================================

for epoch in range(EPOCHS):

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
    )

    print(
        "-" * 76
    )


    # =====================================================
    # TRAIN
    # =====================================================

    model.train()

    train_loss = 0.0

    train_anterior_total = 0.0
    train_posterior_total = 0.0


    for batch_index, batch in enumerate(
        train_loader
    ):

        images = batch[
            "image"
        ].to(
            device,
            non_blocking=True
        )

        labels = batch[
            "label"
        ].to(
            device,
            non_blocking=True
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        with torch.amp.autocast(
            device_type="cuda",
            enabled=use_amp
        ):

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )


        if use_amp:

            scaler.scale(
                loss
            ).backward()

            scaler.step(
                optimizer
            )

            scaler.update()

        else:

            loss.backward()

            optimizer.step()


        train_loss += (
            loss.item()
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )

        labels_for_dice = labels.squeeze(
            1
        )


        dice_anterior = dice_score_per_class(
            predictions,
            labels_for_dice,
            1
        )

        dice_posterior = dice_score_per_class(
            predictions,
            labels_for_dice,
            2
        )


        train_anterior_total += float(
            dice_anterior.item()
        )

        train_posterior_total += float(
            dice_posterior.item()
        )


        if (
            batch_index + 1
        ) % 25 == 0:

            print(
                f"Batch "
                f"{batch_index + 1}/"
                f"{len(train_loader)}"
                f" | Loss: "
                f"{loss.item():.4f}"
            )


    # =====================================================
    # TRAIN METRICS
    # =========================================================

    avg_train_loss = (
        train_loss
        /
        len(train_loader)
    )


    train_anterior = (
        train_anterior_total
        /
        len(train_loader)
    )


    train_posterior = (
        train_posterior_total
        /
        len(train_loader)
    )


    train_mean_dice = (
        train_anterior
        +
        train_posterior
    ) / 2.0


    # =====================================================
    # VALIDATION
    # =========================================================

    model.eval()

    val_loss = 0.0

    val_anterior_total = 0.0
    val_posterior_total = 0.0


    with torch.no_grad():

        for batch_index, batch in enumerate(
            val_loader
        ):

            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True
            )

            labels = batch[
                "label"
            ].to(
                device,
                non_blocking=True
            )


            with torch.amp.autocast(
                device_type="cuda",
                enabled=use_amp
            ):

                outputs = model(
                    images
                )

                loss = criterion(
                    outputs,
                    labels
                )


            val_loss += (
                loss.item()
            )


            predictions = torch.argmax(
                outputs,
                dim=1
            )


            labels_for_dice = labels.squeeze(
                1
            )


            dice_anterior = dice_score_per_class(
                predictions,
                labels_for_dice,
                1
            )

            dice_posterior = dice_score_per_class(
                predictions,
                labels_for_dice,
                2
            )


            val_anterior_total += float(
                dice_anterior.item()
            )

            val_posterior_total += float(
                dice_posterior.item()
            )


            if (
                batch_index + 1
            ) % 25 == 0:

                print(
                    f"Validation "
                    f"{batch_index + 1}/"
                    f"{len(val_loader)}"
                )


    # =====================================================
    # VALIDATION METRICS
    # =========================================================

    avg_val_loss = (
        val_loss
        /
        len(val_loader)
    )


    val_anterior = (
        val_anterior_total
        /
        len(val_loader)
    )


    val_posterior = (
        val_posterior_total
        /
        len(val_loader)
    )


    val_mean_dice = (
        val_anterior
        +
        val_posterior
    ) / 2.0


    # =====================================================
    # RESULTS
    # =========================================================

    print("\nRESULTS")
    print("=" * 76)


    print(
        f"Train Loss: "
        f"{avg_train_loss:.4f}"
    )

    print(
        f"Train Anterior Dice: "
        f"{train_anterior:.4f}"
    )

    print(
        f"Train Posterior Dice: "
        f"{train_posterior:.4f}"
    )

    print(
        f"Train Mean Dice: "
        f"{train_mean_dice:.4f}"
    )


    print()


    print(
        f"Validation Loss: "
        f"{avg_val_loss:.4f}"
    )

    print(
        f"Validation Anterior Dice: "
        f"{val_anterior:.4f}"
    )

    print(
        f"Validation Posterior Dice: "
        f"{val_posterior:.4f}"
    )

    print(
        f"Validation Mean Dice: "
        f"{val_mean_dice:.4f}"
    )


    # =====================================================
    # SAVE BEST MODEL
    # =========================================================

    if val_mean_dice > best_val_mean_dice:

        best_val_mean_dice = (
            val_mean_dice
        )

        best_val_anterior = (
            val_anterior
        )

        best_val_posterior = (
            val_posterior
        )


        torch.save(
            model.state_dict(),
            MODEL_PATH
        )


        epochs_without_improvement = 0


        print(
            "\n✅ New best hippocampus U-Net saved!"
        )


    else:

        epochs_without_improvement += 1


        print(
            "\nNo validation Dice improvement."
        )


        print(
            "Early stopping counter:",
            f"{epochs_without_improvement}/"
            f"{PATIENCE}"
        )


    # =====================================================
    # EARLY STOPPING
    # =========================================================

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            "\nEarly stopping activated."
        )

        break


# =========================================================
# FINISHED
# =========================================================

print(
    "\n" + "=" * 76
)

print(
    "HIPPOCAMPUS 3D U-NET TRAINING COMPLETE"
)

print(
    "=" * 76
)


print(
    "Best Validation Anterior Dice:",
    f"{best_val_anterior:.4f}"
)

print(
    "Best Validation Posterior Dice:",
    f"{best_val_posterior:.4f}"
)

print(
    "Best Validation Mean Dice:",
    f"{best_val_mean_dice:.4f}"
)


print(
    "Best model:",
    MODEL_PATH
)