from pathlib import Path
import sys
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from monai.transforms import (
    Compose,
    LoadImage,
    EnsureChannelFirst,
    Lambda,
    Orientation,
    Spacing,
    ScaleIntensityRangePercentiles,
    CropForeground,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best_mri_resnet3d_v3.pth"
OLD_MODEL_DIR = PROJECT_ROOT / "scripts" / "archive" / "old_mri_models"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "neuroguard_gradcam"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

if str(OLD_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_MODEL_DIR))

from mri_resnet3d import MRIResNet3D
from mri_monai_dataset_v3 import ResizeKeepAspectPad

CLASS_NAMES = ["CN", "MCI", "AD"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def heading(text):
    print()
    print("=" * 110)
    print(text)
    print("=" * 110)


def sanitize_patient_id(patient_id):
    return "".join(
        ch if (ch.isalnum() or ch in "_-") else "_"
        for ch in str(patient_id)
    )


def validate_mri_path(mri_path):
    path = Path(mri_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"MRI file does not exist:\n{path}")
    if not path.is_file():
        raise ValueError(f"MRI path is not a file:\n{path}")
    lower = path.name.lower()
    if not (lower.endswith(".nii") or lower.endswith(".nii.gz")):
        raise ValueError("MRI must be a NIfTI file ending in .nii or .nii.gz")
    return path


def create_preprocessing():
    return Compose([
        LoadImage(image_only=True),
        EnsureChannelFirst(),
        Lambda(lambda x: x[0:1] if (x.ndim == 4 and x.shape[0] > 1) else x),
        Orientation(axcodes="RAS"),
        Spacing(pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        ScaleIntensityRangePercentiles(
            lower=1,
            upper=99,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
        CropForeground(select_fn=lambda x: x > 0.05, margin=5),
        ResizeKeepAspectPad(target_size=(128, 128, 128)),
    ])


class GradCAM3D:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        if grad_output and grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        if logits.ndim != 2:
            raise RuntimeError(f"Unexpected classifier output shape: {tuple(logits.shape)}")
        score = logits[0, int(target_class)]
        score.backward()

        if self.activations is None:
            raise RuntimeError("Grad-CAM activations were not captured.")
        if self.gradients is None:
            raise RuntimeError("Grad-CAM gradients were not captured.")
        if self.activations.ndim != 5 or self.gradients.ndim != 5:
            raise RuntimeError("Grad-CAM expected 5D 3D-CNN activations/gradients.")

        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="trilinear",
            align_corners=False,
        )
        cam = cam[0, 0]

        cam_min = cam.min()
        cam_max = cam.max()
        denom = cam_max - cam_min
        if float(denom.item()) > 1e-8:
            cam = (cam - cam_min) / denom
        else:
            cam = torch.zeros_like(cam)

        return logits.detach(), cam.detach()

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def best_slice(cam, axis):
    if axis not in (0, 1, 2):
        raise ValueError("Axis must be 0, 1, or 2.")
    other_axes = tuple(i for i in range(3) if i != axis)
    scores = cam.sum(axis=other_axes)
    return int(np.argmax(scores))


def extract_slice(volume, axis, index):
    if axis == 0:
        image = volume[index, :, :]
    elif axis == 1:
        image = volume[:, index, :]
    elif axis == 2:
        image = volume[:, :, index]
    else:
        raise ValueError("Axis must be 0, 1 or 2.")
    return np.rot90(image)


def save_overlay(image, cam, axis, index, title, output_path):
    image_slice = extract_slice(image, axis, index)
    cam_slice = extract_slice(cam, axis, index)

    fig = plt.figure(figsize=(7, 7))
    plt.imshow(image_slice, cmap="gray")
    plt.imshow(cam_slice, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_gradcam(patient_id, mri_path, target_class=None):
    heading("NEUROGUARD AI - 3D GRAD-CAM")

    patient_id = sanitize_patient_id(patient_id)
    mri_path = validate_mri_path(mri_path)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint does not exist:\n{MODEL_PATH}")

    output_dir = OUTPUT_ROOT / patient_id
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Patient:", patient_id)
    print("MRI:", mri_path)
    print("Checkpoint:", MODEL_PATH)
    print("Device:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    heading("PREPROCESSING MRI")
    transform = create_preprocessing()
    image = transform(str(mri_path))
    image = torch.as_tensor(np.asarray(image), dtype=torch.float32)

    expected_shape = (1, 128, 128, 128)
    if tuple(image.shape) != expected_shape:
        raise ValueError(
            f"Unexpected preprocessed MRI shape: {tuple(image.shape)}. "
            f"Expected {expected_shape}."
        )

    print("Preprocessed shape:", tuple(image.shape))
    print("Intensity range:", float(image.min()), "to", float(image.max()))

    input_tensor = image.unsqueeze(0).to(DEVICE)

    heading("LOADING FROZEN 3D RESNET")
    model = MRIResNet3D(num_classes=3).to(DEVICE)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Model loaded successfully.")
    print("Target Grad-CAM layer:")
    print("model.layer4[1].conv2")
    target_layer = model.layer4[1].conv2

    heading("RUNNING MRI CLASSIFIER")
    with torch.no_grad():
        logits_initial = model(input_tensor)
        probabilities = torch.softmax(logits_initial, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(probabilities[predicted_index].item())

    print("Prediction:", predicted_class)
    print(f"Confidence: {confidence * 100:.2f}%")
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name}: {float(probabilities[i].item()) * 100:.2f}%")

    if target_class is None:
        target_index = predicted_index
    else:
        target_class = str(target_class).strip().upper()
        if target_class not in CLASS_NAMES:
            raise ValueError("Target class must be CN, MCI or AD.")
        target_index = CLASS_NAMES.index(target_class)

    target_name = CLASS_NAMES[target_index]
    print()
    print("Grad-CAM target class:", target_name)

    heading("GENERATING 3D GRAD-CAM")
    gradcam = GradCAM3D(model=model, target_layer=target_layer)
    try:
        logits, cam_tensor = gradcam.generate(
            input_tensor=input_tensor,
            target_class=target_index,
        )
    finally:
        gradcam.close()

    cam = cam_tensor.cpu().numpy().astype(np.float32)
    image_np = image[0].cpu().numpy().astype(np.float32)

    print("Grad-CAM shape:", cam.shape)
    print("Grad-CAM minimum:", float(cam.min()))
    print("Grad-CAM maximum:", float(cam.max()))
    print("Grad-CAM mean:", float(cam.mean()))

    if float(cam.max()) <= 0.0:
        print()
        print("WARNING:")
        print("Grad-CAM contains no positive activation for this target class.")

    heading("SAVING GRAD-CAM OUTPUTS")

    # Model space only. Because preprocessing crops/resizes/pads the MRI,
    # we do not claim this identity affine maps directly back to scanner space.
    model_space_affine = np.eye(4, dtype=np.float32)

    gradcam_nifti_path = output_dir / "gradcam_3d_model_space.nii.gz"
    input_nifti_path = output_dir / "preprocessed_mri_model_space.nii.gz"

    nib.save(nib.Nifti1Image(cam, model_space_affine), str(gradcam_nifti_path))
    nib.save(nib.Nifti1Image(image_np, model_space_affine), str(input_nifti_path))

    sagittal_index = best_slice(cam, axis=0)
    coronal_index = best_slice(cam, axis=1)
    axial_index = best_slice(cam, axis=2)

    print("Most activated sagittal slice:", sagittal_index)
    print("Most activated coronal slice:", coronal_index)
    print("Most activated axial slice:", axial_index)

    sagittal_path = output_dir / "sagittal_gradcam.png"
    coronal_path = output_dir / "coronal_gradcam.png"
    axial_path = output_dir / "axial_gradcam.png"

    save_overlay(
        image_np,
        cam,
        axis=0,
        index=sagittal_index,
        title=f"{patient_id} | Sagittal Grad-CAM | Target: {target_name}",
        output_path=sagittal_path,
    )
    save_overlay(
        image_np,
        cam,
        axis=1,
        index=coronal_index,
        title=f"{patient_id} | Coronal Grad-CAM | Target: {target_name}",
        output_path=coronal_path,
    )
    save_overlay(
        image_np,
        cam,
        axis=2,
        index=axial_index,
        title=f"{patient_id} | Axial Grad-CAM | Target: {target_name}",
        output_path=axial_path,
    )

    positive_cam = cam[cam > 0]
    if positive_cam.size > 0:
        activation_threshold = float(np.percentile(positive_cam, 90))
        high_activation_fraction = float(np.mean(cam >= activation_threshold))
    else:
        activation_threshold = 0.0
        high_activation_fraction = 0.0

    peak_coordinate = tuple(
        int(v)
        for v in np.unravel_index(np.argmax(cam), cam.shape)
    )

    probability_dict = {
        class_name: float(probabilities[i].detach().cpu().item())
        for i, class_name in enumerate(CLASS_NAMES)
    }

    report = {
        "patient_id": patient_id,
        "source_mri": str(mri_path),
        "model": {
            "name": "MRIResNet3D",
            "checkpoint": str(MODEL_PATH),
            "purpose": "Auxiliary deep MRI classifier for visual Grad-CAM explanation",
            "target_layer": "layer4[1].conv2",
            "classes": CLASS_NAMES,
        },
        "preprocessing": {
            "orientation": "RAS",
            "spacing_mm": [1.0, 1.0, 1.0],
            "intensity_normalization": "1st-99th percentile mapped to [0,1]",
            "foreground_threshold": 0.05,
            "foreground_margin": 5,
            "resize": "Aspect-ratio preserving resize followed by zero padding",
            "model_input_shape": [1, 128, 128, 128],
            "training_augmentation_used_for_gradcam": False,
        },
        "prediction": {
            "class": predicted_class,
            "confidence": confidence,
            "probabilities": probability_dict,
        },
        "gradcam": {
            "target_class": target_name,
            "target_class_index": int(target_index),
            "shape": list(cam.shape),
            "minimum": float(cam.min()),
            "maximum": float(cam.max()),
            "mean": float(cam.mean()),
            "peak_coordinate_model_space": list(peak_coordinate),
            "high_activation_threshold": activation_threshold,
            "high_activation_fraction": high_activation_fraction,
            "selected_slices": {
                "sagittal": sagittal_index,
                "coronal": coronal_index,
                "axial": axial_index,
            },
        },
        "outputs": {
            "gradcam_nifti": str(gradcam_nifti_path),
            "preprocessed_mri_nifti": str(input_nifti_path),
            "sagittal_overlay": str(sagittal_path),
            "coronal_overlay": str(coronal_path),
            "axial_overlay": str(axial_path),
        },
        "interpretation_warning": (
            "Grad-CAM highlights regions that influenced the auxiliary "
            "MRIResNet3D class score. It does not establish causal neuropathology "
            "and does not directly explain NeuroGuard's Gradient Boosting MRI classifier."
        ),
    }

    report_path = output_dir / "gradcam_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("3D Grad-CAM:", gradcam_nifti_path)
    print("Axial overlay:", axial_path)
    print("Coronal overlay:", coronal_path)
    print("Sagittal overlay:", sagittal_path)
    print("Report:", report_path)

    heading("3D GRAD-CAM COMPLETE")
    print("Patient:", patient_id)
    print("ResNet prediction:", predicted_class)
    print(f"Confidence: {confidence * 100:.2f}%")
    print("Grad-CAM target:", target_name)
    print()
    print("IMPORTANT:")
    print("This Grad-CAM explains the auxiliary frozen MRIResNet3D image classifier.")
    print("It does NOT directly explain the Gradient Boosting MRI Agent used by the current NeuroGuard Decision Agent.")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Generate 3D Grad-CAM visual explanations for NeuroGuard MRIResNet3D."
    )
    parser.add_argument("--patient-id", required=True, help="Patient identifier.")
    parser.add_argument("--mri", required=True, help="Path to the structural MRI NIfTI file.")
    parser.add_argument(
        "--target-class",
        choices=["CN", "MCI", "AD"],
        default=None,
        help="Optional target class. Default is the ResNet-predicted class.",
    )
    args = parser.parse_args()
    run_gradcam(
        patient_id=args.patient_id,
        mri_path=args.mri,
        target_class=args.target_class,
    )


if __name__ == "__main__":
    main()
