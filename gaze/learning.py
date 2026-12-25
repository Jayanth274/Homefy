"""Small single-frame baseline; not the original temporal Gaze360 architecture."""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from .preprocessing import PROFILES, crop_input

IMAGE_SIZE = 128
TRANSFORM = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(), transforms.Normalize([.485,.456,.406], [.229,.224,.225])])


class GazeNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for width in (24, 48, 96, 128):
            layers += [nn.Conv2d(channels, width, 3, stride=2, padding=1),
                       nn.GroupNorm(8, width), nn.ReLU()]
            channels = width
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(512, 128), nn.ReLU(),
                                  nn.Dropout(.2), nn.Linear(128, 3))

    def forward(self, x):
        return nn.functional.normalize(self.head(self.features(x)), dim=-1, eps=1e-6)


def angular_error(prediction, target):
    dot = (prediction * target).sum(-1).clamp(-1, 1)
    return torch.rad2deg(torch.acos(dot))


class ResNetGaze(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 3)

    def forward(self, x):
        return nn.functional.normalize(self.backbone(x), dim=-1, eps=1e-6)


def build_model(architecture="gazenet-v1", pretrained=False):
    if architecture == "gazenet-v1":
        if pretrained:
            raise ValueError("ImageNet initialization is only supported for resnet18-v1")
        return GazeNet()
    if architecture == "resnet18-v1":
        return ResNetGaze(pretrained)
    raise ValueError(f"Unsupported architecture: {architecture}")


def gaze_angles(vector):
    x, y, z = np.asarray(vector, dtype=float)
    if not np.isfinite([x,y,z]).all() or np.linalg.norm([x,y,z]) < 1e-6:
        raise ValueError("Nonfinite/zero gaze vector")
    return math.degrees(math.atan2(-x, -z)), math.degrees(math.atan2(y, math.hypot(x,z)))


def calibrated_direction(yaw, pitch, threshold=15):
    if not np.isfinite([yaw,pitch,threshold]).all() or threshold <= 0:
        raise ValueError("Finite angles and a positive threshold required")
    if max(abs(yaw),abs(pitch)) < threshold:
        return "towards camera"
    if abs(yaw) >= abs(pitch):
        return "right" if yaw > 0 else "left"
    return "up" if pitch > 0 else "down"


def vector_direction(vector, threshold=15):
    x, y, z = map(float, vector)
    norm = math.sqrt(x*x+y*y+z*z)
    if not math.isfinite(norm) or norm < 1e-6:
        return "indeterminate"
    # Gaze360: x left, y up, z away, all in the camera/viewer's frame.
    yaw = math.degrees(math.atan2(-x, -z))
    pitch = math.degrees(math.atan2(-y, math.hypot(x,z)))
    if z >= 0 or abs(yaw) > 60 or abs(pitch) > 50:
        return "indeterminate"
    if max(abs(yaw),abs(pitch)) < threshold:
        return "towards camera"
    if abs(yaw) >= abs(pitch):
        return "right" if yaw > 0 else "left"
    return "down" if pitch > 0 else "up"


def load_checkpoint(path):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    if data.get("architecture") not in ("gazenet-v1", "resnet18-v1") or data.get("coordinates") != "gaze360":
        raise ValueError("Unsupported checkpoint. Use a best.pt produced by this project's training script.")
    model = build_model(data["architecture"])
    model.load_state_dict(data["model"])
    return model, data


class Predictor:
    def __init__(self, checkpoint, input_profile=None, threshold=15):
        self.model, self.metadata = load_checkpoint(checkpoint)
        self.model.eval()
        declared = self.metadata.get("input_profile")
        if declared and input_profile and input_profile != declared:
            raise ValueError("Selected crop conflicts with checkpoint input_profile")
        self.input_profile = declared or input_profile
        if self.input_profile not in PROFILES:
            raise ValueError("Legacy checkpoint has no crop metadata. Explicitly select its training crop (Columbia eye or legacy face).")
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Direction threshold must be positive")
        self.threshold = threshold
        self.center = None
        self.last_vector = None

    def set_center(self, samples):
        values = np.asarray(samples, dtype=float)
        if values.ndim != 2 or values.shape[1] != 2 or len(values) < 10 or not np.isfinite(values).all():
            raise ValueError("Center calibration needs at least 10 finite yaw/pitch samples")
        if np.max(np.ptp(values, axis=0)) > 10:
            raise ValueError("Unstable calibration; hold head still and look at camera")
        self.center = np.median(values, axis=0)

    @torch.inference_mode()
    def predict_frame(self, frame, *, landmarks=None, face_box=None):
        crop = crop_input(frame, self.input_profile, landmarks=landmarks, face_box=face_box)
        vector = self.model(TRANSFORM(Image.fromarray(crop[:,:,::-1].copy())).unsqueeze(0))[0].numpy()
        self.last_vector = vector.copy()
        yaw, pitch = gaze_angles(vector)
        direction = vector_direction(vector, self.threshold)
        if direction != "indeterminate" and self.center is not None:
            direction = calibrated_direction(yaw-self.center[0], pitch-self.center[1], self.threshold)
        return direction, (yaw,pitch), crop
