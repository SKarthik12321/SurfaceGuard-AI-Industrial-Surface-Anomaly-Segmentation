from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import TypeAlias

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


TensorPair: TypeAlias = tuple[torch.Tensor, torch.Tensor]


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int) -> None:
        super().__init__()
        self.conv = ConvBlock(c_in + c_skip, c_out)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNetEncoder(nn.Module):
    channels = [64, 64, 128, 256, 512]

    def __init__(self) -> None:
        super().__init__()
        net = torchvision.models.resnet34(weights=None)
        conv = net.conv1
        self.conv1 = nn.Conv2d(
            1,
            conv.out_channels,
            conv.kernel_size,
            stride=(1, 1),
            padding=conv.padding,
            bias=conv.bias is not None,
        )
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f0 = self.relu(self.bn1(self.conv1(x)))
        f1 = self.layer1(self.maxpool(f0))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f0, f1, f2, f3, f4]


class SurfaceGuardModel(nn.Module):
    """The single-channel ResNet-34 U-Net used by the BCE ablation checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = ResNetEncoder()
        channels = self.encoder.channels
        decoder = (256, 128, 64, 48, 32)
        self.dec4 = DecoderBlock(channels[4], channels[3], decoder[0])
        self.dec3 = DecoderBlock(decoder[0], channels[2], decoder[1])
        self.dec2 = DecoderBlock(decoder[1], channels[1], decoder[2])
        self.dec1 = DecoderBlock(decoder[2], channels[0], decoder[3])
        self.dec0 = ConvBlock(decoder[3], decoder[4])
        self.head = nn.Conv2d(decoder[4], 4, 1)
        self.cls_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(channels[4] * 2, 4))

    def forward(self, x: torch.Tensor) -> TensorPair:
        f0, f1, f2, f3, f4 = self.encoder(x)
        d = self.dec4(f4, f3)
        d = self.dec3(d, f2)
        d = self.dec2(d, f1)
        d = self.dec1(d, f0)
        d = self.dec0(F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False))
        pooled = torch.cat(
            [
                F.adaptive_avg_pool2d(f4, 1).flatten(1),
                F.adaptive_max_pool2d(f4, 1).flatten(1),
            ],
            dim=1,
        )
        return self.head(d), self.cls_head(pooled)


def _checkpoint_file(checkpoint_dir: Path, destination: Path) -> None:
    """Rebuild the .pth ZIP layout from the attached, already-extracted checkpoint folder."""
    with zipfile.ZipFile(destination, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(checkpoint_dir.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo(
                    filename=f"{checkpoint_dir.name}/{path.relative_to(checkpoint_dir)}",
                    date_time=(1980, 1, 1, 0, 0, 0),
                )
                info.compress_type = zipfile.ZIP_STORED
                archive.writestr(info, path.read_bytes())


def load_surfaceguard_model(checkpoint_dir: Path, device: torch.device) -> SurfaceGuardModel:
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Model checkpoint folder was not found: {checkpoint_dir}")
    if not (checkpoint_dir / "data.pkl").is_file() or not (checkpoint_dir / "data").is_dir():
        raise FileNotFoundError(f"The model folder is missing PyTorch checkpoint files: {checkpoint_dir}")

    model = SurfaceGuardModel()
    with tempfile.TemporaryDirectory(prefix="surfaceguard-") as temp_dir:
        checkpoint_file = Path(temp_dir) / "ablation_bce.pth"
        _checkpoint_file(checkpoint_dir, checkpoint_file)
        state_dict = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def predict_with_tta(
    model: SurfaceGuardModel,
    tensor: torch.Tensor,
    use_tta: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run inference with optional 4-view flip TTA, returning (seg_prob, cls_prob, tta_std)."""
    with torch.inference_mode():
        seg_logits, cls_logits = model(tensor)
        seg_base = torch.sigmoid(seg_logits)
        cls_prob = torch.sigmoid(cls_logits)

        if not use_tta:
            zeros = torch.zeros_like(seg_base[0]).float().cpu()
            return seg_base[0].float().cpu(), cls_prob[0].float().cpu(), zeros

        prob_views = [seg_base]
        views = [
            (torch.flip(tensor, dims=[3]), [3]),
            (torch.flip(tensor, dims=[2]), [2]),
            (torch.flip(tensor, dims=[2, 3]), [2, 3]),
        ]
        for flipped_input, flip_dims in views:
            v_seg, v_cls = model(flipped_input)
            prob_views.append(torch.flip(torch.sigmoid(v_seg), dims=flip_dims))
            cls_prob = cls_prob + torch.sigmoid(v_cls)

        stacked = torch.cat(prob_views, dim=0)  # (4, 4, H, W)
        seg_mean = stacked.mean(dim=0)
        seg_std = stacked.std(dim=0, unbiased=False)
        cls_prob = cls_prob / 4.0
        return seg_mean.float().cpu(), cls_prob[0].float().cpu(), seg_std.float().cpu()


def compute_gradcam(
    model: SurfaceGuardModel,
    tensor: torch.Tensor,
    class_idx: int,
    target_head: str = "segmentation",
) -> torch.Tensor:
    """Compute fused ResNet-34 layer3+layer4 Grad-CAM attribution map (H, W) in [0, 1]."""
    captured: dict[str, torch.Tensor] = {}

    def _hook(name: str):
        def fn(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            out.retain_grad()
            captured[name] = out
        return fn

    h3 = model.encoder.layer3.register_forward_hook(_hook("l3"))
    h4 = model.encoder.layer4.register_forward_hook(_hook("l4"))
    model.zero_grad(set_to_none=True)

    try:
        with torch.enable_grad():
            seg_logits, cls_logits = model(tensor)
            if target_head == "presence":
                score = cls_logits[0, class_idx]
            else:
                prob_weight = torch.sigmoid(seg_logits[0, class_idx]).detach()
                if float(prob_weight.max()) > 0.15:
                    score = (seg_logits[0, class_idx] * prob_weight).sum() / (prob_weight.sum() + 1e-6)
                else:
                    score = seg_logits[0, class_idx].mean()
            score.backward()

        cams = []
        for key in ("l3", "l4"):
            act = captured[key]
            grad = act.grad
            if grad is None:
                continue
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
            cam_up = F.interpolate(cam, size=tensor.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu()
            max_val = float(cam_up.max())
            if max_val > 1e-8:
                cam_up = cam_up / max_val
            cams.append(cam_up)

        if not cams:
            return torch.zeros(tensor.shape[-2:], dtype=torch.float32)
        fused = sum(cams) / len(cams)
        fmax = float(fused.max())
        if fmax > 1e-8:
            fused = fused / fmax
        return fused.clamp(0.0, 1.0)
    finally:
        h3.remove()
        h4.remove()
        model.zero_grad(set_to_none=True)
