"""Four-scale YOLO26n models for the reviewed V2 experiment."""
import hashlib
from copy import deepcopy

import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel


class GatedP2(nn.Module):
    """Modulate only the P2 skip connection with spatial context from upsampled P3."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, inputs):
        u, x = inputs
        return torch.cat((u, x * (2 * self.gate(u).sigmoid())), 1)


def shared_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if not name.startswith("model.24.gate."):
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def p3_transfer_map():
    """Map only hidden convolutions. Preserve per-stride BN, biases and outputs."""
    copies = {}
    for prefix in ("", "one2one_"):
        for suffix in ("cv2.0.1.conv.weight", "cv3.0.1.0.conv.weight", "cv3.0.1.1.conv.weight"):
            copies[f"model.23.{prefix}{suffix}"] = f"model.26.{prefix}{suffix}"
    return copies


def build_model(variant, weights, nc=82, *, p3_transfer=False):
    """Build P first. G substitutes a neutral gate for the parameterless concat."""
    cfg = deepcopy(weights.yaml)
    if (variant not in ("P", "G") or nc != 82 or cfg["nc"] != 80 or cfg.get("scale") != "n"
            or cfg.get("reg_max") != 1 or not cfg.get("end2end") or len(weights.model) != 24
            or weights.model[-1].f != [16, 19, 22] or weights.stride.tolist() != [8, 16, 32]):
        raise ValueError("Expected a YOLO26n COCO source and an 82-class P or G target")
    cfg["head"][-1:] = [
        [16, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 2], 1, "Concat", [1]],
        [-1, 2, "C3k2", [128, True]],
        [[25, 16, 19, 22], 1, "Detect", ["nc"]],
    ]
    # Like Ultralytics' COCO transfer, keep 80 hidden channels in the class towers.
    model = DetectionModel(cfg, verbose=False)
    head = model.model[-1]
    for tower in (head.cv3, head.one2one_cv3):
        for branch in tower:
            branch[-1] = nn.Conv2d(branch[-1].in_channels, nc, 1)
    head.nc = model.nc = model.yaml["nc"] = nc
    head.no = nc + 4 * head.reg_max
    head.max_det = 300
    model.names = {i: str(i) for i in range(nc)}
    model.end2end = True
    head.bias_init()
    if model.stride.tolist() != [4, 8, 16, 32]:
        raise ValueError("Unexpected P2 feature strides")
    if variant == "G":
        concat = model.model[24]
        # Gate initialization must not shift the RNG used for data augmentation.
        with torch.random.fork_rng(devices=[]):
            gate = GatedP2(model.model[16].cv2.conv.out_channels)
        gate.i, gate.f, gate.type = concat.i, concat.f, "GatedP2"
        gate.np = sum(p.numel() for p in gate.parameters())
        model.model[24] = gate
    head.np = sum(p.numel() for p in head.parameters())
    model.yaml["p2_variant"] = variant
    model.pt_path = getattr(weights, "pt_path", None)

    source, target = weights.state_dict(), model.state_dict()
    mapped, skipped = {}, {}
    for src, value in source.items():
        dst = src
        if src.startswith("model.23."):
            _, _, tower, scale, suffix = src.split(".", 4)
            if tower not in {"cv2", "cv3", "one2one_cv2", "one2one_cv3"}:
                raise ValueError(f"Unexpected detection branch: {src}")
            dst = f"model.26.{tower}.{int(scale)+1}.{suffix}"
            if tower.endswith("cv3") and suffix in ("2.weight", "2.bias"):
                skipped[src] = "COCO class projection (80 to 82)"
                continue
        if target[dst].shape != value.shape:
            raise ValueError(f"Incompatible tensor: {src} -> {dst}")
        mapped[src] = dst
    tensors = {dst: source[src] for src, dst in mapped.items()}
    copies = p3_transfer_map() if p3_transfer else {}
    for src, dst in copies.items():
        if dst in tensors or source[src].shape != target[dst].shape:
            raise ValueError(f"Incompatible P3 to P2 initialization: {src} -> {dst}")
        # load_state_dict copies values into independent Parameter storage at both scales.
        tensors[dst] = source[src]
    init = model.load_state_dict(tensors, strict=False)
    new = {}
    for name in init.missing_keys:
        if name.startswith("model.24.gate."):
            new[name] = "neutral gate"
        elif name.startswith("model.25.") or (name.startswith("model.26.") and name.split(".")[3] == "0"):
            new[name] = "new P2 branch"
        elif name.startswith(("model.26.cv3.", "model.26.one2one_cv3.")) and name.split(".")[4] == "2":
            new[name] = "82-class projection"
        else:
            raise ValueError(f"Missing COCO tensor: {name}")
    if len(skipped) != 12 or init.unexpected_keys:
        raise ValueError("Incomplete YOLO26n transfer")
    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    loaded = sum(params[k].numel() for k in mapped.values() if k in params)
    transferred = sum(params[k].numel() for k in copies.values())
    if p3_transfer and (len(copies), transferred, loaded) != (6, 18848, 2533400):
        raise ValueError("Unexpected P3 weight transfer coverage")
    loaded += transferred
    model.transfer_report = dict(variant=variant, strides=model.stride.tolist(),
                                 channels=[b[0].conv.in_channels for b in head.cv2],
                                 parameters=total, loaded_parameters=loaded, fraction=loaded/total,
                                 mapped=mapped, skipped=skipped, initialized=new)
    if p3_transfer:
        model.transfer_report.update(p3_copies=copies, p3_parameters=transferred)
    return model
