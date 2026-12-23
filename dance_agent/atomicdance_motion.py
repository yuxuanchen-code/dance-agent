"""Decode packed AtomicDance motion with the project's EDGE skeleton."""

import sys

import torch

if __package__:
    from .build_atomicdance_index import PROJECT_ROOT
else:
    from build_atomicdance_index import PROJECT_ROOT


FPS = 30
MOTION_DIM = 151


class AtomicDanceDecoder:
    def __init__(self, data_root):
        sys.path.insert(0, str(PROJECT_ROOT / "repos" / "EDGE"))
        try:
            from dataset.quaternion import ax_from_6v
            from vis import SMPLSkeleton, smpl_parents
        finally:
            sys.path.pop(0)

        normalizer = torch.load(
            data_root / "normalizer.pt", map_location="cpu", weights_only=True
        )
        self.minimum = normalizer["data_min"].float()
        maximum = normalizer["data_max"].float()
        if self.minimum.shape != (MOTION_DIM,) or maximum.shape != self.minimum.shape:
            raise ValueError("AtomicDance normalizer must have one min and max per motion channel")
        span = maximum - self.minimum
        if not torch.isfinite(self.minimum).all() or not torch.isfinite(span).all() or (span < 0).any():
            raise ValueError("AtomicDance normalizer contains invalid channel ranges")
        # AtomicDance's inverse min-max transform uses unit range for constant channels.
        self.span = torch.where(span < 10 * torch.finfo(span.dtype).eps, 1.0, span)
        self.parents = smpl_parents
        self._skeleton = SMPLSkeleton()
        self._ax_from_6v = ax_from_6v

    @torch.inference_mode()
    def decode_raw(self, frames):
        if frames.ndim != 2 or frames.shape[1] != MOTION_DIM or len(frames) == 0:
            raise ValueError(f"Expected non-empty motion with {MOTION_DIM} channels, got {frames.shape}")
        normalized = torch.tensor(frames, dtype=torch.float32)
        raw = (normalized.clamp(-1, 1) + 1) * self.span / 2 + self.minimum
        raw[~torch.isfinite(normalized).all(dim=-1)] = torch.nan
        return raw

    @torch.inference_mode()
    def __call__(self, frames):
        raw = self.decode_raw(frames)
        rotations = self._ax_from_6v(raw[:, 7:].reshape(1, len(frames), len(self.parents), 6))
        joints = self._skeleton.forward(rotations, raw[None, :, 4:7])[0]
        return joints.numpy()
