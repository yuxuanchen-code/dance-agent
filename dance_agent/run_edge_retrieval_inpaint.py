"""Complete a sparse AtomicDance retrieval plan with the local EDGE checkpoint."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch

if __package__:
    from .atomicdance_motion import AtomicDanceDecoder, FPS, MOTION_DIM
    from .build_atomicdance_index import DEFAULT_TRAIN_DIR, PROJECT_ROOT, load_clip, open_motion
    from .smoke_common import metrics, render
else:
    from atomicdance_motion import AtomicDanceDecoder, FPS, MOTION_DIM
    from build_atomicdance_index import DEFAULT_TRAIN_DIR, PROJECT_ROOT, load_clip, open_motion
    from smoke_common import metrics, render


sys.path.insert(0, str(PROJECT_ROOT / "repos" / "EDGE"))
from dataset.quaternion import ax_from_6v
from pytorch3d.transforms import (axis_angle_to_matrix, matrix_to_axis_angle,
                                 matrix_to_rotation_6d, rotation_6d_to_matrix)

HORIZON = 150
HOP = HORIZON // 2
STEPS = 75
TRANSITION_FRAMES = 12


def music_inputs(plan, output_dir, padded_frames):
    audio_path = output_dir / "audio.wav"
    features_path = output_dir / "music_features.npy"
    if not audio_path.is_file():
        source, separator, member = plan["source"].partition("!/")
        if separator:
            with ZipFile(source) as archive:
                audio_path.write_bytes(archive.read(member))
        else:
            audio_path.write_bytes(Path(source).read_bytes())
    audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if abs(len(audio) / rate - plan["audio_duration_seconds"]) > 1 / FPS:
        raise ValueError("Audio duration differs from the retrieval timeline")
    if not features_path.is_file():
        from data.audio_extraction.jukebox_features import extract
        from jukemirlib.constants import CTX_WINDOW_LENGTH, JUKEBOX_SAMPLE_RATE

        if padded_frames * JUKEBOX_SAMPLE_RATE > FPS * CTX_WINDOW_LENGTH:
            raise ValueError("The padded audio exceeds the Jukebox feature context. Select a shorter audio excerpt.")
        samples = round(padded_frames * rate / FPS)
        padded = np.pad(audio[:samples], ((0, max(0, samples - len(audio))), (0, 0)))
        with TemporaryDirectory(dir=output_dir) as work:
            condition_audio = Path(work) / "condition.wav"
            sf.write(condition_audio, padded, rate)
            features, _ = extract(str(condition_audio), skip_completed=False, dest_dir=work)
        np.save(features_path, features.astype(np.float32))
    features = np.load(features_path, allow_pickle=False)
    if features.shape != (padded_frames, 4800) or not np.isfinite(features).all():
        raise ValueError(f"Invalid EDGE music features: {features.shape}")
    return audio_path, torch.from_numpy(features)


def make_reference(plan, train_dir, padded_frames):
    decoder = AtomicDanceDecoder(train_dir.parent)
    source = open_motion(train_dir)
    reference = torch.zeros((padded_frames, MOTION_DIM))
    known = torch.zeros(padded_frames, dtype=torch.bool)
    intervals = []
    next_xy = torch.zeros(2)
    for segment in sorted(plan["segments"], key=lambda item: item["target_start_frame"]):
        clip = segment["clip"]
        start, end = segment["target_start_frame"], segment["target_end_frame"]
        packed, _ = load_clip(source, clip)
        if (not 0 <= start < end <= plan["total_frames"] or end - start != len(packed)
                or known[start:end].any()):
            raise ValueError(f"Invalid placement for {clip['clip_id']}: [{start}, {end})")
        raw = decoder.decode_raw(packed).clone()
        if not torch.isfinite(raw).all():
            raise ValueError(f"Nonfinite reference motion: {clip['clip_id']}")
        # Place independent source clips in one stage coordinate system.
        shift = next_xy - raw[0, 4:6]
        raw[:, 4:6] += shift
        next_xy = raw[-1, 4:6].clone()
        reference[start:end] = raw
        known[start:end] = True
        intervals.append({"clip_id": clip["clip_id"], "frames": [start, end], "xy_shift_m": shift})
    if not intervals:
        return reference, known, intervals, decoder.parents
    xy = reference[known, 4:6]
    center = (xy.amax(dim=0) + xy.amin(dim=0)) / 2
    reference[known, 4:6] -= center
    for interval in intervals:
        interval["xy_shift_m"] = (interval["xy_shift_m"] - center).tolist()
    return reference, known, intervals, decoder.parents


@torch.inference_mode()
def inpaint(diffusion, conditions, value, known, window_indices):
    """Run EDGE DDIM with a shared timeline for the overlapping windows."""
    device = value.device
    noise = torch.randn_like(value)
    x = noise.clone()
    ramp = torch.arange(1, HOP + 1, device=device, dtype=x.dtype) / (HOP + 1)
    weights = torch.cat([ramp, 1 - ramp])[:, None]
    flat_indices = window_indices.flatten()
    denominator = torch.zeros_like(x[:, :1]).index_add_(
        0, flat_indices, weights.repeat(len(conditions), 1)
    )
    steps = torch.linspace(-1, diffusion.n_timestep - 1, STEPS + 1).int().tolist()[::-1]
    for index, (step, next_step) in enumerate(zip(steps, steps[1:])):
        alpha = diffusion.alphas_cumprod[step]
        x = torch.where(known[:, None], alpha.sqrt() * value + (1 - alpha).sqrt() * noise, x)
        times = torch.full((len(conditions),), step, dtype=torch.long, device=device)
        guidance = diffusion.guidance_weight * min(1, 2 * index / (STEPS - 1))
        _, predictions = diffusion.model_predictions(
            x[window_indices], conditions, times, weight=guidance, clip_x_start=True
        )
        clean = torch.zeros_like(x).index_add_(
            0, flat_indices, (predictions * weights).flatten(0, 1)
        ) / denominator
        if next_step == -1:
            return torch.where(known[:, None], value, clean)
        next_alpha = diffusion.alphas_cumprod[next_step]
        sigma = ((1 - alpha / next_alpha) * (1 - next_alpha) / (1 - alpha)).sqrt()
        direction = (x - alpha.sqrt() * clean) / (1 - alpha).sqrt()
        x = (next_alpha.sqrt() * clean + (1 - next_alpha - sigma.square()).clamp_min(0).sqrt()
             * direction + sigma * torch.randn_like(x))


def match_transition_velocity(raw, intervals):
    """Fade a pose and root correction into generated frames at each fixed boundary."""
    position = raw[:, 4:7].clone()
    rotations = rotation_6d_to_matrix(raw[:, 7:].reshape(len(raw), -1, 6))
    result = raw.clone()
    regions = [(0, 0), *(row["frames"] for row in intervals), (len(raw), len(raw))]
    for (left_start, left), (right, right_end) in zip(regions, regions[1:]):
        length = right - left
        if length < 1:
            continue
        offsets = torch.arange(length, dtype=raw.dtype)
        position_correction = torch.zeros_like(position[left:right])
        rotation_correction = torch.zeros((*rotations[left:right].shape[:2], 3))
        boundaries = []
        if left > 0:
            boundaries.append((left, left - 1, max(left_start, left - 2), offsets))
        if right < len(raw):
            boundaries.append((right - 1, right, min(right_end - 1, right + 1), offsets.flip(0)))
        width = min(TRANSITION_FRAMES, max(1, length - 1))
        for generated, fixed, neighbor, distance in boundaries:
            phase = (distance / width).clamp(0, 1)
            strength = 1 - phase.square() * (3 - 2 * phase)
            delta_position = 2 * position[fixed] - position[neighbor] - position[generated]
            target = rotations[fixed] @ rotations[neighbor].transpose(-1, -2) @ rotations[fixed]
            delta_rotation = matrix_to_axis_angle(target @ rotations[generated].transpose(-1, -2))
            position_correction += strength[:, None] * delta_position
            rotation_correction += strength[:, None, None] * delta_rotation
        result[left:right, 4:7] = position[left:right] + position_correction
        corrected = axis_angle_to_matrix(rotation_correction) @ rotations[left:right]
        result[left:right, 7:] = matrix_to_rotation_6d(corrected).flatten(1)
    return result


@torch.inference_mode()
def to_joints(model, raw):
    motion = raw.to(model.accelerator.device)
    angles = ax_from_6v(motion[:, 7:].reshape(1, len(raw), -1, 6))
    return model.diffusion.smpl.forward(angles, motion[None, :, 4:7])[0].cpu().numpy()


def boundary_displacements(joints, intervals):
    boundaries = np.asarray([frame for row in intervals for frame in row["frames"] if 0 < frame < len(joints)],
                            dtype=int)
    return np.linalg.norm(joints[boundaries] - joints[boundaries - 1], axis=-1).max(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    total = plan["total_frames"]
    if plan["fps"] != FPS or plan["playback_rate"] != 1 or total < 2:
        raise ValueError("Expected a 30 fps plan with native playback speed")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir
    saved_plan = out / "plan.json"
    if (out / "video.mp4").exists() or (saved_plan.exists() and json.loads(saved_plan.read_text()) != plan):
        raise FileExistsError(f"Choose a new output directory: {out}")
    saved_plan.write_text(args.plan.read_text())
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.58)
    count = 1 + max(0, (total - HORIZON + HOP - 1) // HOP)
    padded_frames = HORIZON + (count - 1) * HOP
    audio, features = music_inputs(plan, out, padded_frames)

    from EDGE import EDGE

    model = EDGE("jukebox", str(PROJECT_ROOT / "downloads" / "edge_checkpoint.pt"))
    model.eval()
    device = model.accelerator.device
    reference, known, intervals, parents = make_reference(plan, args.train_dir, padded_frames)
    value = model.normalizer.normalize(reference[None].clone())[0].to(device)
    round_trip = model.normalizer.unnormalize(value[None].cpu())[0]
    scale_error = float((round_trip[known] - reference[known]).abs().max()) if intervals else 0.0
    if scale_error > 1e-4:
        raise ValueError(f"Fixed motion is outside EDGE's normalization range: {scale_error:g}")
    indices = torch.arange(HORIZON, device=device)[None] + HOP * torch.arange(count, device=device)[:, None]
    conditions = features.to(device)[indices]
    mask = known.to(device)
    candidate_stats = []
    best = None
    for seed in args.seeds if intervals else args.seeds[:1]:
        torch.manual_seed(seed)
        start = time.monotonic()
        normalized = inpaint(model.diffusion, conditions, value, mask, indices)
        if not torch.isfinite(normalized).all() or not torch.equal(normalized[mask], value[mask]):
            raise RuntimeError(f"EDGE output failed the fixed-frame check for seed {seed}")
        raw = model.normalizer.unnormalize(normalized[None].cpu())[0][:total]
        raw[known[:total]] = reference[:total][known[:total]]
        joints = to_joints(model, raw)
        changes = boundary_displacements(joints, intervals)
        row = {"seed": seed, "seconds": time.monotonic() - start,
               "raw_boundary_max_joint_displacement_cm": (changes * 100).tolist()}
        candidate_stats.append(row)
        quality = float(np.sqrt(np.mean(changes**2))) if len(changes) else 0.0
        print(json.dumps(row), flush=True)
        if best is None or quality < best[0]:
            best = quality, seed, raw, joints

    _, seed, raw, before = best
    corrected = match_transition_velocity(raw, intervals) if intervals else raw
    known = known[:total]
    if not torch.equal(corrected[known], reference[:total][known]):
        raise RuntimeError("Transition smoothing modified fixed frames")
    joints = to_joints(model, corrected)
    stats = metrics(joints, parents, FPS)
    if not stats["finite"] or stats["max_bone_length_std_m"] >= 1e-3:
        raise RuntimeError(f"Invalid output skeleton: {stats}")
    summary = {
        **stats, "track": plan["track"], "fps": FPS, "fixed_frames": int(known.sum()),
        "mode": "inpainting" if intervals else "music_only",
        "fixed_intervals": intervals, "seed": seed, "candidates": candidate_stats,
        "matched_main_beats": sum(row["main_beat_matches"] for row in plan["segments"]),
        "window_frames": HORIZON, "hop_frames": HOP, "ddim_steps": STEPS,
        "transition_frames_each_side": TRANSITION_FRAMES,
        "fixed_max_error_raw": float((corrected[known] - reference[:total][known]).abs().max()) if intervals else 0.0,
        "raw_boundary_max_joint_displacement_cm": (100 * boundary_displacements(before, intervals)).tolist(),
        "boundary_max_joint_displacement_cm": (100 * boundary_displacements(joints, intervals)).tolist(),
    }
    np.savez_compressed(out / "motion.npz", raw=corrected.numpy(), joints=joints,
                        fps=FPS, parents=np.asarray(parents), known_mask=known.numpy())
    print("Rendering", flush=True)
    render(joints, parents, audio, out, "EDGE | retrieved motion inpainting", fps=FPS,
           known_mask=known.numpy(), camera_zoom=1.55)
    (out / "silent.mp4").unlink()
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
