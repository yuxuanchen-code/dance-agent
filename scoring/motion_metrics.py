"""Objective scores for world-space skeletal motion, using only NumPy."""

import numpy as np


BEAT_TOLERANCE_S = 0.10
BEAT_SIGMA_S = 0.10
MOTION_BEAT_SMOOTHING_S = 5.0 / 30.0
CONTACT_HEIGHT_TOLERANCE_M = 0.05
CONTACT_VERTICAL_SPEED_M_S = 0.20


def _finite_array(value, name):
    try:
        if np.iscomplexobj(value):
            raise ValueError
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must contain real numbers") from error
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numbers")
    return array


def _scalar(value, name):
    array = _finite_array(value, name)
    if array.ndim != 0 or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number")
    return float(array)


def _index_array(value, name, *, start, stop):
    array = np.asarray(value)
    if array.ndim != 1 or (
        array.size and not np.issubdtype(array.dtype, np.integer)
    ):
        raise ValueError(f"{name} must be a one-dimensional list of integers")
    if np.any((array < start) | (array >= stop)):
        raise ValueError(f"{name} must contain indices in [{start}, {stop})")
    return array.astype(int)


def _event_times(value, name, duration):
    if value is None:
        return np.empty(0)
    times = _finite_array(value, name)
    if times.ndim != 1 or np.any((times < 0) | (times >= duration)):
        raise ValueError(f"{name} must be a list of seconds in [0, {duration:g})")
    return np.unique(times)


def _detect_motion_beats(velocities, fps):
    # Each speed sample lives halfway between two consecutive poses.
    if len(velocities) < 3:
        return np.empty(0)
    mean_speed = np.linalg.norm(velocities, axis=-1).mean(axis=1)
    if np.ptp(mean_speed) <= 1e-10 * max(1.0, mean_speed.max()):
        return np.empty(0)
    sigma = MOTION_BEAT_SMOOTHING_S * fps
    radius = int(4 * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1, dtype=float)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    smoothed = np.convolve(
        np.pad(mean_speed, radius, mode="symmetric"),
        weights / weights.sum(),
        mode="valid",
    )
    interior_minima = (smoothed[1:-1] < smoothed[:-2]) & (
        smoothed[1:-1] < smoothed[2:]
    )
    return (np.flatnonzero(interior_minima) + 1.5) / fps


def _match_beat_errors(music_beats, motion_beats):
    """Maximize the number of ordered one-to-one matches, then minimize error."""
    num_music, num_motion = len(music_beats), len(motion_beats)
    counts = np.zeros((num_music + 1, num_motion + 1), dtype=int)
    costs = np.zeros_like(counts, dtype=float)
    choices = np.zeros_like(counts, dtype=np.uint8)
    for i, music_time in enumerate(music_beats, start=1):
        for j, motion_time in enumerate(motion_beats, start=1):
            best = (counts[i - 1, j], -costs[i - 1, j], 0)
            best = max(best, (counts[i, j - 1], -costs[i, j - 1], 1))
            delta = abs(music_time - motion_time)
            if delta <= BEAT_TOLERANCE_S + 1e-12:
                match = (counts[i - 1, j - 1] + 1, -costs[i - 1, j - 1] - delta, 2)
                best = max(best, match)
            count, negative_cost, choice = best
            counts[i, j] = count
            costs[i, j] = -negative_cost
            choices[i, j] = choice

    errors = []
    i, j = num_music, num_motion
    while i and j:
        choice = choices[i, j]
        if choice == 2:
            errors.append(abs(music_beats[i - 1] - motion_beats[j - 1]))
        if choice != 1:
            i -= 1
        if choice != 0:
            j -= 1
    return errors


def _timing_metrics(music_beats, motion_beats):
    num_music, num_motion = len(music_beats), len(motion_beats)
    matched_errors = _match_beat_errors(music_beats, motion_beats)
    matched = len(matched_errors)
    bas = nearest_median_ms = None
    if num_music:
        bas = 0.0
        if num_motion:
            nearest_errors = np.min(
                np.abs(music_beats[:, None] - motion_beats[None, :]), axis=1
            )
            bas = float(np.mean(np.exp(-0.5 * (nearest_errors / BEAT_SIGMA_S) ** 2)))
            nearest_median_ms = float(np.median(nearest_errors) * 1000)
    return {
        "bas": bas,
        "music_beat_count": num_music,
        "motion_beat_count": num_motion,
        "matched_beat_count": matched,
        "motion_beat_hit_rate": matched / num_motion if num_motion else None,
        "music_beat_hit_rate": matched / num_music if num_music else None,
        "beat_f1": 2 * matched / (num_music + num_motion) if num_music + num_motion else None,
        "median_abs_beat_error_ms": float(np.median(matched_errors) * 1000) if matched else None,
        "median_nearest_motion_beat_error_ms": nearest_median_ms,
    }


def _p95(values):
    return float(np.percentile(values, 95)) if values.size else None


def _transition_p95(velocities, boundaries):
    if len(velocities) < 2 or boundaries.size == 0:
        return None
    changes = np.linalg.norm(np.diff(velocities, axis=0), axis=-1)
    # At frame f, the velocity across the seam is velocities[f - 1].
    # Compare it with available velocity samples on both sides.
    before = np.maximum(boundaries - 2, 0)
    after = np.minimum(boundaries - 1, len(changes) - 1)
    return _p95(np.maximum(changes[before], changes[after]))


def _anchor_metrics(joints, anchor_mask, reference_joints):
    if anchor_mask is None:
        if reference_joints is not None:
            raise ValueError("reference_joints requires anchor_mask")
        return {
            "anchor_frame_count": None,
            "anchor_mean_position_error_mm": None,
            "anchor_max_position_error_mm": None,
        }
    count = int(anchor_mask.sum())
    mean_mm = max_mm = None
    if reference_joints is not None:
        reference = _finite_array(reference_joints, "reference_joints")
        if reference.shape != joints.shape:
            raise ValueError("reference_joints must have the same shape as joints")
        if count:
            errors = np.linalg.norm(joints[anchor_mask] - reference[anchor_mask], axis=-1)
            mean_mm, max_mm = float(errors.mean() * 1000), float(errors.max() * 1000)
    return {
        "anchor_frame_count": count,
        "anchor_mean_position_error_mm": mean_mm,
        "anchor_max_position_error_mm": max_mm,
    }


def _foot_metrics(joints, velocities, feet, floor_height, root_index, up_axis, fps):
    horizontal_axes = [axis for axis in range(3) if axis != up_axis]
    foot_velocities = velocities[:, feet, :]
    horizontal_speeds = np.linalg.norm(foot_velocities[:, :, horizontal_axes], axis=-1)
    pfc = None
    if len(joints) >= 3:
        root_acceleration = np.diff(velocities[:, root_index, :], axis=0) * fps
        root_acceleration[:, up_axis] = np.maximum(root_acceleration[:, up_axis], 0)
        acceleration_size = np.linalg.norm(root_acceleration, axis=-1)
        acceleration_max = acceleration_size.max()
        if acceleration_max > 1e-9:
            # Original PFC uses distances per 30 fps frame, not velocities.
            step_distances = horizontal_speeds[1:] / 30
            left = np.min(step_distances[:, :2], axis=1)
            right = np.min(step_distances[:, 2:], axis=1)
            pfc = float(np.mean(left * right * (acceleration_size / acceleration_max)) * 10000)

    contact_count = slide_mean = slide_p95 = None
    if floor_height is not None:
        near_floor = np.abs(joints[:, feet, up_axis] - floor_height) <= CONTACT_HEIGHT_TOLERANCE_M
        vertical_speeds = np.abs(foot_velocities[:, :, up_axis])
        in_contact = near_floor[:-1] & near_floor[1:] & (
            vertical_speeds <= CONTACT_VERTICAL_SPEED_M_S
        )
        # Contact is estimated independently of horizontal speed.
        slide_speeds = horizontal_speeds[in_contact] * 100
        contact_count = int(slide_speeds.size)
        if contact_count:
            slide_mean, slide_p95 = float(slide_speeds.mean()), _p95(slide_speeds)
    return {
        "foot_slide_cm_s": slide_mean,
        "foot_slide_p95_cm_s": slide_p95,
        "foot_contact_sample_count": contact_count,
        "pfc": pfc,
    }


def score_motion(
    joints,
    fps,
    music_beats_s,
    *,
    feet,
    up_axis,
    floor_height,
    root_index=0,
    motion_beats_s=None,
    accent_candidates_s=None,
    anchor_mask=None,
    reference_joints=None,
    transition_frames=None,
):
    """Score one clip with world-space joint positions shaped (frames, joints, 3).

    Positions and floor height are in meters, and event times are in seconds
    relative to frame zero. An explicit empty motion event list means there
    were no detections. None requests automatic motion event detection.
    Feet are ordered as left ankle/toe followed by right ankle/toe.
    A transition frame is the first frame after the seam. Supply a per-frame
    anchor mask to include its internal edges among transition frames.
    """
    joints = _finite_array(joints, "joints")
    if joints.ndim != 3 or joints.shape[2] != 3 or min(joints.shape[:2]) < 1:
        raise ValueError("joints must have shape (frames, joints, 3) with at least one frame and joint")
    num_frames, num_joints, _ = joints.shape
    fps = _scalar(fps, "fps")
    if fps <= 0:
        raise ValueError("fps must be positive")
    up_axis = int(_index_array([up_axis], "up_axis", start=0, stop=3)[0])
    root_index = int(_index_array([root_index], "root_index", start=0, stop=num_joints)[0])
    feet = _index_array(feet, "feet", start=0, stop=num_joints)
    if len(feet) != 4 or len(np.unique(feet)) != 4:
        raise ValueError("feet must provide four distinct ankle and toe indices")
    if floor_height is not None:
        floor_height = _scalar(floor_height, "floor_height")
    if anchor_mask is not None:
        mask = np.asarray(anchor_mask)
        if mask.shape != (num_frames,) or not np.isin(mask, (False, True)).all():
            raise ValueError("anchor_mask must contain one boolean per frame")
        anchor_mask = mask.astype(bool)
    boundaries = _index_array(
        [] if transition_frames is None else transition_frames,
        "transition_frames",
        start=1,
        stop=num_frames,
    )
    if anchor_mask is not None:
        boundaries = np.union1d(boundaries, np.flatnonzero(anchor_mask[1:] != anchor_mask[:-1]) + 1)
    else:
        boundaries = np.unique(boundaries)

    duration = num_frames / fps
    music_beats = _event_times(music_beats_s, "music_beats_s", duration)
    velocities = np.diff(joints, axis=0) * fps
    if motion_beats_s is None:
        motion_beats = _detect_motion_beats(velocities, fps)
    else:
        motion_beats = _event_times(motion_beats_s, "motion_beats_s", duration)
    accent_times = _event_times(accent_candidates_s, "accent_candidates_s", duration)
    accent_matches = _match_beat_errors(accent_times, motion_beats) if len(accent_times) else []
    jerk_m_s3 = np.linalg.norm(np.diff(velocities, n=2, axis=0), axis=-1) * fps**2
    return {
        **_timing_metrics(music_beats, motion_beats),
        "accent_coverage": len(accent_matches) / len(accent_times) if len(accent_times) else None,
        "accent_median_abs_error_ms": float(np.median(accent_matches) * 1000) if accent_matches else None,
        "jerk_p95_m_s3": _p95(jerk_m_s3),
        "transition_speed_jump_p95_m_s": _transition_p95(velocities, boundaries),
        "transition_frame_count": int(boundaries.size),
        **_anchor_metrics(joints, anchor_mask, reference_joints),
        **_foot_metrics(joints, velocities, feet, floor_height, root_index, up_axis, fps),
    }
