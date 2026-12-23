"""Find dance accents at pose arrivals and substantial movement endpoints."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.signal import find_peaks, peak_widths
import torch

from dance_agent.atomicdance_motion import FPS, AtomicDanceDecoder
from dance_agent.build_atomicdance_index import DEFAULT_TRAIN_DIR, anchor_bounds, iter_clip_index, load_clip, open_motion
from scripts.select_atomicdance_clips import DEFAULT_CURATED_DIR


# Joint indices, minimum approach speed (m/s), pose displacement (m),
# and maximum speed during the hold (m/s) for each body part.
PARTS = {
    "torso": ((0, 9, 15), 0.28, 0.038, 0.19),
    "left_arm": ((18, 20, 22), 0.55, 0.075, 0.38),
    "right_arm": ((19, 21, 23), 0.55, 0.075, 0.38),
    "left_foot": ((7, 10), 0.42, 0.057, 0.28),
    "right_foot": ((8, 11), 0.42, 0.057, 0.28),
}
# Use proximal and distal joints to describe a limb's path, even if the pelvis
# keeps traveling through the accent. The last pair defines reach length.
ENDPOINT_PARTS = {
    "torso": ((0, 9, 15), 0.055, None),
    "left_arm": ((18, 20, 22), 0.10, (16, 20)),
    "right_arm": ((19, 21, 23), 0.10, (17, 21)),
    "left_leg": ((4, 7, 10), 0.095, (1, 7)),
    "right_leg": ((5, 8, 11), 0.095, (2, 8)),
}
APPROACH_S = 5 / 30
HOLD_S = 2 / 30
MAX_ACCENT_S = 0.18
SAME_ACCENT_S = 0.10
MERGE_S = 0.32
MIN_BEAT_INTERVAL_S = 0.30
MAX_BEAT_INTERVAL_S = 0.90
ENDPOINT_WINDOW_S = 6 / 30
ENDPOINT_LOCAL_S = 3 / 30
INDEPENDENT_ENDPOINT_DISTANCE_S = 0.22
MIN_PART_ENDPOINT_STRENGTH_RATIO = 0.45
MAX_ALTERNATIVE_OFFSET_S = 0.18
ATOMICDANCE_MUSIC_DIM = 35
FALLBACK_EVIDENCE_WEIGHT = 0.65


def rms_distance(delta):
    return np.sqrt(np.mean(np.sum(delta * delta, axis=-1), axis=-1))


def smooth_positions(joints):
    # Symmetric filtering reduces tracking jitter without shifting the poses.
    padded = np.pad(joints, ((1, 1), (0, 0), (0, 0)), mode="edge")
    return (padded[:-2] + 2 * padded[1:-1] + padded[2:]) * 0.25


def pose_arrivals(joints, fps, *, relaxed=False):
    approach = max(2, round(APPROACH_S * fps))
    hold = max(2, round(HOLD_S * fps))
    if len(joints) < approach + hold + 1:
        return []

    smooth = smooth_positions(joints)
    relative = smooth - smooth[:, :1]
    possible_frames = np.arange(approach, len(joints) - hold)
    candidates = []

    for part, (indices, min_speed, min_shift, max_hold_speed) in PARTS.items():
        # For arms use pelvis-relative motion. Feet and the torso can visibly
        # settle in world coordinates, for example when a step lands.
        points = (relative if part.endswith("_arm") else smooth)[:, indices]
        speed = rms_distance(np.diff(points, axis=0)) * fps
        before_windows = np.lib.stride_tricks.sliding_window_view(speed, approach)
        hold_windows = np.lib.stride_tricks.sliding_window_view(speed, hold)
        approach_speed = before_windows[possible_frames - approach].mean(axis=-1)
        # Use the largest of the consecutive steps so a one-frame reversal
        # cannot cancel out and look like a hold.
        hold_speed = hold_windows[possible_frames].max(axis=-1)
        pose_shift = rms_distance(points[possible_frames] - points[possible_frames - approach])

        relaxed_scale = 0.85 if relaxed else 1.0
        max_hold_ratio = 0.60 if relaxed else 0.45
        absolute_hold_cap = max_hold_speed * (1.20 if relaxed else 1.0)
        eligible = (
            (approach_speed >= min_speed * relaxed_scale)
            & (pose_shift >= min_shift * relaxed_scale)
            & (hold_speed <= absolute_hold_cap)
            & (hold_speed <= approach_speed * max_hold_ratio)
        )
        first_stable = eligible & ~np.r_[False, eligible[:-1]]

        for i in np.flatnonzero(first_stable):
            start = int(possible_frames[i])
            last = min(start + max(hold, round(MAX_ACCENT_S * fps)), len(joints) - 1)
            speed_limit = min(absolute_hold_cap, approach_speed[i] * max_hold_ratio)
            faster_steps = np.flatnonzero(speed[start:last] > speed_limit)
            end = start + int(faster_steps[0]) if len(faster_steps) else last
            center = (start + end) / 2
            separation = 1 - hold_speed[i] / approach_speed[i]
            score = np.sqrt((approach_speed[i] / min_speed) * (pose_shift[i] / min_shift)) * separation
            candidates.append({
                "clip_frame": (start + end + 1) // 2,
                "offset_seconds": center / fps,
                "center_seconds": center / fps,
                "hold_start_frame": start,
                "hold_end_frame": end,
                "body_part": part,
                "type": "pose_hold",
                "quality": "fallback" if relaxed else "salient",
                "approach_speed_m_s": float(approach_speed[i]),
                "hold_speed_m_s": float(speed[start:end].max()),
                "pose_shift_m": float(pose_shift[i]),
                "score": float(score),
            })
    return candidates


def path_turn(points, frames, radius):
    left = np.maximum(0, frames - radius)
    right = np.minimum(len(points) - 1, frames + radius)
    into = points[frames] - points[left]
    out = points[right] - points[frames]
    before = rms_distance(into)
    after = rms_distance(out)
    dot = np.mean(np.sum(into * out, axis=-1), axis=-1)
    cosine = np.clip(dot / np.maximum(before * after, 1e-9), -1, 1)
    return before, after, cosine


def movement_endpoints(joints, fps):
    """Find substantial changes of path and reach peaks, including flowing transitions."""
    local = max(2, round(ENDPOINT_LOCAL_S * fps))
    window = max(local + 1, round(ENDPOINT_WINDOW_S * fps))
    if len(joints) < 2 * local + 1:
        return []
    smooth = smooth_positions(joints)
    relative = smooth - smooth[:, :1]
    frames = np.arange(local, len(joints) - local)
    left = np.maximum(0, frames - window)
    right = np.minimum(len(joints) - 1, frames + window)
    candidates = []

    for part, (indices, min_excursion, reach_joints) in ENDPOINT_PARTS.items():
        points = (smooth if part == "torso" else relative)[:, indices]
        before, after, cosine = path_turn(points, frames, window)
        _, _, local_cosine = path_turn(points, frames, local)
        excursion = np.sqrt(before * after) / min_excursion
        large_motion = (before >= min_excursion) & (after >= 0.65 * min_excursion)
        bends = large_motion & (cosine <= 0.25) & (local_cosine <= 0.60)
        bend_strength = excursion * (1 - cosine) * 0.65

        reaches = np.zeros(len(frames), dtype=bool)
        reach_strength = np.zeros(len(frames))
        if reach_joints is not None:
            start, tip = reach_joints
            reach = np.linalg.norm(smooth[:, tip] - smooth[:, start], axis=-1)
            rise = reach[frames] - reach[left]
            release = reach[frames] - reach[right]
            reach_change = np.minimum(rise, release)
            reaches = large_motion & (reach_change >= 0.035) & (
                (reach[frames] >= reach[frames - local]) & (reach[frames] >= reach[frames + local])
            )
            reach_strength = 0.8 * excursion + reach_change / 0.09

        strengths = np.maximum(np.where(bends, bend_strength, 0), np.where(reaches, reach_strength, 0))
        threshold = max(0.75, MIN_PART_ENDPOINT_STRENGTH_RATIO * float(strengths.max()))
        peaks, _ = find_peaks(np.r_[0.0, strengths, 0.0], height=threshold, prominence=0.22)
        for i in peaks - 1:
            frame = int(frames[i])
            reach_peak = reaches[i] and (not bends[i] or reach_strength[i] >= bend_strength[i])
            candidates.append({
                "clip_frame": frame,
                "offset_seconds": frame / fps,
                "center_seconds": frame / fps,
                "endpoint_start_frame": frame - 1,
                "endpoint_end_frame": frame + 1,
                "body_part": part,
                "type": "reach_endpoint" if reach_peak else "turn_endpoint",
                "quality": "salient",
                "pose_shift_m": float(before[i]),
                "departure_shift_m": float(after[i]),
                "turn_degrees": float(np.degrees(np.arccos(cosine[i]))),
                "score": float(strengths[i]),
            })
    return candidates


def merge_nearby_events(candidates, distance_s):
    chosen = []
    for event in candidates:
        if all(abs(event["offset_seconds"] - other["offset_seconds"]) >= distance_s for other in chosen):
            chosen.append(event)
    return sorted(chosen, key=lambda event: event["offset_seconds"])


def match_source_beats(anchors, beat_frames, num_frames, fps):
    """Associate each in-clip beat with its strongest nearby action, if any."""
    if len(beat_frames) == 0:
        return {}
    if len(beat_frames) > 1:
        half_gaps = np.diff(beat_frames) / 2
        before = np.r_[half_gaps[0], half_gaps]
        after = np.r_[half_gaps, half_gaps[-1]]

    matches = {}
    for index, anchor in enumerate(anchors):
        motion_frame = anchor["offset_seconds"] * fps
        offset = motion_frame - beat_frames
        nearest = int(np.argmin(np.abs(offset)))
        beat = int(beat_frames[nearest])
        if not 0 <= beat < num_frames:
            continue
        distance = abs(offset[nearest])
        if len(beat_frames) == 1:
            # With no measured beat spacing, require overlap with the action window.
            first, last = anchor_bounds(anchor)
            if not first <= beat <= last:
                continue
            proximity = 1 / (1 + distance)
        else:
            radius = before[nearest] if offset[nearest] < 0 else after[nearest]
            if distance >= radius:
                continue
            proximity = 1 - distance / radius
        weight = 1 if anchor["quality"] == "salient" else FALLBACK_EVIDENCE_WEIGHT
        score = weight * proximity
        if beat not in matches or score > matches[beat][0]:
            matches[beat] = (score, index)
    return {index: beat for beat, (_, index) in matches.items()}


def calibrate_to_source_beats(anchors, beat_frames, num_frames, fps=FPS):
    """Use audio on the original timeline, retaining the motion-only estimate and lag.

    Beat frames are clip-relative and may include neighboring beats outside the clip.
    These neighbors delimit the closest plausible beat without shifting the clip.
    """
    matches = match_source_beats(anchors, np.asarray(beat_frames), num_frames, fps)
    calibrated = []
    for index, anchor in enumerate(anchors):
        motion_frame = anchor["clip_frame"]
        motion_time = anchor["offset_seconds"]
        beat = matches.get(index)
        first, last = anchor_bounds(anchor)
        frame, time = motion_frame, motion_time
        if beat is not None and first <= beat <= last:
            # Give the measured motion time and the automatic beat equal weight.
            time = (motion_time + beat / fps) / 2
            position = time * fps
            # Resolve half-frame ties toward the beat in either direction.
            frame = int(np.floor(position + 0.5 + 1e-9) if beat >= position else np.ceil(position - 0.5 - 1e-9))
        calibrated.append({
            **anchor,
            "clip_frame": frame,
            "offset_seconds": time,
            "motion_clip_frame": motion_frame,
            "motion_offset_seconds": motion_time,
            "music_beat_frame": beat,
            "motion_minus_music_frames": None if beat is None else motion_frame - beat,
        })
    return calibrated


def source_beat_frames(music, record):
    """Read AtomicDance's beat flags on the packed source window's time axis."""
    flags = music[record["sample_index"], :, -1]
    if not np.isin(flags, (0, 1)).all():
        raise ValueError(f"Expected binary AtomicDance music beat flags for {record['clip_id']}")
    return np.flatnonzero(flags) - record["start_frame"]


def coordinated_turn_profile(joints, fps):
    """Measure directional changes across the core, arms, and feet."""
    smooth = smooth_positions(joints).astype(float)
    pelvis = smooth[:, 0]
    relative = smooth - pelvis[:, None]
    left_foot = smooth[:, PARTS["left_foot"][0]].mean(axis=1)
    right_foot = smooth[:, PARTS["right_foot"][0]].mean(axis=1)
    stance_offset = (
        np.linalg.norm((pelvis - left_foot)[:, :2], axis=1)
        - np.linalg.norm((pelvis - right_foot)[:, :2], axis=1)
    )
    trajectories = [pelvis[:, 2], stance_offset]
    for axis in (smooth[:, 17] - smooth[:, 16], smooth[:, 2] - smooth[:, 1]):
        trajectories.append(np.unwrap(np.arctan2(axis[:, 1], axis[:, 0])))
    for part, (indices, *_thresholds) in PARTS.items():
        trajectories.append((relative if part.endswith("_arm") else smooth)[:, indices])

    frames = np.arange(len(joints))
    radii = sorted({max(1, round(seconds * fps)) for seconds in (HOLD_S, ENDPOINT_LOCAL_S, APPROACH_S)})
    strength = np.zeros(len(frames))
    for trajectory in trajectories:
        points = trajectory.reshape(len(frames), -1)
        typical_speed = np.sqrt(np.mean(np.sum(np.diff(points, axis=0) ** 2, axis=1)))
        changes = np.zeros(len(frames))
        for radius in radii:
            left = np.maximum(0, frames - radius)
            right = np.minimum(len(frames) - 1, frames + radius)
            approach = (points - points[left]) / np.maximum(1, frames - left)[:, None]
            departure = (points[right] - points) / np.maximum(1, right - frames)[:, None]
            # The triangle-inequality gap measures turning without requiring a stop.
            changes += (
                np.linalg.norm(approach, axis=1) + np.linalg.norm(departure, axis=1)
                - np.linalg.norm(approach + departure, axis=1)
            )
        strength += np.log1p(np.maximum(0, changes) / (max(typical_speed, 1e-8) * len(radii)))
    return gaussian_filter1d(strength / len(trajectories), max(0.5, HOLD_S * fps / 2))


def distance_from_windows(frames, windows):
    first, last = windows.T
    return np.maximum(0, np.maximum(first - frames[:, None], frames[:, None] - last)).min(axis=1)


def measure_action_hit(frame, first, last, hypotheses, prominence, fps):
    events = [event for hypothesis in hypotheses for event in (hypothesis, *hypothesis.get("alternatives", ()))]
    supported = [event for event in events if anchor_bounds(event)[0] <= frame <= anchor_bounds(event)[1]]
    if supported:
        event = min(supported, key=lambda item: (item["quality"] != "salient", abs(item["center_seconds"] - frame / fps)))
        hit = {key: value for key, value in event.items() if not key.startswith("rhythm_") and key != "alternatives"}
        start, end = anchor_bounds(event)
        prefix = "hold" if event["type"] == "pose_hold" else "endpoint"
        hit[f"{prefix}_start_frame"] = max(first, start)
        hit[f"{prefix}_end_frame"] = min(last, end)
    else:
        hit = {
            "type": "coordinated_endpoint",
            "body_part": "whole_body",
            "quality": "salient" if any(event["quality"] == "salient" for event in events) else "fallback",
            "endpoint_start_frame": first,
            "endpoint_end_frame": last,
            "score": prominence,
        }
    return {
        **hit,
        "clip_frame": frame,
        "offset_seconds": frame / fps,
        "center_seconds": frame / fps,
        "motion_prominence": prominence,
        "supporting_clip_frames": [hypothesis["clip_frame"] for hypothesis in hypotheses],
    }


def distinct_action_hits(joints, proposals, fps):
    """Require separate motion peaks for the action accents suggested by the detector."""
    if len(proposals) < 2:
        return proposals
    profile = coordinated_turn_profile(joints, fps)
    changes = np.diff(profile)
    # Use the clip's typical frame-to-frame fluctuation as the prominence floor.
    noise = 1.4826 * np.median(np.abs(changes - np.median(changes)))
    peaks, properties = find_peaks(profile, prominence=max(1e-8, noise))
    prominence = properties["prominences"]
    search_radius = max(1, round(APPROACH_S * fps))
    localization_scale = max(1, ENDPOINT_LOCAL_S * fps)
    by_peak = {}
    for proposal in proposals:
        windows = np.array([anchor_bounds(event) for event in (proposal, *proposal.get("alternatives", ()))])
        distances = distance_from_windows(peaks, windows)
        supported = np.flatnonzero(distances <= search_radius)
        if supported.size:
            evidence = prominence[supported] * np.exp(-0.5 * (distances[supported] / localization_scale) ** 2)
            peak = int(supported[evidence.argmax()])
            by_peak.setdefault(peak, []).append((proposal, windows))
    if not by_peak:
        # Keep the strongest observed action if the shared profile is inconclusive.
        best = max(proposals, key=lambda event: (event["quality"] == "salient", event["score"]))
        return [{key: value for key, value in best.items() if not key.startswith("rhythm_") and key != "alternatives"}]

    chosen = np.array(sorted(by_peak))
    locations = peaks[chosen]
    _, _, left, right = peak_widths(profile, locations)
    valleys = [int(a + profile[a:b + 1].argmin()) for a, b in zip(locations, locations[1:])]
    hits = []
    starts = [0, *(valley + 1 for valley in valleys)]
    for i, (peak, lower, upper) in enumerate(zip(chosen, starts, [*valleys, len(profile) - 1])):
        first = int(max(lower, np.ceil(left[i])))
        last = int(min(upper, np.floor(right[i])))
        frames = np.arange(first, last + 1)
        hypotheses, windows = zip(*by_peak[peak])
        errors = np.mean([distance_from_windows(frames, span) ** 2 for span in windows], axis=0)
        strength = profile[frames] * np.exp(-0.5 * errors / localization_scale ** 2)
        frame = int(frames[strength.argmax()])
        radius = max(1, round(MAX_ACCENT_S * fps / 2))
        hits.append(measure_action_hit(
            frame, max(first, frame - radius), min(last, frame + radius), hypotheses, float(prominence[peak]), fps,
        ))
    return hits


def keep_rhythm_alternatives(rhythm, strong_candidates, fps):
    """Preserve another kind of physical accent near an observed beat slot."""
    slot_times = np.array([event["offset_seconds"] for event in rhythm])
    alternatives = [[] for _ in rhythm]
    for event in strong_candidates:
        distances = np.abs(slot_times - event["center_seconds"])
        owner = int(distances.argmin())
        primary = rhythm[owner]
        period = primary.get("rhythm_period_seconds", primary.get("rhythm_mean_period_seconds"))
        same_kind = (event["type"] == "pose_hold") == (primary["type"] == "pose_hold")
        if same_kind or not 1 / fps < distances[owner] <= min(MAX_ALTERNATIVE_OFFSET_S, 0.45 * period):
            continue
        alternatives[owner].append(event)

    preserved = []
    for primary, choices in zip(rhythm, alternatives):
        if choices:
            alt = max(choices, key=lambda event: (event["score"], -abs(event["center_seconds"] - primary["offset_seconds"])))
            primary = {
                **primary,
                "alternatives": [{**alt, "rhythm_beat": primary["rhythm_beat"]}],
            }
        preserved.append(primary)
    return preserved


def fit_slots_to_beats(slots, beat_times, fps=FPS, preferred_start=0.0):
    """Choose a candidate per assigned beat using one clip start and original timing."""
    times = np.asarray(beat_times, dtype=float)
    if not slots or times.shape != (len(slots),) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected one increasing target beat time per slot")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(preferred_start):
        raise ValueError("Expected a positive fps and finite preferred start")
    epsilon = 1e-9
    feasible = [(-np.inf, np.inf)]
    options = [(slot, *slot.get("alternatives", ())) for slot in slots]
    for beat, candidates in zip(times, options):
        overlaps = []
        for event in candidates:
            first, last = anchor_bounds(event)
            for start, end in feasible:
                left = max(start, beat - last / fps)
                right = min(end, beat - first / fps)
                if left <= right + epsilon:
                    overlaps.append((left, max(left, right)))
        if not overlaps:
            return None
        feasible = []
        for left, right in sorted(overlaps):
            if feasible and left <= feasible[-1][1]:
                previous_left, previous_right = feasible[-1]
                feasible[-1] = (previous_left, max(previous_right, right))
            else:
                feasible.append((left, right))

    start = min(
        (float(np.clip(preferred_start, left, right)) for left, right in feasible),
        key=lambda candidate: abs(candidate - preferred_start),
    )
    matches = []
    for beat, candidates in zip(times, options):
        offset = float(beat - start)
        compatible = []
        for i, event in enumerate(candidates):
            first, last = anchor_bounds(event)
            if first / fps - epsilon <= offset <= last / fps + epsilon:
                compatible.append((i, event))
        index, event = min(compatible, key=lambda item: abs(offset - item[1]["center_seconds"]))
        matches.append({
            "target_beat_seconds": float(beat),
            "offset_seconds": offset,
            "clip_frame": int(np.floor(offset * fps + 0.5 + epsilon)),
            "candidate_frame": event["clip_frame"],
            "body_part": event["body_part"],
            "type": event["type"],
            "uses_alternative": index > 0,
        })
    return {"clip_start_seconds": start, "matches": matches}


def calibrate_rhythm(events, beat_numbers, period, fps, *, schedule=None, pattern=None):
    """Fit a shared phase and period within each observed anchor's local bounds."""
    count = len(events)
    centers = np.array([event["center_seconds"] for event in events])
    starts, ends = np.array([anchor_bounds(event) for event in events]).T / fps
    center_weight = np.sqrt([1.0 if event["quality"] == "salient" else FALLBACK_EVIDENCE_WEIGHT for event in events])
    rhythm_weight = np.sqrt(3.0)

    # Unknowns are phase, period and each measured hit time. The targets
    # penalize moving from a hold center or away from the common beat grid.
    matrix = np.zeros((2 * count + 1, count + 2))
    target = np.zeros(2 * count + 1)
    rows = np.arange(count)
    matrix[rows, rows + 2] = center_weight
    target[rows] = center_weight * centers
    matrix[count:2 * count, 0] = -rhythm_weight
    grid_positions = beat_numbers if schedule is None else schedule / period
    matrix[count:2 * count, 1] = -rhythm_weight * grid_positions
    matrix[count + rows, rows + 2] = rhythm_weight
    matrix[-1, 1] = 1
    target[-1] = period

    period_min = max(MIN_BEAT_INTERVAL_S, period - 2 / fps)
    period_max = min(MAX_BEAT_INTERVAL_S, period + 2 / fps)
    fit = lsq_linear(
        matrix, target,
        bounds=(np.r_[-np.inf, period_min, starts], np.r_[np.inf, period_max, ends]),
    )
    if not fit.success:
        raise ValueError(f"Could not calibrate the motion rhythm: {fit.message}")
    phase, period = fit.x[:2]
    adjusted = np.clip(fit.x[2:], starts, ends)
    return [
        {
            **event,
            "clip_frame": int(np.floor(time * fps + 0.5 + 1e-9)),
            "offset_seconds": float(time),
            "rhythm_beat": int(beat),
            "rhythm_grid_seconds": float(phase + period * position),
            **(
                {"rhythm_period_seconds": float(period)}
                if pattern is None
                else {"rhythm_pattern": pattern, "rhythm_mean_period_seconds": float(period)}
            ),
        }
        for event, time, beat, position in zip(events, adjusted, beat_numbers, grid_positions)
    ]


def rhythmic_hits(candidates, fps):
    """Link measured holds into an approximately regular sequence."""
    if len(candidates) < 3:
        return []
    times = np.array([event["offset_seconds"] for event in candidates])
    scores = np.array([event["score"] for event in candidates])
    strong = np.array([event["quality"] == "salient" for event in candidates])
    evidence = 0.7 + 0.3 * scores / scores.max() + 0.15 * strong
    best_score = 0.0
    best_indices = []
    best_steps = []
    for period_frame in np.arange(MIN_BEAT_INTERVAL_S * fps, MAX_BEAT_INTERVAL_S * fps + 0.01, 0.5):
        period = period_frame / fps
        tolerance = min(2 / fps, 0.15 * period)
        totals = evidence.copy()
        predecessor = np.full(len(candidates), -1, dtype=int)
        for j, time in enumerate(times):
            differences = time - times[:j]
            beat_steps = np.rint(differences / period).astype(int)
            errors = np.abs(differences - beat_steps * period)
            options = np.flatnonzero((beat_steps >= 1) & (beat_steps <= 2) & (errors <= tolerance))
            if len(options):
                linking = (
                    totals[options] - 0.25 * errors[options] / tolerance
                    - 0.40 * (beat_steps[options] - 1)
                )
                i = int(options[linking.argmax()])
                totals[j] += float(linking.max())
                predecessor[j] = i

        for last in np.flatnonzero(totals > best_score):
            indices = [int(last)]
            while predecessor[indices[-1]] >= 0:
                indices.append(int(predecessor[indices[-1]]))
            indices.reverse()
            if len(indices) < 3 or strong[indices].sum() < 2:
                continue
            steps = np.rint(np.diff(times[indices]) / period).astype(int)
            if np.count_nonzero(steps == 1) < 2:
                continue
            if totals[last] > best_score:
                best_score, best_indices, best_steps = float(totals[last]), indices, steps

    if not best_indices:
        return []
    period = float(np.median(np.diff(times[best_indices]) / best_steps))
    beat_numbers = np.r_[0, np.cumsum(best_steps)]
    return calibrate_rhythm([candidates[i] for i in best_indices], beat_numbers, period, fps)


def variable_rhythmic_hits(candidates, fps):
    """Test sustained tempo drift or repeated long/short intervals when supported."""
    ranked = sorted(candidates, key=lambda event: (event["quality"] != "salient", -event["score"]))
    events = merge_nearby_events(ranked, MIN_BEAT_INTERVAL_S * 0.85)
    times = np.array([event["center_seconds"] for event in events])
    gaps = np.diff(times)
    breaks = np.flatnonzero((gaps < MIN_BEAT_INTERVAL_S) | (gaps > MAX_BEAT_INTERVAL_S)) + 1
    best = None

    for indices in np.split(np.arange(len(events)), breaks):
        if len(indices) < 5 or sum(events[i]["quality"] == "salient" for i in indices) < 3:
            continue
        intervals = np.diff(times[indices])
        baseline_error = np.std(intervals)
        for pattern, feature in (
            ("tempo_drift", np.linspace(0, 1, len(intervals))),
            ("long_short", np.arange(len(intervals)) % 2),
        ):
            basis = np.column_stack((np.ones(len(intervals)), feature))
            fitted = basis @ np.linalg.lstsq(basis, intervals, rcond=None)[0]
            error = float(np.sqrt(np.mean((fitted - intervals) ** 2)))
            if (
                error > min(0.045, 0.65 * baseline_error)
                or np.ptp(fitted) < 0.08
                or fitted.min() < MIN_BEAT_INTERVAL_S
                or fitted.max() > MAX_BEAT_INTERVAL_S
                or fitted.max() / fitted.min() > 1.8
            ):
                continue
            rank = (len(indices), -error)
            if best is None or rank > best[0]:
                best = rank, indices, fitted, pattern

    if best is None:
        return []
    _, indices, fitted, pattern = best
    return calibrate_rhythm(
        [events[i] for i in indices], np.arange(len(indices)), float(fitted.mean()), fps,
        schedule=np.r_[0, np.cumsum(fitted)], pattern=pattern,
    )


def endpoint_hypotheses(strong, softer, endpoints, fps):
    """Use motion and cadence to suggest plausible locations for the later evidence check."""
    if endpoints:
        strong_candidates = strong + endpoints
        combined = merge_nearby_events(strong_candidates + softer, SAME_ACCENT_S)
        rhythm = rhythmic_hits(combined, fps)
        if rhythm:
            return keep_rhythm_alternatives(rhythm, strong_candidates, fps)
        variable = variable_rhythmic_hits(combined, fps)
        if variable:
            return keep_rhythm_alternatives(variable, strong_candidates, fps)
        holds = merge_nearby_events(strong, MERGE_S)
        independent = holds + endpoints if holds else endpoints + softer[:1]
        return merge_nearby_events(independent, INDEPENDENT_ENDPOINT_DISTANCE_S)
    if not strong:
        return softer[:1]
    return merge_nearby_events(strong, MERGE_S)


def detect_pose_hits(joints, fps=FPS):
    """Find distinct action accents and calibrate their timing when supported."""
    if joints.ndim != 3 or joints.shape[1:] != (24, 3) or not np.isfinite(joints).all():
        raise ValueError("Expected finite SMPL joint positions with shape (frames, 24, 3)")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")

    strong = sorted(pose_arrivals(joints, fps), key=lambda event: -event["score"])
    softer = sorted(pose_arrivals(joints, fps, relaxed=True), key=lambda event: -event["score"])
    candidates = merge_nearby_events(strong + softer, SAME_ACCENT_S)
    rhythm = rhythmic_hits(candidates, fps) or variable_rhythmic_hits(candidates, fps)
    if rhythm:
        return rhythm

    endpoints = sorted(movement_endpoints(joints, fps), key=lambda event: -event["score"])
    proposals = endpoint_hypotheses(strong, softer, endpoints, fps)
    hits = distinct_action_hits(joints, proposals, fps)
    if len(hits) < 3 or any(first == last for first, last in map(anchor_bounds, hits)):
        return hits
    calibrated = rhythmic_hits(hits, fps) or variable_rhythmic_hits(hits, fps)
    return calibrated if len(calibrated) == len(hits) else hits


def with_anchors(record, anchors):
    """Attach detected anchors and their frame numbers in the source sample."""
    for anchor in anchors:
        for event in (anchor, *anchor.get("alternatives", ())):
            event["sample_frame"] = record["start_frame"] + event["clip_frame"]
    return {**record, "fps": FPS, "anchors": anchors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_CURATED_DIR / "clips.jsonl")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_TRAIN_DIR.parent)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--clip-id", nargs="+", help="Selected clip IDs in output order")
    selection.add_argument("--all", action="store_true", help="Process all clips in the selected index")
    parser.add_argument("--motion-only", action="store_true", help="Skip source music beat calibration")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))

    clip_ids = list(dict.fromkeys(args.clip_id or ()))
    wanted = set(clip_ids)
    records = {r["clip_id"]: r for r in iter_clip_index(args.index) if args.all or r["clip_id"] in wanted}
    if missing := wanted.difference(records):
        parser.error(f"Unknown clip IDs: {', '.join(sorted(missing))}")
    if args.output.exists():
        parser.error(f"Choose a new output file: {args.output}")

    train_dir = args.data_root / "train"
    motion = open_motion(train_dir)
    music = None
    if not args.motion_only:
        try:
            music = np.load(train_dir / "music.npy", mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as error:
            parser.error(f"Could not read the source music array: {error}")
        if music.shape != (*motion.shape[:2], ATOMICDANCE_MUSIC_DIM):
            parser.error(f"Expected music.npy aligned with motion.npy and {ATOMICDANCE_MUSIC_DIM} music channels")
    decode = AtomicDanceDecoder(args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "pose_hits.jsonl"
        with staged.open("w", encoding="utf-8") as output:
            for clip_id in records if args.all else clip_ids:
                record = records[clip_id]
                joints = decode(load_clip(motion, record)[0])
                anchors = detect_pose_hits(joints)
                if music is not None:
                    beats = source_beat_frames(music, record)
                    num_frames = len(joints)
                    anchors = calibrate_to_source_beats(anchors, beats, num_frames)
                    record = {**record, "music_beat_frames": beats[(beats >= 0) & (beats < num_frames)].tolist()}
                output.write(json.dumps(with_anchors(record, anchors)) + "\n")
        staged.rename(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
