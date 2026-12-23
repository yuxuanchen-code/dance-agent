"""Local audio features and explainable choreography event candidates."""

from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks


SAMPLE_RATE = 22050
HOP = 220
FRAME = 2048
MEL_BANDS = 64
STEP = HOP / SAMPLE_RATE


@dataclass
class Features:
    time: np.ndarray
    onset: np.ndarray
    rms_db: np.ndarray
    log_mel_db: np.ndarray
    peaks: np.ndarray


@dataclass
class Candidate:
    frame: int
    kind: str
    label: str
    score: float
    window: tuple[int, int]
    evidence: dict


def extract_features(mono):
    mel = librosa.feature.melspectrogram(
        y=mono, sr=SAMPLE_RATE, n_fft=FRAME, hop_length=HOP,
        n_mels=MEL_BANDS, fmin=30, fmax=10000,
    )
    log_mel = librosa.power_to_db(mel, top_db=80)
    onset = librosa.onset.onset_strength(
        S=log_mel, sr=SAMPLE_RATE, hop_length=HOP, n_fft=FRAME,
    )
    rms = librosa.feature.rms(y=mono, frame_length=FRAME, hop_length=HOP)[0]
    rms_db = 20 * np.log10(np.maximum(rms, 1e-6))
    positive = onset[onset > 0.1]
    scale = float(np.quantile(positive, 0.80)) if positive.size else 0.0
    peaks, _ = find_peaks(
        onset, distance=round(0.07 / STEP), height=max(0.6, 0.32 * scale),
        prominence=max(0.45, 0.18 * scale),
    )
    return Features(np.arange(len(onset)) * STEP, onset, rms_db, log_mel, peaks)


def mean_windows(values, starts, ends):
    total = np.concatenate((np.zeros_like(values[..., :1]), np.cumsum(values, axis=-1)), axis=-1)
    return (total[..., ends] - total[..., starts]) / (ends - starts)


def beat_context(times, beats):
    intervals = np.diff(beats)
    usable = (intervals >= 0.23) & (intervals <= 1.3)
    if not usable.any():
        return np.full(len(times), 0.5), None
    midpoints = (beats[:-1] + beats[1:]) / 2
    # Smooth abrupt tracking errors while still following local tempo changes.
    midpoints = midpoints[usable]
    intervals = intervals[usable]
    periods = np.array([
        np.median(intervals[np.abs(midpoints - midpoint) <= 2])
        for midpoint in midpoints
    ])
    return np.interp(times, midpoints, periods), float(60 / np.median(intervals))


def accents(features, widths):
    peaks = features.peaks
    for frame in peaks:
        width = widths[frame]
        left = max(0, frame - 2 * width)
        right = min(len(features.time), frame + 2 * width + 1)
        neighbors = peaks[(peaks >= left) & (peaks < right) & (peaks != frame)]
        if not neighbors.size:
            continue
        baseline = float(np.median(features.onset[neighbors]))
        strength = float(features.onset[frame])
        ratio = strength / max(baseline, 0.5)
        if ratio >= 1.55 and strength - baseline >= 1.0:
            yield Candidate(frame, "accent", "突出重音", min(0.87, 0.52 + 0.17 * (ratio - 1.55)),
                            (left, right), {"onset_strength": strength,
                                            "nearby_peak_median": baseline, "ratio": ratio})


def rhythm_patterns(features, beats, fallback=False):
    if len(beats) < 5:
        return
    peak_times = features.time[features.peaks]
    peak_strengths = features.onset[features.peaks]
    profiles = []
    hit_indices = []
    for first, middle, last in zip(beats[:-2], beats[1:-1], beats[2:]):
        start, end = np.searchsorted(peak_times, [first, last])
        phase = np.interp(peak_times[start:end], [first, middle, last], [0, 1, 2])
        profile, _ = np.histogram(
            phase, bins=8, range=(0, 2), weights=peak_strengths[start:end],
        )
        profile = np.convolve(profile, [0.17, 0.66, 0.17], mode="same")
        profiles.append(profile / max(float(profile.sum()), 1e-6))
        hit_indices.append((start, end))

    if fallback:
        typical = np.mean(profiles, axis=0)
    for index in range(len(profiles)):
        if not fallback and index < 2:
            continue
        start, end = hit_indices[index]
        if end - start < 2 or not 0.46 <= beats[index + 2] - beats[index] <= 2.6:
            continue
        reference = typical if fallback else profiles[index - 2]
        distance = float(np.abs(profiles[index] - reference).sum() / 2)
        if fallback:
            repeated = sum(
                abs(other - index) >= 2 and np.abs(profile - profiles[index]).sum() / 2 < 0.28
                for other, profile in enumerate(profiles)
            )
            if repeated < 2 or distance > 0.4:
                continue
        elif distance < 0.43 or hit_indices[index - 2][1] - hit_indices[index - 2][0] < 2:
            continue
        frame = int(features.peaks[start + np.argmax(peak_strengths[start:end])])
        left, right = np.searchsorted(features.time, [beats[max(0, index - 2)], beats[index + 2]])
        evidence = {"profile": profiles[index].tolist(), "reference_profile": reference.tolist(),
                    "profile_distance": distance}
        if fallback:
            evidence["similar_nonoverlapping_windows"] = int(repeated)
        yield Candidate(
            frame, "representative_rhythm" if fallback else "rhythm_pattern",
            "代表性重复节奏" if fallback else "起音分布变化",
            0.35 - 0.15 * distance if fallback else min(0.75, 0.49 + 0.30 * (distance - 0.43)),
            (int(left), int(right)), evidence,
        )


def detect_rhythm_pattern_changes(features, beats):
    """Find boundaries between distinct, recurring beat-normalized rhythms."""
    if len(beats) < 9:
        return []

    bins = 12
    beat_count = len(beats) - 1
    peak_times = features.time[features.peaks]
    # Include a small lead-in for attacks just before a measured main beat.
    first_period = beats[1] - beats[0]
    valid = (peak_times > beats[0] - first_period / (2 * bins)) & (peak_times < beats[-1])
    peak_times = peak_times[valid]
    if not len(peak_times):
        return []
    strengths = features.onset[features.peaks[valid]]
    phase = np.interp(peak_times, beats, np.arange(len(beats)))
    position = np.rint(phase * bins).astype(int)
    inside = (position >= 0) & (position < beat_count * bins)
    position = position[inside]
    # Cap salience so one very loud hit cannot dominate a multi-beat pattern.
    weights = 0.7 + 0.3 * np.clip(strengths[inside] / max(float(np.median(strengths)), 0.1), 0.5, 1.5)
    accents = np.bincount(position, weights=weights, minlength=beat_count * bins).reshape(-1, bins)
    hits = np.bincount(position // bins, minlength=beat_count)
    gaps = np.diff(beats)
    candidates = []

    def profile(cycles):
        # Normalize each cycle independently, with light circular smoothing
        # so small phase jitter does not look like a change in rhythm.
        smoothed = 0.72 * cycles + 0.14 * (np.roll(cycles, 1, axis=1) + np.roll(cycles, -1, axis=1))
        return smoothed / np.maximum(smoothed.sum(axis=1, keepdims=True), 1e-8)

    def distance(before, after):
        return np.abs(before - after).sum(axis=-1) / 2

    for span in (1, 2, 4):
        repeats = {1: 4, 2: 3, 4: 2}[span]
        width = span * repeats
        for cut in range(width, beat_count - width + 1):
            start, end = cut - width, cut + width
            period = np.median(gaps[start:end])
            if period < 0.23 or period > 1.3 or np.any(
                (gaps[start:end] < 0.63 * period) | (gaps[start:end] > 1.55 * period)
            ):
                continue

            before_hits = hits[start:cut].reshape(repeats, span).sum(axis=1)
            after_hits = hits[cut:end].reshape(repeats, span).sum(axis=1)
            old_density, new_density = np.median(before_hits) / span, np.median(after_hits) / span
            if min(old_density, new_density) < 0.75 or min(before_hits.min(), after_hits.min()) == 0:
                continue
            old = profile(accents[start:cut].reshape(repeats, -1))
            new = profile(accents[cut:end].reshape(repeats, -1))
            old_mean, new_mean = old.mean(axis=0), new.mean(axis=0)
            old_variation = float(distance(old, old_mean).max())
            new_variation = float(distance(new, new_mean).max())
            variation = max(old_variation, new_variation)
            if variation > 0.24:
                continue
            contrast = float(distance(old_mean, new_mean))
            # Discount a one-bin timing shift, which can come from a slightly
            # displaced beat grid rather than a new pattern.
            phase_robust_contrast = min(contrast, *(
                float(distance(old_mean, np.roll(new_mean, shift))) + 0.16 for shift in (-1, 1)
            ))
            # Each new cycle must resemble the new pattern more than the old
            # one, with the same check applied to each old cycle.
            separation = min(
                float((distance(new, old_mean) - distance(new, new_mean)).min()),
                float((distance(old, new_mean) - distance(old, old_mean)).min()),
            )
            if phase_robust_contrast < 0.38 or separation < 0.18:
                continue
            density_change = abs(new_density - old_density)
            score = 0.66 * phase_robust_contrast + 0.24 * separation + 0.10 * min(1.0, density_change)
            if score < 0.35:
                continue
            time = float(beats[cut])
            candidates.append({
                "type": "rhythm_pattern_change", "label": "明显节奏型变化",
                "time_seconds": round(time, 4),
                "score": round(score, 3), "profile_distance": round(contrast, 3),
                "pattern_beats": span, "supporting_beats_per_side": width,
                "before_onsets_per_beat": round(float(old_density), 2),
                "after_onsets_per_beat": round(float(new_density), 2),
                "analysis_window_seconds": [round(float(beats[start]), 4), round(float(beats[end]), 4)],
                "before_profile": old_mean.round(3).tolist(), "after_profile": new_mean.round(3).tolist(),
            })

    selected = []
    for candidate in sorted(candidates, key=lambda item: (-item["score"], item["pattern_beats"])):
        if all(abs(candidate["time_seconds"] - other["time_seconds"]) >= 2.25 for other in selected):
            selected.append(candidate)
    return sorted(selected, key=lambda item: item["time_seconds"])


def pauses(features, widths, hits):
    rms = uniform_filter1d(features.rms_db, size=round(0.09 / STEP))
    local_high = maximum_filter1d(rms, size=round(2.6 / STEP), mode="nearest")
    boundaries = np.flatnonzero(np.diff((rms < local_high - 8).astype(np.int8), prepend=0, append=0))
    starts, ends = boundaries[::2], boundaries[1::2]
    lengths = ends - starts
    long_enough = lengths >= np.maximum(round(0.22 / STEP), 0.65 * widths[starts])
    starts, ends, lengths = starts[long_enough], ends[long_enough], lengths[long_enough]
    regular_gaps = set()
    for index in range(1, len(starts) - 1):
        width = widths[starts[index]]
        before, after = np.diff(starts[index - 1:index + 2])
        nearby_lengths = lengths[index - 1:index + 2]
        if (max(before, after) <= 4 * width
                and abs(before - after) <= 0.25 * width
                and np.ptp(nearby_lengths) <= 0.25 * width):
            # A gap recurring in a steady pattern is part of the local rhythm.
            regular_gaps.update((index - 1, index, index + 1))
    for index, (start, end) in enumerate(zip(starts, ends)):
        if index in regular_gaps:
            continue
        width = int(widths[start])
        left, right = max(0, start - width), min(len(rms), end + width)
        quiet_length = end - start
        quiet_db = float(rms[start:end].mean())
        quiet_density = float(hits[start:end].sum() / (quiet_length * STEP))
        for frame, a, b, kind, label in (
            (start, left, start, "pause", "进入停顿"),
            (end, end, right, "reentry", "停顿后重新进入"),
        ):
            if b - a < width * 0.6 or (kind == "reentry" and start == 0):
                continue
            db = float(rms[a:b].mean())
            density = float(hits[a:b].sum() / ((b - a) * STEP))
            if db - quiet_db < 7 or density <= 0 or quiet_density > 0.55 * density:
                continue
            aligned_onset = False
            if kind == "reentry":
                nearby = features.peaks[(features.peaks >= end - round(0.04 / STEP))
                                        & (features.peaks <= end + round(0.13 / STEP))]
                if nearby.size:
                    frame = int(nearby[np.argmax(features.onset[nearby])])
                    aligned_onset = True
            energy_evidence = min(1.0, (db - quiet_db - 7) / 18)
            onset_evidence = 1 - quiet_density / (0.55 * density)
            score = 0.68 + 0.17 * energy_evidence + 0.10 * onset_evidence + 0.035 * aligned_onset
            yield Candidate(frame, kind, label, score, (left, right), {
                "quiet_start_seconds": start * STEP, "quiet_end_seconds": end * STEP,
                "quiet_rms_dbfs": quiet_db, "active_rms_dbfs": db,
                "quiet_onsets_per_second": quiet_density, "active_onsets_per_second": density,
            })


def sustained_changes(features, widths, hits):
    frames = np.arange(len(features.time))
    valid = (frames >= widths) & (frames + 2 * widths <= len(frames))
    frames, width = frames[valid], widths[valid]
    if not len(frames):
        return
    # Remove broadband gain from log-Mel so the spectrum and RMS are separate signals.
    shape = features.log_mel_db - features.log_mel_db.mean(axis=0)
    values = np.vstack((features.rms_db, hits / STEP, shape))
    before = mean_windows(values, frames - width, frames)
    after = mean_windows(values, frames, frames + width)
    follow = mean_windows(values, frames + width, frames + 2 * width)

    def distances(other):
        delta = other - before
        spectral = np.sqrt(np.mean(delta[2:] ** 2, axis=0))
        return np.array([np.abs(delta[0]) / 5, np.abs(delta[1]) / 3, spectral / 5])

    first, later = distances(after), distances(follow)
    retained = np.minimum(first, later)
    same_direction = (after[:2] - before[:2]) * (follow[:2] - before[:2]) > 0
    retained[:2] *= same_direction
    spectral_alignment = np.mean((after[2:] - before[2:]) * (follow[2:] - before[2:]), axis=0)
    retained[2] *= spectral_alignment >= 0.5 * (first[2] * later[2] * 25)
    agreement = np.sum(retained >= 1.0, axis=0)
    # Reject transients within otherwise similar windows and changes near silence.
    strength = 0.6 * np.max(retained, axis=0) + 0.4 * np.median(retained, axis=0)
    strength[(agreement < 2) & (retained[2] < 1.7)] = 0
    strength[np.maximum.reduce([before[0], after[0], follow[0]]) < -55] = 0
    # Sustained texture requires more than one onset on each active side, or a
    # clear spectral shift in sustained sounds with no detectable attacks.
    transient = np.logical_or.reduce([
        (density * width * STEP > 0.5) & (density * width * STEP < 1.5)
        for density in (before[1], after[1], follow[1])
    ])
    strength[transient & (retained[2] < 1.0)] = 0
    for index in find_peaks(
        np.pad(strength, 1), height=0.75, prominence=0.15, distance=round(0.3 / STEP),
    )[0] - 1:
        frame, w = int(frames[index]), int(width[index])
        yield Candidate(frame, "sustained_change", "持续的声音层次变化",
                        min(0.93, 0.56 + 0.13 * (strength[index] - 0.75) + 0.035 * agreement[index]),
                        (frame - w, frame + 2 * w), {
                            "beat_window_seconds": w * STEP,
                            "rms_dbfs": [float(part[0, index]) for part in (before, after, follow)],
                            "onsets_per_second": [float(part[1, index]) for part in (before, after, follow)],
                            "log_mel_shape_delta_db": [float(first[2, index] * 5),
                                                       float(later[2, index] * 5)],
                            "agreeing_signals": int(agreement[index]),
                        })


def merge_candidates(candidates, widths):
    groups = []
    for candidate in sorted(candidates, key=lambda item: -item.score):
        # Keep the two edges of a pause distinct, even for a short pause.
        merge_with = next((group for group in groups
                           if abs(group[0].frame - candidate.frame) <= min(
                               round(0.25 / STEP), 0.4 * widths[group[0].frame])
                           and {group[0].kind, candidate.kind} != {"pause", "reentry"}), None)
        if merge_with is None:
            groups.append([candidate])
        else:
            merge_with.append(candidate)
    return sorted(groups, key=lambda group: group[0].frame)


def select_candidates(groups, duration, limit, spacing, edge_margin):
    """Maximize total event score subject to count, edge and spacing constraints."""
    if not groups or limit == 0:
        return set()
    times = np.array([group[0].frame * STEP for group in groups])
    limit = min(limit, len(groups))
    previous = np.minimum(np.searchsorted(times, times - spacing + 1e-9, side="right"),
                          np.arange(len(groups)))
    scores = np.zeros((len(groups) + 1, limit + 1))
    take = np.zeros_like(scores, dtype=bool)
    for index, group in enumerate(groups):
        scores[index + 1] = scores[index]
        if not edge_margin <= times[index] <= duration - edge_margin:
            continue
        option = scores[previous[index], :-1] + group[0].score
        take[index + 1, 1:] = option > scores[index, 1:]
        scores[index + 1, 1:] = np.maximum(option, scores[index, 1:])
    selected = set()
    index, remaining = len(groups), limit
    while index and remaining:
        if take[index, remaining]:
            selected.add(index - 1)
            index = previous[index - 1]
            remaining -= 1
        else:
            index -= 1
    return selected


def analyze_events(features, beats, duration, limit, spacing, edge_margin):
    periods, bpm = beat_context(features.time, beats)
    widths = np.maximum(1, np.rint(periods / STEP).astype(int))
    hits = np.zeros(len(features.time))
    hits[features.peaks] = 1
    candidates = [
        *accents(features, widths), *rhythm_patterns(features, beats),
        *pauses(features, widths, hits), *sustained_changes(features, widths, hits),
    ]
    groups = merge_candidates(candidates, widths)
    selected = select_candidates(groups, duration, limit, spacing, edge_margin)
    if not selected and limit:
        fallback = [
            candidate for candidate in rhythm_patterns(features, beats, fallback=True)
            if edge_margin <= candidate.frame * STEP <= duration - edge_margin
        ]
        if fallback:
            representative = max(
                fallback, key=lambda item: (item.score, -abs(item.frame * STEP - duration / 2)),
            )
            groups = merge_candidates(candidates + [representative], widths)
            selected = select_candidates(groups, duration, 1, spacing, edge_margin)
    events = []
    for index, group in enumerate(groups):
        event = group[0]
        # Give downstream matching two beats on either side, even when the
        # detection window itself was shorter.
        width = 2 * widths[event.frame]
        nearby = features.peaks[np.abs(features.peaks - event.frame) <= width]
        strength_max = max(float(features.onset[nearby].max()), 1e-6) if nearby.size else 1.0
        events.append({
            "time_seconds": round(event.frame * STEP, 4),
            "type": event.kind, "label": event.label, "score": round(event.score, 3),
            "selected": index in selected, "local_beat_seconds": round(float(periods[event.frame]), 4),
            "analysis_window_seconds": [
                round(min(item.window[0] for item in group) * STEP, 4),
                round(min(duration, max(item.window[1] for item in group) * STEP), 4),
            ],
            "evidence": [{
                "type": item.kind, "label": item.label, "time_seconds": round(item.frame * STEP, 4),
                **item.evidence,
            } for item in group],
            "nearby_onsets": [{
                "offset_seconds": round((int(frame) - event.frame) * STEP, 4),
                "relative_strength": round(float(features.onset[frame]) / strength_max, 3),
            } for frame in nearby],
        })
    return bpm, events

