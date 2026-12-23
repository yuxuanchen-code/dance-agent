"""Beat alignment, relative accents and changes in tempo or meter."""

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

if __package__:
    from .features import HOP, SAMPLE_RATE, STEP
else:
    from features import HOP, SAMPLE_RATE, STEP


ATTACK_HOP = 110
ATTACK_STEP = ATTACK_HOP / SAMPLE_RATE


def percussive_attacks(mono):
    """Measure short spectral attacks independently of the tracker envelope."""
    spectrum = np.abs(librosa.stft(mono, n_fft=512, hop_length=ATTACK_HOP))
    flux = np.maximum(np.diff(np.log1p(10 * spectrum), axis=1, prepend=0), 0)
    # Bass helps distinguish the pulse from a louder off-beat hi-hat or vocal.
    low = flux[1:9].mean(axis=0)
    broad = flux[1:].mean(axis=0)
    blend = 0.55 * low + 0.45 * broad
    scale = np.quantile(blend[blend > 0.005], 0.80) if np.any(blend > 0.005) else 0
    if scale <= 0:
        return np.array([]), np.array([])
    peaks, _ = find_peaks(blend, height=0.34 * scale, prominence=0.22 * scale,
                         distance=round(0.06 / ATTACK_STEP))
    # Move from the flux maximum towards the leading edge, capped at 15 ms.
    # The short centered window begins to see an attack just before its center.
    edges = []
    for peak in peaks:
        edge = int(peak)
        while edge > max(0, peak - 3) and blend[edge - 1] > 0.4 * blend[peak]:
            edge -= 1
        edges.append((0.5 * (edge + peak) + 1) * ATTACK_STEP)
    return np.array(edges), np.clip(blend[peaks] / scale, 0.15, 2.5)


def attack_matches(beats, attacks, weights, radius):
    if not len(attacks) or not len(beats):
        return np.full(len(beats), np.nan), np.zeros(len(beats))
    indexes = np.searchsorted(attacks, beats)
    left = np.maximum(0, indexes - 1)
    right = np.minimum(indexes, len(attacks) - 1)
    closest = np.where(np.abs(attacks[left] - beats) <= np.abs(attacks[right] - beats), left, right)
    offsets = attacks[closest] - beats
    near = np.abs(offsets) <= radius
    return np.where(near, offsets, np.nan), np.where(near, weights[closest], 0)


def beats_at_known_tempo(attacks, weights, bpm, duration):
    """Use an externally supported tempo while estimating phase from audio."""
    if len(attacks) < 4:
        return None
    period = 60 / bpm
    slots = np.arange(0.0, period, ATTACK_STEP)
    errors = (attacks[None, :] - slots[:, None] + period / 2) % period - period / 2
    votes = np.exp(-0.5 * (errors / 0.022) ** 2) @ weights / weights.sum()
    best = int(np.argmax(votes))
    offsets = errors[best]
    close = np.abs(offsets) < 0.045
    if np.count_nonzero(close) < 4 or votes[best] < 0.13:
        return None
    phase = (slots[best] + np.average(offsets[close], weights=weights[close])) % period
    return np.arange(phase, duration, period)


def align_beats(raw, attacks, weights, duration):
    adjusted = raw.copy()
    global_shift = 0.0
    if len(raw) >= 4 and len(attacks):
        intervals = np.diff(raw)
        period = np.median(intervals)
        radius = min(0.23, 0.43 * period)
        shifts = np.arange(-int(radius / ATTACK_STEP), int(radius / ATTACK_STEP) + 1) * ATTACK_STEP
        scores, support = [], []
        for shift in shifts:
            offsets, strength = attack_matches(raw + shift, attacks, weights, 0.055)
            distances = np.nan_to_num(offsets, nan=0.055)
            scores.append(np.mean(np.sqrt(strength) * np.exp(-0.5 * (distances / 0.022) ** 2)))
            support.append(np.count_nonzero(strength >= 0.45))
        neutral = len(shifts) // 2
        best = int(np.argmax(np.asarray(scores) - 0.035 * np.abs(shifts) / max(radius, 0.001)))
        runner_up = max((score for shift, score in zip(shifts, scores)
                         if abs(shift - shifts[best]) > 0.065), default=0)
        if (abs(shifts[best]) >= 0.012 and support[best] >= max(4, 0.42 * len(raw))
                and scores[best] > scores[neutral] + 0.09
                and scores[best] >= 1.12 * runner_up):
            global_shift = float(shifts[best])
        adjusted += global_shift

    offsets, power = attack_matches(adjusted, attacks, weights, 0.058)
    for i, (offset, strength) in enumerate(zip(offsets, power)):
        if strength < 0.48 or not np.isfinite(offset):
            continue
        # A beat can remain in the grid through a rest or a syncopated hit.
        change = float(np.clip(offset, -0.042, 0.042))
        gaps = []
        if i > 0:
            gaps.append(raw[i] - raw[i - 1])
        if i + 1 < len(raw):
            gaps.append(raw[i + 1] - raw[i])
        if gaps:
            change = float(np.clip(change, -0.16 * min(gaps), 0.16 * min(gaps)))
        adjusted[i] += change

    # Leave an edge beat at its original time if moving it would exit the clip
    # or change its order relative to its neighbor.
    for i, time in enumerate(adjusted):
        if time < 0 or time >= duration:
            adjusted[i] = raw[i]
    if np.any(np.diff(adjusted) <= 0):
        adjusted = raw.copy()
        global_shift = 0.0

    def coverage(values):
        _, power = attack_matches(values, attacks, weights, 0.045)
        return round(float(np.mean(power >= 0.48)), 3) if len(values) else None

    return adjusted, {
        "global_shift_seconds": round(global_shift, 4),
        "adjusted_beats": int(np.count_nonzero(np.abs(adjusted - raw) >= 0.005)),
        "attack_match_before": coverage(raw),
        "attack_match_after": coverage(adjusted),
    }


def pulse_correlation(values, lags):
    values = np.maximum(values, 0)
    if np.max(values, initial=0) <= 0:
        return np.zeros(len(lags))
    result = np.zeros(len(lags))
    for index, lag in enumerate(lags):
        if lag * 3 > len(values):
            continue
        first, second = values[:-lag], values[lag:]
        energy = np.linalg.norm(first) * np.linalg.norm(second)
        if energy > 0:
            result[index] = first @ second / energy
    return result


def fallback_beats(onset):
    """Start from the full-clip pulse and split only with clear local evidence."""
    params = {"sr": SAMPLE_RATE, "hop_length": HOP, "trim": False}
    if not np.any(onset > 0):
        return np.array([])
    _, base = librosa.beat.beat_track(onset_envelope=onset, **params)
    if len(base) < 5:
        return base * STEP
    reference = np.median(np.diff(base))
    lags = np.arange(round(0.30 / STEP), round(1.08 / STEP) + 1)
    prior = np.exp(-0.5 * (np.log2(lags / reference) / 0.55) ** 2)
    scale = max(float(np.quantile(onset, 0.9)), 1.0)
    evidence = gaussian_filter1d(np.clip(onset / scale, 0, 2), 1)
    half_min = round(4.0 / STEP)
    max_window = round(5.5 / STEP)
    stride = round(0.25 / STEP)

    def locate_split(start, end):
        best = None
        for split in range(start + half_min, end - half_min + 1, stride):
            before = pulse_correlation(evidence[max(start, split - max_window):split], lags) * prior
            after = pulse_correlation(evidence[split:min(end, split + max_window)], lags) * prior
            i, j = int(np.argmax(before)), int(np.argmax(after))
            ratio = max(lags[i], lags[j]) / min(lags[i], lags[j])
            gain = before[i] + after[j] - np.max(before + after)
            if not (1.16 <= ratio <= 1.8 and min(before[i], after[j]) >= 0.32 and gain >= 0.19):
                continue
            # Long windows identify the speeds. Short windows place their
            # boundary without reading nearly an entire beat sequence ahead.
            nearby = max(round(2.25 / STEP), 4 * max(lags[i], lags[j]))
            pair = lags[[i, j]]
            left = pulse_correlation(evidence[max(start, split - nearby):split], pair)
            right = pulse_correlation(evidence[split:min(end, split + nearby)], pair)
            if left[0] - left[1] < 0.08 or right[1] - right[0] < 0.08:
                continue
            score = gain + left[0] - left[1] + right[1] - right[0]
            if best is None or score > best[0]:
                best = (score, split, int(lags[i]), int(lags[j]))
        return best

    def track(start, end, period):
        split = locate_split(start, end)
        if split is None:
            if period is None:
                return base
            _, frames = librosa.beat.beat_track(
                onset_envelope=onset[start:end], bpm=60 / (period * STEP), **params,
            )
            return start + frames
        _, cut, old, new = split
        before = track(start, cut, old)
        after = track(cut, end, new)
        if len(before) and len(after) and after[0] - before[-1] < 0.55 * min(old, new):
            if evidence[before[-1]] >= evidence[after[0]]:
                after = after[1:]
            else:
                before = before[:-1]
        bridge = np.array([], dtype=int)
        if len(before) and len(after):
            predicted_before = before[-1] + old
            predicted_after = after[0] - new
            # When both tempi predict the same missing boundary beat, keep it
            # only if there is a nearby attack to support it.
            if abs(predicted_before - predicted_after) <= round(0.075 / STEP):
                center = (predicted_before + predicted_after) // 2
                radius = round(0.055 / STEP)
                left = max(before[-1] + 1, center - radius)
                right = min(after[0], center + radius + 1)
                if left < right:
                    peak = left + int(np.argmax(evidence[left:right]))
                    if evidence[peak] >= 0.55:
                        bridge = np.array([peak])
        return np.concatenate((before, bridge, after))

    return track(0, len(onset), None) * STEP


def downbeat_indices(beats, downbeats):
    if not len(downbeats) or not len(beats):
        return np.array([], dtype=int)
    offsets, matched = attack_matches(downbeats, beats, np.ones(len(beats)), 0.095)
    return np.unique(np.searchsorted(beats, (downbeats + offsets)[matched > 0] - 1e-8))


def describe_beats(beats, raw, bar_indexes, attacks, weights, features):
    offsets, attack_power = attack_matches(beats, attacks, weights, 0.085)
    rms_power = 10 ** (features.rms_db / 10)
    levels = np.array([
        10 * np.log10(np.mean(rms_power[max(0, frame - 2):frame + 10]))
        for frame in np.minimum(np.searchsorted(features.time, beats), len(features.time) - 1)
    ])
    bars = set(bar_indexes.tolist())
    raw_offsets, _ = attack_matches(beats, raw, np.ones(len(raw)), 0.18)
    grid = []
    for i, time in enumerate(beats):
        local = slice(max(0, i - 4), i + 5)
        reference_attack = max(0.60, float(np.median(attack_power[local])))
        reference_level = np.mean(np.quantile(levels[local], [0.25, 0.75]))
        attack_ratio = attack_power[i] / reference_attack
        relative_db = levels[i] - reference_level
        score = float(np.clip(0.45 + 0.30 * (attack_ratio - 1) + 0.045 * relative_db, 0, 1))
        level = "strong" if score >= 0.65 else "weak" if score <= 0.30 else "medium"
        grid.append({
            "index": i + 1, "time_seconds": round(float(time), 4),
            "raw_time_seconds": round(float(time + raw_offsets[i]), 4)
            if np.isfinite(raw_offsets[i]) else None,
            "strength": round(score, 3), "accent": level, "downbeat": i in bars,
            "relative_rms_db": round(float(relative_db), 2),
            "attack_offset_seconds": round(float(offsets[i]), 4) if np.isfinite(offsets[i]) else None,
        })
    return grid


def detect_transitions(beats, bar_indexes, grid):
    gaps = np.diff(beats)
    hits = np.array([beat["attack_offset_seconds"] is not None
                     and abs(beat["attack_offset_seconds"]) <= 0.065 for beat in grid])
    candidates = []
    width = 4
    for i in range(width, len(beats) - width):
        after = gaps[i:i + width]
        new = np.median(after)
        for bridge in range(2):
            left = i - width - bridge
            if left < 0:
                continue
            before = gaps[left:i - bridge]
            old = np.median(before)
            if min(old, new) < 0.24 or max(old, new) > 1.3:
                continue
            if min(hits[left:i - bridge].sum(), hits[i + 1:i + width + 1].sum()) < 3:
                continue
            delta = abs(np.log(new / old))
            if delta < np.log(1.15) or delta > np.log(1.8):
                continue
            spread = max(np.max(np.abs(before / old - 1)), np.max(np.abs(after / new - 1)))
            if spread > 0.15:
                continue
            candidates.append((delta - spread - 0.04 * bridge, i, {
                "type": "tempo_change", "label": "速度变化", "time_seconds": round(float(beats[i]), 4),
                "before_bpm": round(60 / old, 1), "after_bpm": round(60 / new, 1),
                "supporting_intervals_per_side": width,
            }))
    tempo_changes = []
    accepted = []
    for _, i, change in sorted(candidates, key=lambda item: -item[0]):
        if all(abs(i - other) >= width for other in accepted):
            accepted.append(i)
            tempo_changes.append(change)

    meter_changes = []
    bar_lengths = np.diff(bar_indexes)
    for i in range(2, len(bar_lengths) - 1):
        old, new = bar_lengths[i - 1], bar_lengths[i]
        if 2 <= min(old, new) < max(old, new) <= 9 and old == bar_lengths[i - 2] and new == bar_lengths[i + 1]:
            meter_changes.append({
                "type": "meter_change", "label": "每小节拍数变化",
                "time_seconds": round(float(beats[bar_indexes[i]]), 4),
                "before_beats_per_bar": int(old), "after_beats_per_bar": int(new),
                "supporting_bars_per_side": 2,
            })
    return sorted(tempo_changes + meter_changes, key=lambda item: item["time_seconds"])


def mix_clicks(audio, grid):
    clicks = np.zeros(len(audio), dtype=np.float32)
    length = round(0.030 * SAMPLE_RATE)
    t = np.arange(length) / SAMPLE_RATE
    envelope = np.exp(-t / 0.006) * np.minimum(t / 0.001, 1)
    normal = np.sin(2 * np.pi * 1175 * t) * envelope
    first = np.sin(2 * np.pi * 1760 * t) * envelope
    subdivision = np.sin(2 * np.pi * 810 * t) * envelope
    for beat in grid:
        start = round(beat["time_seconds"] * SAMPLE_RATE)
        count = min(length, len(audio) - start)
        if count > 0:
            if not beat.get("main_beat", True):
                tone, gain = subdivision, 0.08 + 0.06 * beat["strength"]
            else:
                tone = first if beat["downbeat"] else normal
                gain = 0.13 + 0.12 * beat["strength"]
            clicks[start:start + count] += gain * tone[:count]
    return np.clip(0.79 * audio + clicks[:, None], -1, 1)

