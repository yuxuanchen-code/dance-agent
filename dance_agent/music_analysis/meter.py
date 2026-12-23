"""Estimate the subdivision pulse before grouping it into beats and bars."""

from dataclasses import dataclass

import math

import numpy as np
from scipy.signal import find_peaks

if __package__:
    from .features import STEP
    from .rhythm import attack_matches
else:
    from features import STEP
    from rhythm import attack_matches


@dataclass
class Subdivision:
    times: np.ndarray
    period: float
    score: float
    offsets: np.ndarray
    power: np.ndarray


def fit_subdivision(attacks, weights, start, end):
    if len(attacks) < 8 or end - start < 2.0:
        return None
    origin = (start + end) / 2
    times = attacks - origin
    weights = np.sqrt(weights)
    periods = np.arange(0.105, 0.351, min(0.0007, 0.012 / (end - start)))
    phases = 2 * np.pi * times / periods[:, None]
    resultant = np.exp(1j * phases) @ weights / weights.sum()
    magnitudes = abs(resultant)
    peaks, _ = find_peaks(np.r_[0, magnitudes, 0])
    best = None
    for index in sorted(peaks - 1, key=lambda i: -magnitudes[i])[:24]:
        period = periods[index]
        phase = np.angle(resultant[index]) * period / (2 * np.pi)
        numbers = np.rint((times - phase) / period)
        errors = times - (phase + period * numbers)
        close = np.abs(errors) <= min(0.038, 0.19 * period)
        if np.count_nonzero(close) < 7 or np.average(close, weights=weights) < 0.45:
            continue
        period, phase = np.polyfit(numbers[close], times[close], 1, w=weights[close])
        if not 0.103 <= period <= 0.355 or np.ptp(numbers[close]) < 7:
            continue
        first = int(np.ceil((start - origin - phase) / period))
        last = int(np.ceil((end - origin - phase) / period))
        grid = phase + origin + period * np.arange(first, last)
        radius = min(0.037, 0.18 * period)
        offsets, power = attack_matches(grid, attacks, weights ** 2, radius)
        errors = (times - phase + period / 2) % period - period / 2
        hit_rate = np.average(np.abs(errors) <= radius, weights=weights)
        occupancy = np.mean(power > 0)
        precision = np.average(np.exp(-0.5 * (errors / (0.60 * radius)) ** 2), weights=weights)
        score = 0.58 * hit_rate + 0.26 * precision + 0.16 * occupancy
        if hit_rate < 0.54 or occupancy < 0.28:
            continue
        if best is None or score > best.score:
            best = Subdivision(grid, float(period), float(score), offsets, power)
    return best


def choose_subdivision(times, loudness, start, end):
    tick = fit_subdivision(times, loudness, start, end)
    # A dense mix may generate a second or weaker peak near many attacks.
    # Try estimating periodicity from the stronger independent transients
    # before assigning the complete attack list back to the grid.
    if tick is None or tick.score < 0.65:
        fit = tick.score if tick is not None else 0
        for threshold in (0.85, 1.05, 1.25):
            keep = loudness >= threshold
            if keep.sum() < max(8, 0.38 * len(times)):
                continue
            alternative = fit_subdivision(times[keep], loudness[keep], start, end)
            if alternative is None:
                continue
            score = alternative.score - 0.12 * (1 - keep.mean())
            if score > fit:
                fit = score
                tick = alternative
        if tick is not None:
            tick.offsets, tick.power = attack_matches(
                tick.times, times, loudness, min(0.037, 0.18 * tick.period),
            )
    return tick


def robust_scale(values):
    low, high = np.quantile(values, [0.08, 0.97])
    if high - low < 0.12:
        return np.full_like(values, 0.5)
    return np.clip((values - low) / (high - low), 0, 1)


def accent_profile(grid, features):
    frames = np.minimum(np.searchsorted(features.time, grid.times), len(features.time) - 1)
    earlier = np.maximum(0, frames - round(0.045 / STEP))
    later = np.minimum(len(features.time) - 1, frames + round(0.025 / STEP))
    bass = np.mean(features.log_mel_db[:7, later] - features.log_mel_db[:7, earlier], axis=0)
    power = 10 ** (features.rms_db / 10)
    energy = np.array([
        np.log10(power[max(0, frame - 1):frame + 7].mean()) for frame in frames
    ])
    accents = 0.40 * robust_scale(grid.power) + 0.38 * robust_scale(energy) + 0.22 * robust_scale(bass)
    return np.where(grid.power > 0, accents, accents * 0.47), energy, bass


def beat_grouping(grid, accents, backend_beats, tempo_locked=False):
    position = np.arange(len(accents))
    options = []
    pace = np.median(np.diff(backend_beats)) if len(backend_beats) > 3 else 0.0
    for step in range(1, 5):
        period = step * grid.period
        if not 0.30 <= period <= 1.04 or (tempo_locked and pace and not 0.91 < period / pace < 1.10):
            continue
        for phase in range(step):
            main = position % step == phase
            if main.sum() < 5:
                continue
            contrast = 0.0 if step == 1 else float(accents[main].mean() - accents[~main].mean())
            if step > 1:
                parts = np.array_split(position, 3)
                agreement = [accents[part[main[part]]].mean() - accents[part[~main[part]]].mean()
                             for part in parts if main[part].any() and (~main[part]).any()]
                contrast = 0.65 * contrast + 0.35 * min(agreement, default=0)
            offsets, _ = attack_matches(backend_beats, grid.times[main], np.ones(main.sum()), 0.065)
            phase_agreement = np.isfinite(offsets).mean() if len(offsets) else 0.0
            tempo_agreement = np.exp(-0.5 * (np.log2(period / pace) / 0.28) ** 2) if pace else 0.0
            comfort = np.exp(-0.5 * (np.log2(period / 0.55) / 0.62) ** 2)
            # The tracker contributes a weak prior; recurring audio accents can override it.
            score = contrast + 0.13 * phase_agreement * tempo_agreement + 0.075 * comfort
            if step > 1:
                score -= 0.025 * (step - 1)
            options.append((score, step, main))
    if not options:
        return None
    best = max(options, key=lambda item: item[0])
    comparable = [item for item in options if pace and 0.85 < item[1] * grid.period / pace < 1.17]
    if comparable and not 0.80 < best[1] * grid.period / pace < 1.24:
        reference = max(comparable, key=lambda item: item[0])
        if best[0] - reference[0] < 0.13:
            best = reference
    if best[0] < 0.095:
        return None
    candidates = {}
    for score, count, _ in sorted(options, key=lambda item: -item[0]):
        candidates.setdefault(count, {
            "subdivisions_per_beat": count, "bpm": round(60 / (count * grid.period), 1),
            "score": round(score, 3),
        })
    return (*best[1:], list(candidates.values()))


def meter_grouping(beats, accents, step, backend_downbeats):
    options = []
    positions = np.arange(len(beats))
    patterns = [("3/4", 3), ("4/4", 4)]
    if step == 3:
        patterns.append(("6/8", 2))
    for label, size in patterns:
        for phase in range(size):
            starts = np.arange(phase, len(beats) - size + 1, size)
            if len(starts) < 3:
                continue
            bars = accents[starts[:, None] + np.arange(size)]
            lead = bars[:, 0] - bars[:, 1:].mean(axis=1)
            repeat = float(np.mean(lead >= 0.075))
            contrast = float(np.median(lead))
            parity = float(np.mean(bars[:, 0]) - np.mean(bars[:, size // 2])) if size == 4 else contrast
            backend = attack_matches(backend_downbeats, beats[positions % size == phase],
                                     np.ones(np.count_nonzero(positions % size == phase)), 0.070)[0]
            agreement = float(np.isfinite(backend).mean()) if len(backend) >= 3 else 0.0
            # Identical beat 1 and beat 3 accents do not establish a four-beat bar.
            if repeat < 0.66 or contrast < 0.10 or parity < 0.07:
                continue
            score = contrast + 0.13 * repeat + 0.09 * agreement
            options.append((score, label, size, phase, len(starts)))
    options.sort(reverse=True)
    if not options:
        return None, []
    score, label, size, phase, count = options[0]
    competitor = options[1][0] if len(options) > 1 else 0.0
    strongest = {}
    for option in options:
        strongest.setdefault(option[1], round(option[0], 3))
    candidates = [{"meter": label, "score": value} for label, value in strongest.items()]
    if score - competitor < 0.075:
        return None, candidates
    return {"meter": label, "beats_per_bar": size, "phase": phase,
            "evidence_bars": count}, candidates


def meter_change(beats, accents, step, backend_downbeats, global_meter, global_options):
    if len(beats) < 21:
        return None
    global_score = global_options[0]["score"] if global_meter and global_options else 0
    best = None
    for cut in range(9, len(beats) - 8):
        before, before_options = meter_grouping(beats[:cut], accents[:cut], step, backend_downbeats)
        after, after_options = meter_grouping(beats[cut:], accents[cut:], step, backend_downbeats)
        if not before or not after or before["meter"] == after["meter"]:
            continue
        if (cut - before["phase"]) % before["beats_per_bar"] or after["phase"] != 0:
            continue
        score = min(before_options[0]["score"], after_options[0]["score"])
        if score >= max(0.43, global_score + 0.07) and (best is None or score > best[0]):
            best = (score, cut, before, before_options, after, after_options)
    return best


def subdivision_rows(grid, accents, main, bars):
    return [{
        "time_seconds": round(float(time), 4), "observed": bool(grid.power[i] > 0),
        "main_beat": bool(main[i]), "downbeat": bool(bars[i]), "strength": round(float(accents[i]), 3),
    } for i, time in enumerate(grid.times)]


def analyze_hierarchy(attacks, weights, features, raw_beats, raw_downbeats, reference_beats,
                      reference_downbeats, boundaries, tempo_locked=False):
    subdivisions, beat_blocks, downbeat_blocks, sections = [], [], [], []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        active = (attacks >= start) & (attacks < end)
        raw = raw_beats[(raw_beats >= start) & (raw_beats < end)]
        ref = reference_beats[(reference_beats >= start) & (reference_beats < end)]
        ref_bars = reference_downbeats[(reference_downbeats >= start) & (reference_downbeats < end)]
        raw_bars = raw_downbeats[(raw_downbeats >= start) & (raw_downbeats < end)]
        times, loudness = attacks[active], weights[active]
        tick = choose_subdivision(times, loudness, start, end)
        partial = False
        meter, options = None, []
        pulse_options = []
        source = "backend"
        step = None
        meter_parts = None
        beats, downbeats = ref, ref_bars
        if tick is not None:
            accents, energy, bass = accent_profile(tick, features)
            group = beat_grouping(tick, accents, raw, tempo_locked)
            main = np.zeros(len(tick.times), dtype=bool)
            bars = main.copy()
            if group is not None:
                step, main, pulse_options = group
                beats = tick.times[main].copy()
                # A clear onset can refine a main beat slightly. Keep silent
                # subdivision slots on the inferred grid.
                offsets = np.nan_to_num(tick.offsets[main], nan=0.0)
                beats = np.clip(beats + np.clip(offsets, -0.025, 0.025), start, np.nextafter(end, start))
                tick.times[main] = beats
                main_salience = 0.82 * robust_scale(energy[main]) + 0.18 * robust_scale(bass[main])
                meter, options = meter_grouping(beats, main_salience, step, raw_bars)
                split = meter_change(beats, main_salience, step, raw_bars, meter, options)
                main_indices = np.flatnonzero(main)
                if split:
                    _, cut, before, before_options, after, after_options = split
                    bars[main_indices[:cut][before["phase"]::before["beats_per_bar"]]] = True
                    bars[main_indices[cut:][after["phase"]::after["beats_per_bar"]]] = True
                    meter_parts = [
                        (start, beats[cut], before, before_options),
                        (beats[cut], end, after, after_options),
                    ]
                elif meter:
                    bars[main_indices[meter["phase"]::meter["beats_per_bar"]]] = True
                elif len(ref_bars) >= 3:
                    # Keep corroborated model downbeats as markers even when
                    # acoustic evidence cannot establish a written meter.
                    offsets, _ = attack_matches(beats, ref_bars, np.ones(len(ref_bars)), 0.070)
                    if np.count_nonzero(np.isfinite(offsets)) >= 0.70 * len(ref_bars):
                        bars[main_indices[np.isfinite(offsets)]] = True
                downbeats = tick.times[bars]
                source = "subdivision"
            subdivisions.extend(subdivision_rows(tick, accents, main, bars))
        elif end - start >= 9:
            # Recover local fine pulses when a single evenly spaced grid is
            # unsupported. Leave the clip's reference main beats intact.
            windows = np.linspace(start, end, 1 + math.ceil((end - start) / 7.3))
            for left, right in zip(windows[:-1], windows[1:]):
                mask = (times >= left) & (times < right)
                local = choose_subdivision(times[mask], loudness[mask], left, right)
                if local is None or local.score < 0.60:
                    continue
                accents, _, _ = accent_profile(local, features)
                empty = np.zeros(len(local.times), dtype=bool)
                subdivisions.extend(subdivision_rows(local, accents, empty, empty))
                partial = True
        for left, right, meter, options in meter_parts or [(start, end, meter, options)]:
            sections.append({
                "start_seconds": round(float(left), 4), "end_seconds": round(float(right), 4),
                "main_beat_source": source, "subdivisions_per_beat": step,
                "subdivision_seconds": round(tick.period, 4) if tick else None,
                "subdivision_fit": round(tick.score, 3) if tick else None,
                "subdivision_scope": "full" if tick else "partial" if partial else None,
                "pulse_candidates": pulse_options,
                "meter": meter["meter"] if meter else None, "beats_per_bar": meter["beats_per_bar"] if meter else None,
                "meter_evidence_bars": meter["evidence_bars"] if meter else None, "meter_candidates": options,
            })
        beat_blocks.append(beats)
        downbeat_blocks.append(downbeats)
    beats = np.concatenate(beat_blocks)
    bars = np.concatenate(downbeat_blocks)
    # Overlapping pulses at a tempo-section border can propose two adjacent
    # main beats. Keep the closer-to-attack candidate (and its bar marker).
    close = np.flatnonzero(np.diff(beats) < 0.15)
    remove = set()
    for i in close:
        offsets, _ = attack_matches(beats[i:i + 2], attacks, weights, 0.080)
        distance = np.nan_to_num(np.abs(offsets), nan=1)
        remove.add(i + int(np.argmax(distance)))
    if remove:
        removed_times = beats[list(remove)]
        bars = bars[~np.isin(bars, removed_times)]
        removed = set(removed_times.round(4).tolist())
        for slot in subdivisions:
            if slot["time_seconds"] in removed:
                slot["main_beat"] = slot["downbeat"] = False
        beats = np.delete(beats, sorted(remove))
    return beats, bars, subdivisions, sections

