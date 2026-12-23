"""Generate a local audition report and per-clip music analysis."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

if __package__:
    from .features import (FRAME, HOP, MEL_BANDS, SAMPLE_RATE, analyze_events,
                           detect_rhythm_pattern_changes, extract_features)
    from .meter import analyze_hierarchy
    from .rhythm import (align_beats, beats_at_known_tempo, describe_beats, detect_transitions, downbeat_indices,
                         fallback_beats, mix_clicks, percussive_attacks)
else:
    from features import (FRAME, HOP, MEL_BANDS, SAMPLE_RATE, analyze_events,
                          detect_rhythm_pattern_changes, extract_features)
    from meter import analyze_hierarchy
    from rhythm import (align_beats, beats_at_known_tempo, describe_beats, detect_transitions, downbeat_indices,
                        fallback_beats, mix_clicks, percussive_attacks)


HERE = Path(__file__).resolve().parent
# Keep the complete analysis in analysis.json. The page embeds the fields it renders.
REPORT_FIELDS = (
    "name", "source", "source_start_seconds", "duration_seconds", "track_meter", "beat_backend",
    "tempo_bpm", "beats_seconds", "downbeats_seconds", "raw_beats_seconds", "beat_grid",
    "subbeats", "meter_sections", "detected_attack_seconds", "rhythm_transitions", "events",
)


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("需要有限的非负数")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path, help="一个或多个音频文件")
    parser.add_argument("--start", type=nonnegative, help="各输入片段的源文件起点，秒")
    parser.add_argument("--duration", type=nonnegative, help="各输入片段的最长时长，秒")
    parser.add_argument("--output", type=Path, required=True, help="报告输出目录")
    parser.add_argument("--max-events", type=int, default=3, help="每段最多推荐的事件数")
    parser.add_argument("--spacing", type=nonnegative, default=2.5, help="推荐事件之间最短秒数")
    parser.add_argument("--edge-margin", type=nonnegative, default=1.0, help="推荐时避开片段两端的秒数")
    parser.add_argument("--backend", choices=["beat-this", "librosa"], default="librosa")
    parser.add_argument("--reference-bpm", type=nonnegative, help="librosa 模式下已知的参考 BPM")
    parser.add_argument("--checkpoint", default="final0", help="Beat This 权重名称或本地文件")
    parser.add_argument("--device", default="cpu", help="Beat This 推理设备，例如 cuda:0")
    args = parser.parse_args()
    if args.duration == 0 or args.max_events < 0:
        parser.error("--duration 需要大于 0，--max-events 需要大于等于 0")
    if args.reference_bpm is not None and (args.backend != "librosa" or args.reference_bpm == 0):
        parser.error("--reference-bpm 只用于自定义音频的 librosa 后端，且必须大于 0")
    return args


def decode(path, start, duration):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(path), "-map", "0:a:0"]
    if duration is not None:
        command += ["-t", str(duration)]
    command += ["-ar", str(SAMPLE_RATE), "-ac", "2", "-f", "f32le", "pipe:1"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise ValueError(f"{path} 解码失败：{result.stderr.decode(errors='replace').strip()}")
    audio = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)
    if len(audio) < FRAME or not np.isfinite(audio).all():
        raise ValueError(f"{path} 的有效音频不足 {FRAME / SAMPLE_RATE:.3f} 秒，检查截取范围")
    return audio


def clean_times(values, duration):
    times = np.asarray(values, dtype=float)
    return np.unique(times[np.isfinite(times) & (times >= 0) & (times < duration)])


def make_tracker(args):
    if args.backend == "librosa":
        def track(mono, features):
            if not features.peaks.size:
                return [], []
            return fallback_beats(features.onset), []
        return track

    try:
        from beat_this.inference import Audio2Beats
    except ImportError as error:
        raise ValueError(f"Beat This is optional. Install beat-this in the music environment or use --backend librosa. {error}") from error
    try:
        tracker = Audio2Beats(checkpoint_path=args.checkpoint, device=args.device, dbn=False)
    except (ValueError, OSError, RuntimeError) as error:
        raise ValueError(f"Beat This 权重或设备初始化失败。可通过 --checkpoint 指定本地权重。{error}") from error

    def track(mono, features):
        if np.max(np.abs(mono)) < 1e-6:
            return [], []
        return tracker(mono, SAMPLE_RATE)
    return track


def write_json(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def analyze_clip(index, path, start, length, output, args, tracker, track_meter=None):
    path = path.resolve()
    audio = decode(path, start, length)
    mono = audio.mean(axis=1)
    duration = len(audio) / SAMPLE_RATE
    features = extract_features(mono)
    raw_beats, raw_downbeats = (clean_times(values, duration) for values in tracker(mono, features))
    attacks, attack_weights = percussive_attacks(mono)
    reference_bpm = track_meter.get("reference_bpm") if track_meter and args.backend == "librosa" else None
    seed = beats_at_known_tempo(attacks, attack_weights, reference_bpm, duration) if reference_bpm else None
    tempo_seeded = seed is not None
    if seed is None:
        seed = raw_beats
    reference, alignment = align_beats(seed, attacks, attack_weights, duration)
    reference_bars = downbeat_indices(seed, raw_downbeats)
    reference_grid = describe_beats(reference, raw_beats, reference_bars, attacks, attack_weights, features)
    reference_changes = detect_transitions(reference, reference_bars, reference_grid)
    tempo_edges = [item["time_seconds"] for item in reference_changes if item["type"] == "tempo_change"]
    boundaries = [0.0, *tempo_edges, duration]
    # Bound the analysis windows for long tracks. Use a tracker beat as a
    # window edge where possible, without adding an inferred transition.
    if any(b - a > 36 for a, b in zip(boundaries, boundaries[1:])):
        extra = []
        for a, b in zip(boundaries, boundaries[1:]):
            for time in np.linspace(a, b, math.ceil((b - a) / 30) + 1)[1:-1]:
                nearest = reference[np.argmin(np.abs(reference - time))] if len(reference) else time
                extra.append(float(nearest) if abs(nearest - time) <= 0.5 else float(time))
        boundaries = sorted(set(boundaries + extra))
    beats, bars, subdivisions, sections = analyze_hierarchy(
        attacks, attack_weights, features, seed, raw_downbeats, reference,
        reference[reference_bars], boundaries, tempo_locked=tempo_seeded,
    )
    bar_indexes = downbeat_indices(beats, bars)
    grid = describe_beats(beats, raw_beats, bar_indexes, attacks, attack_weights, features)
    transitions = detect_transitions(beats, bar_indexes, grid)
    for old, new in zip(sections, sections[1:]):
        if old["meter"] and new["meter"] and old["meter"] != new["meter"]:
            near = [time for time in bars if abs(time - new["start_seconds"]) < 0.5]
            transition_at = min(near, key=lambda time: abs(time - new["start_seconds"])) if near else new["start_seconds"]
            if all(item["type"] != "meter_change" or abs(item["time_seconds"] - transition_at) > 0.75
                   for item in transitions):
                transitions.append({
                    "type": "meter_change", "label": "拍号变化",
                    "time_seconds": round(float(transition_at), 4),
                    "before_meter": old["meter"], "after_meter": new["meter"],
                })
    transitions.extend(detect_rhythm_pattern_changes(features, beats))
    transitions.sort(key=lambda item: item["time_seconds"])
    bpm, events = analyze_events(
        features, beats, duration, args.max_events, args.spacing, args.edge_margin,
    )
    clip_dir = output / f"clip-{index:02d}"
    clip_dir.mkdir(exist_ok=True)
    preview_path = clip_dir / "preview.wav"
    if preview_path.resolve() == path:
        raise ValueError(f"输出试听文件与源文件重叠：{path}")
    click_path = clip_dir / "preview-beats.wav"
    subdivision_path = clip_dir / "preview-subbeats.wav"
    if path in (click_path.resolve(), subdivision_path.resolve()):
        raise ValueError(f"输出节拍试听文件与源文件重叠：{path}")
    sf.write(preview_path, audio, SAMPLE_RATE, subtype="PCM_16")
    if grid:
        sf.write(click_path, mix_clicks(audio, grid), SAMPLE_RATE, subtype="PCM_16")
    if subdivisions:
        sf.write(subdivision_path, mix_clicks(audio, subdivisions), SAMPLE_RATE, subtype="PCM_16")
    np.savez_compressed(
        clip_dir / "features.npz", time_seconds=features.time, onset_strength=features.onset,
        rms_dbfs=features.rms_db, log_mel_db=features.log_mel_db, onset_peak_frames=features.peaks,
    )
    result = {
        "schema_version": 3, "name": path.stem, "source": str(path),
        "source_start_seconds": start, "duration_seconds": duration,
        "track_meter": track_meter,
        "beat_backend": args.backend,
        "beat_checkpoint": args.checkpoint if args.backend == "beat-this" else None,
        "beat_period_fallback_seconds": 0.5 if bpm is None else None,
        "tempo_bpm": round(bpm, 2) if bpm else None,
        "beats_seconds": beats.round(4).tolist(),
        "downbeats_seconds": beats[bar_indexes].round(4).tolist(),
        "raw_beats_seconds": raw_beats.round(4).tolist(), "raw_downbeats_seconds": raw_downbeats.round(4).tolist(),
        "beat_grid": grid, "beat_alignment": {**alignment,
                                           "scope": "tempo_reference" if tempo_seeded else "backend_reference",
                                           "reference_bpm": reference_bpm if tempo_seeded else None},
        "subbeats": subdivisions, "meter_sections": sections,
        "detected_attack_seconds": attacks[attacks < duration].round(4).tolist(),
        "rhythm_transitions": transitions,
        "feature_settings": {"sample_rate": SAMPLE_RATE, "hop_samples": HOP, "fft_samples": FRAME,
                             "mel_bands": MEL_BANDS, "mel_min_hz": 30, "mel_max_hz": 10000},
        "selection_settings": {"max_events": args.max_events, "spacing_seconds": args.spacing,
                               "edge_margin_seconds": args.edge_margin},
        "preview_file": "preview.wav", "beat_preview_file": click_path.name if grid else None,
        "subbeat_preview_file": subdivision_path.name if subdivisions else None,
        "features_file": "features.npz", "events": events,
    }
    write_json(clip_dir / "analysis.json", result)
    chosen = sum(event["selected"] for event in events)
    print(f"{path.name}  {duration:.2f}s  节拍 {len(beats)}  候选 {len(events)}  推荐 {chosen}", flush=True)
    # Embed plotting points for a report that works directly from a local file.
    # Keep source frame resolution in the per-clip NPZ.
    stride = max(1, math.ceil(len(features.time) / 3000))
    return {
        **{field: result[field] for field in REPORT_FIELDS},
        "analysis_url": f"{clip_dir.name}/analysis.json",
        "audio_url": f"{clip_dir.name}/preview.wav",
        "beat_audio_url": f"{clip_dir.name}/{click_path.name}" if grid else None,
        "subbeat_audio_url": f"{clip_dir.name}/{subdivision_path.name}" if subdivisions else None,
        "time": features.time[::stride].round(4).tolist(),
        "onset": features.onset[::stride].astype(float).round(3).tolist(),
        "rms": features.rms_db[::stride].astype(float).round(3).tolist(),
    }


def main():
    args = parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("找不到 ffmpeg")
    clips = [
        (path, args.start or 0, args.duration) for path in args.audio
    ]
    try:
        for path, _, _ in clips:
            if not path.is_file():
                raise ValueError(f"找不到音频文件：{path}")
        tracker = make_tracker(args)
        reference_meter = {"reference_bpm": args.reference_bpm} if args.reference_bpm is not None else None
        args.output.mkdir(parents=True, exist_ok=True)
        results = [
            analyze_clip(index, path, start, duration, args.output, args, tracker,
                         reference_meter)
            for index, (path, start, duration) in enumerate(clips, 1)
        ]
        template = (HERE / "report.html").read_text(encoding="utf-8")
        payload = json.dumps(results, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        report = args.output / "index.html"
        report.write_text(template.replace("__MUSIC_DATA__", payload, 1), encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    print(report.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())

