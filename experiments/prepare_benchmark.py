"""Extract or audit the 15 FineDance excerpts and optionally verify the reference beats."""
import argparse
import hashlib
import io
from pathlib import Path
import wave

from _benchmark import BEATS, MANIFEST, ROOT, check_audio, options, read_json, write_json


def extract(case, music_wav):
    """Encode in PCM16 WAV at the original sample rate and channel count."""
    src = music_wav / (case["source_id"] + ".wav")
    rate = case["sample_rate"]
    first, last = (int(round(rate * case[key])) for key in ("source_start_s", "source_end_s"))
    buf = io.BytesIO()
    try:
        with wave.open(str(src), "rb") as source:
            if source.getsampwidth() != 2:
                raise wave.Error("Non-PCM16 input")
            if source.getframerate() != rate or source.getnframes() < last:
                raise SystemExit(f"Unexpected sample rate or duration in {src}")
            source.setpos(first)
            with wave.open(buf, "wb") as output:
                output.setnchannels(source.getnchannels())
                output.setsampwidth(2)
                output.setframerate(rate)
                output.writeframes(source.readframes(last - first))
    except wave.Error:
        import soundfile as sf
        audio, sr = sf.read(src, start=first, stop=last, always_2d=True, dtype="float32")
        if sr != rate or len(audio) != last - first:
            raise SystemExit(f"Unexpected sample rate or duration in {src}")
        sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    data = buf.getvalue()
    if hashlib.sha256(data).hexdigest() != case["audio_sha256"]:
        raise SystemExit(f"Excerpt hash differs for {src}. Check the FineDance release and the source ID.")
    return data


def extract_reference_beats(wav):
    import librosa
    sr, hop = 22050, 256
    audio, _ = librosa.load(str(wav), sr=sr, mono=True)
    _, percussive = librosa.effects.hpss(audio)
    onset = librosa.onset.onset_strength(y=percussive, sr=sr, hop_length=hop, n_fft=2048)
    _, frames = librosa.beat.beat_track(
        onset_envelope=onset, sr=sr, hop_length=hop, tightness=100, trim=True
    )
    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    return [round(float(t), 6) for t in times if 0 <= t < 20]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--music-wav", type=Path, help="FineDance music_wav directory with original WAVs")
    source.add_argument("--demo-audio", action="store_true",
                        help="Prepare only the three bundled WAVs for E01, E08 and E10")
    source.add_argument("--verify-only", action="store_true", help="Check the WAVs already in this run")
    parser.add_argument("--recompute-beats", action="store_true", help="Re-extract beats in the EDGE environment")
    args = parser.parse_args()
    cases = read_json(MANIFEST)["cases"]
    if args.demo_audio:
        cases = [c for c in cases if c["id"] in ("E01", "E08", "E10")]
    wavs = {}
    for case in cases:
        dst = args.run_dir / case["audio"]
        if not args.verify_only and not dst.exists():
            if args.demo_audio:
                data = check_audio(case, ROOT / "studio-data").read_bytes()
            else:
                data = extract(case, args.music_wav)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open("xb") as f:
                f.write(data)
        wavs[case["id"]] = check_audio(case, args.run_dir)
    print(f"Verified {len(wavs)} excerpts in {args.run_dir / 'audio'}")
    if args.recompute_beats:
        import librosa
        ref = read_json(BEATS)
        name = "beats.demo.json" if args.demo_audio else "beats.regenerated.json"
        output = args.run_dir / name
        if output.exists():
            raise SystemExit(f"Already exists: {output}. Choose a fresh run directory.")
        regenerated = {cid: extract_reference_beats(wav) for cid, wav in wavs.items()}
        write_json(output, {"method": {**ref["method"], "version": librosa.__version__}, "beats": regenerated})
        different = [cid for cid, values in regenerated.items() if values != ref["beats"][cid]]
        if different:
            raise SystemExit(f"Beat drift for {different}. Compare {output} with {BEATS}.")
        print(f"Matched {len(wavs)} saved beat sequences. Extracted beats saved in {output}")


if __name__ == "__main__":
    main()

