"""Check 72 quantities in the final report using the released evidence and NumPy.

The first 45 checks use trajectories, beat times and placement records. The last
27 aggregate archived measurements for body cues and retrieval. This program
neither imports the project's scoring functions nor reads its score tables.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRACKS = tuple(f"E{i:02d}" for i in range(1, 16))
SEEDS = (42, 43)
SECOND_PROMPT = {"E08", "E09", "E10", "E11"}
FPS = 30
FRAMES = 600
SHAPE = (FRAMES, 24, 3)
FIELDS = ["Section", "Quantity", "Report", "Measured", "Check", "Evidence"]
COUNTS = {
    "Table 1": 15, "Timing": 8, "Plans": 11, "Anchors": 1, "Figure 4": 2,
    "Style": 8, "Table 2": 16, "Leg control": 6, "Retrieval": 5,
}
BODY_TARGETS = {
    "no_leg": ("leg_speed_m_s", ["1.013", "0.451", "0.953", "0.652"]),
    "leg_lift": ("arm_leg_ratio", ["1.383", "0.870", "1.525", "1.284"]),
    "arm_open": ("wrist_span_m", ["0.676", "0.694", "0.685", "0.718"]),
    "torso_turn": ("torso_yaw_deg_s", ["76.46", "329.04", "66.75", "262.53"]),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_design(root):
    sc = root / "scoring"
    manifest = (sc / "manifest.json").read_bytes()
    design = json.loads(manifest)
    require(design["seeds"] == list(SEEDS) and design["fps"] == FPS
            and design["total_frames"] == FRAMES and design["clip_duration_s"] == 20,
            "Expected 20-second clips at 30 fps and seeds 42 and 43.")
    prompts = {case["id"]: case["prompts"] for case in design["cases"]}
    require(set(prompts) == set(TRACKS) and len(design["cases"]) == 15,
            "Expected exactly E01 through E15.")
    beats = read(sc / "beats.json")["beats"]
    require(set(beats) == set(TRACKS), "The beat file must cover all 15 tracks.")
    for track in TRACKS:
        expected = {"C1", "C2"} if track in SECOND_PROMPT else {"C1"}
        require(set(prompts[track]) == expected, f"Unexpected prompt set for {track}.")
        times = np.asarray(beats[track], dtype=float)
        require(times.ndim == 1 and times.size and times[0] >= 0 and times[-1] < 20
                and np.all(np.diff(times) > 0), f"Invalid reference beats for {track}.")

    lines = (root / "data/features.jsonl").read_text(encoding="utf-8").splitlines()
    require(len(lines) == 69, "Expected a manifest header and 68 placement records.")
    header = json.loads(lines[0])
    require(header["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
            and header["frames"] == FRAMES and header["fps"] == FPS,
            "The placement records do not match the manifest.")
    plans = {}
    for line in lines[1:]:
        row = json.loads(line)
        key = row["case_id"], row["condition"], row["seed"]
        require(key not in plans, f"Duplicate placement record for {key}.")
        plans[key] = row
    expected = {(t, m, z) for t in TRACKS for m in ("B", *prompts[t]) for z in SEEDS}
    require(set(plans) == expected, "The 68 placements must cover every generated condition.")
    baseline = read(sc / "baseline_A.json")
    require((baseline["origin_id"], baseline["style"]) == ("E15", "House"),
            "The report uses the E15 House recording.")
    return prompts, beats, plans, baseline["track_sha256"]


def measure(joints, times):
    """Use direct differences and a greedy one-to-one event count for Table 1."""
    delta = np.diff(joints, axis=0)
    speeds = np.linalg.norm(delta, axis=2).mean(axis=1) * FPS
    kernel = np.exp(-0.5 * (np.arange(-20, 21) / 5) ** 2)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(speeds, 20, mode="symmetric"), 41)
    slope = np.diff(windows @ (kernel / kernel.sum()))
    # Velocity samples lie at frame midpoints. The first interior sample is at 1.5.
    accents = (np.flatnonzero((slope[:-1] < 0) & (slope[1:] > 0)) + 1.5) / FPS
    require(accents.size, "No motion accents detected.")
    nearest = np.min(np.abs(np.subtract.outer(times, accents)), axis=1)
    bas = np.mean(np.exp(-0.5 * (nearest / 0.10) ** 2))

    # Pair the earliest compatible events. The common tolerance makes this
    # sufficient for maximum pair count. No matched-error statistic is required.
    i = k = hits = 0
    while i < len(times) and k < len(accents):
        if abs(times[i] - accents[k]) <= 0.10 + 1e-12:
            hits += 1
            i += 1
            k += 1
        elif times[i] < accents[k]:
            i += 1
        else:
            k += 1
    jerk = np.percentile(np.linalg.norm(np.diff(joints, n=3, axis=0), axis=2), 95) * FPS**3
    feet = [7, 8, 10, 11]
    z = joints[:, feet, 2]
    contact = (np.maximum(abs(z[1:]), abs(z[:-1])) <= 0.05) & (abs(np.diff(z, axis=0)) * FPS <= 0.20)
    require(contact.any(), "No estimated foot contacts.")
    slide = np.linalg.norm(delta[:, feet, :2], axis=2)[contact].mean() * FPS * 100
    return bas, hits / len(accents), 2 * hits / (len(times) + len(accents)), jerk, slide


def measure_clip(path, times, plan, house_digest):
    with np.load(path, allow_pickle=False) as f:
        j = f["joints"].astype(float)
        require(j.shape == SHAPE and np.isfinite(j).all() and f["fps"].item() == FPS,
                "Expected finite 600 × 24 × 3 positions at 30 fps.")
        if plan is None:
            digest = hashlib.sha256(j.astype("<f4").tobytes()).hexdigest()
            require(digest == house_digest, "Fixed playback differs from E15 House.")
            return {"metrics": measure(j, times)}
        mask, ref = f["anchor_mask"], f["reference_joints"].astype(float)
    require(ref.shape == SHAPE and np.isfinite(ref).all(), "Invalid fixed-frame reference.")
    require(mask.shape == (FRAMES,) and np.isin(mask, (0, 1)).all(), "Invalid fixed-frame mask.")
    mask = mask.astype(bool)
    planned = np.zeros(FRAMES, dtype=bool)
    seq = sorted(plan["clips"], key=lambda clip: clip[1])
    require(len(seq) >= 2, "Expected at least two phrases to measure internal gaps.")
    for _, start, end, _ in seq:
        require(0 <= start < end <= FRAMES and not planned[start:end].any(), "Invalid phrase interval.")
        planned[start:end] = True
    require(np.array_equal(mask, planned) and int(mask.sum()) == plan["fixed"],
            "The fixed-frame mask and retrieval plan differ.")

    v = np.diff(j, axis=0) * FPS
    edges = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    require(edges.size and edges.min() >= 2 and edges.max() <= FRAMES - 2,
            "Missing boundary context in this released trajectory.")
    steps = np.linalg.norm(np.diff(v, axis=0), axis=2)
    return {
        "metrics": measure(j, times),
        "error": np.linalg.norm(j[mask] - ref[mask], axis=2).max() * 1000,
        "phrases": len(seq),
        # Average the internal gaps in each clip before averaging across clips.
        "gap": mean(b[1] - a[2] for a, b in zip(seq, seq[1:])) / FPS,
        "fixed": 100 * mask.mean(),
        "speed": np.linalg.norm(v, axis=2).mean(),
        "jump": np.percentile(np.maximum(steps[edges - 2], steps[edges - 1]), 95),
        "reach": np.linalg.norm(j[:, [7, 8, 10, 11, 20, 21, 22, 23]] - j[:, :1], axis=2).mean(),
        "wrists": 100 * np.linalg.norm(j[282, 20] - j[282, 21]),
    }


def measure_all(root, prompts, beats, plans, house_digest):
    records = {}
    for t in TRACKS:
        for z in SEEDS:
            for m in ("A", "B", *prompts[t]):
                path = root / "scoring" / f"seed{z}" / f"{t}_{m}.npz"
                key = t, m, z
                try:
                    records[key] = measure_clip(path, beats[t], plans.get(key), house_digest)
                except (BadZipFile, KeyError, ValueError, IndexError, TypeError) as exc:
                    raise ValueError(f"Invalid motion file {path}. {exc}") from exc
    require(len(records) == 98, "Expected 98 benchmark records.")
    return records


def timing_and_plans(records, max_error, check):
    source = "final joints and reference beats"
    targets = {
        "A": ["0.2287", "34.39%", "0.2260", "1580.15", "54.73"],
        "B": ["0.2728", "48.51%", "0.3178", "1217.61", "56.40"],
        "C1": ["0.2575", "44.43%", "0.2816", "1300.10", "59.26"],
    }
    columns = ("BAS", "Hit rate", "F1", "Jerk P95", "Slide")
    formats = (".4f", ".2%", ".4f", ".2f", ".2f")
    table = {}
    for m, expected in targets.items():
        # Fixed playback is counted once per track. Both seeds were checked above.
        seeds = (42,) if m == "A" else SEEDS
        rows = [records[t, m, z]["metrics"] for t in TRACKS for z in seeds]
        table[m] = np.mean(rows, axis=0)
        for name, value, target, fmt in zip(columns, table[m], expected, formats, strict=True):
            check("Table 1", f"{m} {name}", value, target, fmt, source)

    def bas(t, m, z):
        return records[t, m, z]["metrics"][0]

    wins = sum(bool(mean(bas(t, "B", z) for z in SEEDS) > bas(t, "A", 42)) for t in TRACKS)
    check("Timing", "B wins out of 15", wins, "11", "d", source)
    check("Timing", "B minus A BAS", table["B"][0] - table["A"][0], "0.0441", ".4f", source)
    check("Timing", "C1 minus B BAS", table["C1"][0] - table["B"][0], "-0.0153", ".4f", source)
    check("Timing", "B jerk reduction", 1 - table["B"][3] / table["A"][3], "22.9%", ".1%", source)
    for m, expected in (("B", ("0.281", "0.265")), ("C1", ("0.252", "0.263"))):
        for z, target in zip(SEEDS, expected, strict=True):
            check("Timing", f"{m} BAS seed {z}", mean(bas(t, m, z) for t in TRACKS), target, ".3f", source)

    more = sum(records[t, "C1", z]["phrases"] > records[t, "B", z]["phrases"] for t in TRACKS for z in SEEDS)
    check("Plans", "More C1 phrases out of 30", more, "30", "d", "plans")
    columns = [
        ("phrases", "phrases", ".2f", "plans"),
        ("gap", "internal gap (s)", ".2f", "plans"),
        ("fixed", "fixed (%)", ".2f", "masks"),
        ("speed", "speed (m/s)", ".3f", "joints"),
        ("jump", "jump (m/s)", ".2f", "joints and masks"),
    ]
    for m, expected in (("B", ("6.10", "1.53", "50.84", "0.975", "4.69")),
                        ("C1", ("11.03", "0.84", "49.59", "0.977", "4.55"))):
        for (field, name, fmt, evidence), target in zip(columns, expected, strict=True):
            measured = mean(records[t, m, z][field] for t in TRACKS for z in SEEDS)
            check("Plans", f"{m} {name}", measured, target, fmt, evidence)
    check("Anchors", "Maximum fixed-frame error under 0.0013 mm", max_error < 0.0013,
          "True", "", "joints and references")


def paired_prompts(records, prompts, plans, check):
    for m, target in (("C1", "72"), ("C2", "5")):
        check("Figure 4", f"{m} wrist separation at 9.4 s (cm)", records["E10", m, 42]["wrists"],
              target, ".0f", "E10 frame 282 seed 42")
    pairs = []
    for t in ("E08", "E09"):
        # Prompt order is reversed on E09.
        labels = {p["style_axis"]: m for m, p in prompts[t].items()}
        require(set(labels) == {"relaxed_small", "crisp_large"}, f"Missing opposite prompts on {t}.")
        for z in SEEDS:
            pairs.append((records[t, labels["relaxed_small"], z], records[t, labels["crisp_large"], z]))
    speed = np.array([[a["speed"], b["speed"]] for a, b in pairs])
    relaxed, crisp = speed.mean(axis=0)
    evidence = "joints and prompts"
    check("Style", "Crisp faster out of four", int(sum(speed[:, 1] > speed[:, 0])), "4", "d", evidence)
    check("Style", "Relaxed (m/s)", relaxed, "0.675", ".3f", evidence)
    check("Style", "Crisp (m/s)", crisp, "1.171", ".3f", evidence)
    check("Style", "Speed gain", crisp / relaxed - 1, "73.5%", ".1%", evidence)
    check("Style", "Prompt delta (m/s)", abs(speed[:, 1] - speed[:, 0]).mean(), "0.496", ".3f", evidence)
    check("Style", "Seed delta (m/s)", abs(speed[1::2] - speed[::2]).mean(), "0.125", ".3f", evidence)
    reach_delta = 100 * mean(b["reach"] - a["reach"] for a, b in pairs)
    check("Style", "Reach gain (cm)", reach_delta, "5.76", ".2f", evidence)
    matches = 0
    for t in ("E10", "E11"):
        for m, prompt in prompts[t].items():
            wanted = prompt["genre"]
            require(wanted in {"Hiphop", "Popping"}, f"Missing genre for {t} {m}.")
            allowed = {"Hip-Hop", "LA-style Hip-Hop", "Middle Hip-Hop"} if wanted == "Hiphop" else {"Popping"}
            for z in SEEDS:
                matches += all(c[3] in allowed for c in plans[t, m, z]["clips"])
    check("Style", "All genre labels match, out of eight plans", matches, "8", "d", "retrieved source labels")


def body_controls(data, check):
    archive = read(data / "controls/action_control_summary.json")
    body = archive["per_case"]
    require(archive["seed"] == 42 and set(body) == {"E01", "E08", "E10"}
            and sorted(archive["cases"]) == sorted(body), "Body control requires E01, E08 and E10 with seed 42.")
    for track, cases in body.items():
        require(set(cases) == {"baseline_B", *BODY_TARGETS}, f"Incomplete body controls on {track}.")

    evidence = "archived per-track measurements"

    def average(condition, region, field):
        return mean(row[condition][region][field] for row in body.values())

    for name, (field, targets) in BODY_TARGETS.items():
        fmt = ".2f" if name == "torso_turn" else ".3f"
        layout = [(region, cond) for region in ("fixed", "full") for cond in ("baseline_B", name)]
        for (region, cond), target in zip(layout, targets, strict=True):
            check("Table 2", f"{name} {region} {cond}", average(cond, region, field), target, fmt, evidence)
    for region, target in (("fixed", "55.5%"), ("full", "31.6%")):
        base = average("baseline_B", region, "leg_speed_m_s")
        cue = average("no_leg", region, "leg_speed_m_s")
        check("Leg control", region + " reduction", 1 - cue / base, target, ".1%", evidence)
    for key, target, e01 in (("baseline_B", "0.849", "0.738"), ("no_leg", "0.887", "1.030")):
        check("Leg control", key + " gap mean", average(key, "edge_gap", "leg_speed_m_s"), target, ".3f", evidence)
        check("Leg control", key + " gap E01", body["E01"][key]["edge_gap"]["leg_speed_m_s"], e01, ".3f", evidence)


def retrieval(data, prompts, check):
    archive = read(data / "controls/retriever_ablation.json")
    backends = archive["backends"]
    require(archive["top_k"] == 10 and archive["n_queries"] == 23
            and set(backends) == {"rules", "embedding", "hybrid"}, "Expected three backends with 23 top-ten queries.")
    track_text = {f"{t}_{m}": p["text"] for t in TRACKS for m, p in prompts[t].items()}
    actions = {"ACT_" + key for key in BODY_TARGETS}
    evidence = "archived per-query measurements"
    reference_text = None
    for backend in ("rules", "embedding", "hybrid"):
        queries = backends[backend]["per_query"]
        texts = {q["id"]: q["text"] for q in queries}
        require(len(queries) == 23 and set(texts) == set(track_text) | actions and len(set(texts.values())) == 19,
                f"Expected 23 distinct query IDs and 19 unique texts for {backend}.")
        require(all(texts[k] == text for k, text in track_text.items()) and
                (reference_text is None or texts == reference_text), f"Query text mismatch for {backend}.")
        reference_text = texts
        matches = 0
        for q in queries:
            n = q["hits"]
            require(type(n) is int and 0 <= n <= 10 and (q["kind"] == "action") == (q["id"] in actions),
                    f"Invalid query type or result count for {backend} {q['id']}.")
            if q["id"] in actions and backend != "rules":
                hits = n * q["action_prec"]
                require(n == 10 and 0 <= hits <= n and math.isclose(hits, round(hits)),
                        f"Incomplete action results for {backend} {q['id']}.")
                matches += round(hits)
        covered = sum(q["hits"] > 0 for q in queries)
        check("Retrieval", backend + " nonempty queries", covered, "19" if backend == "rules" else "23", "d", evidence)
        if backend != "rules":
            check("Retrieval", backend + " keyword hits", matches, "39" if backend == "embedding" else "40", "d", evidence)


def audit(root):
    rows = []

    def check(section, name, actual, expected, fmt, evidence):
        require(math.isfinite(actual), f"Nonfinite result for {section} {name}.")
        value = format(actual, fmt)
        rows.append([section, name, expected, value, "PASS" if value == expected else "FAIL", evidence])

    prompts, beats, plans, digest = load_design(root)
    records = measure_all(root, prompts, beats, plans, digest)
    max_error = max(records[key]["error"] for key in plans)
    timing_and_plans(records, max_error, check)
    paired_prompts(records, prompts, plans, check)
    body_controls(root / "data", check)
    retrieval(root / "data", prompts, check)
    require(Counter(r[0] for r in rows) == COUNTS and len({(r[0], r[1]) for r in rows}) == 72,
            "Internal error. Expected 72 distinct report checks.")
    return rows, max_error


def save_csv(path, rows):
    """Replace previous reports atomically while protecting existing inputs."""
    require(path.suffix.lower() == ".csv" and not path.is_symlink(), "Choose a regular CSV destination.")
    if path.exists():
        require(path.is_file(), f"Expected a file at {path}.")
        with path.open(encoding="utf-8-sig", newline="") as old:
            require(next(csv.reader(old), None) == FIELDS, f"Refusing to replace an unrelated file at {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8-sig", newline="", delete=False) as out:
        staged = Path(out.name)
        try:
            writer = csv.writer(out)
            writer.writerow(FIELDS)
            writer.writerows(rows)
            out.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clone", type=Path, nargs="?", default=ROOT, help="Repository root, defaults to this checkout")
    cli.add_argument("--csv", type=Path, help="Output CSV, defaults to scoring/recomputed/checks.csv under the clone")
    args = cli.parse_args()
    try:
        root = args.clone.expanduser().resolve()
        output = args.csv.expanduser() if args.csv else root / "scoring/recomputed/checks.csv"
        rows, max_error = audit(root)
        save_csv(output, rows)
    except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        cli.exit(2, f"Report verification could not finish. {exc}\n")

    print("Motion and plan checks from 98 records, including 68 generated clips")
    for section, count in COUNTS.items():
        if section == "Table 2":
            print("Control checks from archived per-track and per-query measurements")
        passed = sum(r[0] == section and r[4] == "PASS" for r in rows)
        print(f"  {section:<14} {passed:2d}/{count}")
    print(f"Maximum fixed-frame error  {max_error:.9f} mm")
    failures = [r for r in rows if r[4] != "PASS"]
    for section, name, expected, measured, _, _ in failures:
        print(f"FAIL  {section}  {name}  expected {expected}, measured {measured}")
    print(f"Verified {len(rows) - len(failures)} of {len(rows)} numerical comparisons. Saved {output}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
