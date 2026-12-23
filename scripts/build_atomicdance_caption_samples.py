"""Build bilingual retrieval samples from AtomicDance joint trajectories."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.signal import find_peaks

from dance_agent.atomicdance_motion import AtomicDanceDecoder, FPS
from dance_agent.build_atomicdance_index import DEFAULT_TRAIN_DIR, iter_clip_index, load_clip, open_motion
from scripts.find_atomicdance_pose_hits import rms_distance, smooth_positions
from scripts.select_atomicdance_clips import DEFAULT_CURATED_DIR


# Source codes from https://aistdancedb.ongaaccel.jp/data_formats/#dance-genres
AIST_GENRES = {
    "gBR": "Breaking", "gPO": "Popping", "gLO": "Locking", "gMH": "Middle Hip-Hop",
    "gLH": "LA-style Hip-Hop", "gHO": "House", "gWA": "Waacking", "gKR": "Krump",
    "gJS": "Street Jazz", "gJB": "Ballet Jazz",
}
ACTION_TAGS_EN = {
    "踏步": "step", "移步": "traveling step", "抬膝": "knee lift", "踢腿": "kick",
    "屈膝": "knee bend", "起身": "body rise", "跳跃": "jump", "转体": "torso turn",
    "前倾": "forward lean", "侧倾": "side lean", "摆臂": "arm swing", "甩臂": "arm flick",
    "抬臂": "arm lift", "展臂": "arm opening", "收臂": "arm retraction", "推臂": "arm push",
    "绕臂": "arm circle",
}
TEXTURE_TAGS_EN = {
    "松弛": "relaxed", "柔和": "gentle", "干脆": "sharp", "顿挫": "staccato",
    "连续流动": "fluid", "弹动": "bouncy",
}
AMPLITUDES_EN = {"小": "small", "中": "medium", "大": "large", None: None}
PATTERNS_EN = {
    "持续": "sustained motion", "往复": "back-and-forth motion", "展开": "opening",
    "收回": "retraction", "下沉": "lowering", "起身": "rising", "变向": "direction change",
    "加快": "speeding up", "放慢": "slowing down", "短停": "brief hold",
}
TEXTURE_DETAILS_EN = {
    "动作时快时慢": "alternating between faster and slower movement",
    "快速收势后短暂停住": "settling quickly and holding briefly",
    "加快后明显放慢": "speeding up and then noticeably slowing",
    "小幅随动": "with small accompanying movements",
    "动作均缓": "at a gentle, steady pace",
    "动作持续连贯": "in one fluid motion",
    "下沉后带一点回弹": "with a slight rebound after lowering",
}


@dataclass(frozen=True)
class Action:
    part: str
    side: str
    text: str
    text_en: str
    tags: tuple
    phases: tuple
    excursion: float
    speed: np.ndarray


def local_coordinates(pose):
    """Place lateral comparisons in a yaw-aligned body frame."""
    hips = pose[:, 1, :2] - pose[:, 2, :2]
    shoulders = pose[:, 16, :2] - pose[:, 17, :2]
    hips = np.where(np.linalg.norm(hips, axis=1, keepdims=True) > 0.05, hips, shoulders)
    yaw = np.unwrap(np.arctan2(hips[:, 1], hips[:, 0]))
    left = np.stack((np.cos(yaw), np.sin(yaw)), axis=1)
    forward = np.stack((left[:, 1], -left[:, 0]), axis=1)
    result = pose - pose[:, :1]
    xy = result[:, :, :2].copy()
    result[:, :, 0] = (xy * left[:, None]).sum(axis=-1)
    result[:, :, 1] = (xy * forward[:, None]).sum(axis=-1)
    return result


def motion_profile(values, minimum):
    """Return strong ordered increases/decreases for a single observed quantity."""
    width = min(4, max(2, len(values) // 8))
    start = values[:width].mean()
    end = values[-width:].mean()
    indices = (int(values.argmax()), int(values.argmin()))
    for direction, index in sorted(zip((1, -1), indices),
                                   key=lambda pair: -pair[0] * (values[pair[1]] - start)):
        if (width <= index < len(values) - width and direction * (values[index] - start) >= minimum
                and direction * (values[index] - end) >= minimum * 0.65):
            return ((index, direction), (len(values) - 1, -direction))
    if abs(end - start) >= minimum:
        return ((len(values) // 2, 1 if end > start else -1),)
    return ()


def normalized_span(points, scale):
    return float(np.linalg.norm(points[:, None] - points[None, :], axis=-1).max() / scale)


def joint_speed(positions):
    return FPS * rms_distance(np.diff(positions, axis=0))


def arm_action(local, side, sign, ids):
    shoulder, elbow, wrist = ids
    relative = local[:, [elbow, wrist]] - local[:, shoulder:shoulder + 1]
    arm_length = np.linalg.norm(relative[0, 0]) + np.linalg.norm(relative[0, 1] - relative[0, 0])
    hand = relative[:, 1]
    speed = joint_speed(relative)
    excursion = normalized_span(hand, arm_length)
    height = hand[:, 2]
    lateral = hand[:, 0] * sign
    up_down = (("向上抬起", "lifting", "抬臂", None), ("向下回落", "lowering", "摆臂", None))
    spread_close = (("向外摆开", "swinging out to the side", "展臂", "展开"),
                    ("向内收拢", "drawing inward", "收臂", "收回"))
    back_forth = (("向前摆出", "swinging forward", "摆臂", "展开"),
                  ("向后摆动", "swinging backward", "摆臂", "收回"))
    axes = ((height, up_down), (lateral, spread_close), (hand[:, 1], back_forth))
    for values, descriptions in sorted(axes, key=lambda axis: -float(np.ptp(axis[0]))):
        profile = motion_profile(values, 0.055)
        if profile:
            actions = [descriptions[direction == -1] for _, direction in profile]
            level = "在低位" if height.max() < -0.16 and descriptions is not up_down else ""
            text = level + "后".join(item[0] for item in actions)
            text_en = " and then ".join(item[1] for item in actions)
            if level:
                text_en += " at a low height"
            tags = tuple(dict.fromkeys(item[2] for item in actions))
            phases = tuple((frame, item[3]) for (frame, _), item in zip(profile, actions) if item[3])
            if len(profile) == 2 and descriptions is up_down:
                phases = ((profile[0][0], "变向"),)
            return Action("臂", side, text, text_en, tags, phases, excursion, speed)
    text, text_en = (("小幅摆动", "making a small swing") if excursion < 0.40 else ("沿弧线摆动", "swinging in an arc"))
    return Action("臂", side, text, text_en, ("摆臂",), (), excursion, speed)


def leg_action(pose, local, side, ids):
    hip, knee, ankle = ids
    limb = local[:, [knee, ankle]] - local[:, hip:hip + 1]
    leg_length = np.linalg.norm(limb[0, 0]) + np.linalg.norm(limb[0, 1] - limb[0, 0])
    excursion = normalized_span(limb[:, 1], leg_length)
    foot_path = pose[:, ankle]
    speed = joint_speed(pose[:, [knee, ankle]])
    foot_height = foot_path[:, 2]
    projected = pose[:, ankle, :2] - pose[0, ankle, :2]
    travel = float(np.linalg.norm(projected, axis=1).max())
    lift = motion_profile(foot_height, 0.055)
    knee_height = limb[:, 0, 2]
    thigh = limb[:, 0]
    shin = limb[:, 1] - thigh
    cosine = (thigh * shin).sum(axis=-1) / (np.linalg.norm(thigh, axis=-1) * np.linalg.norm(shin, axis=-1))
    flex = np.arccos(np.clip(cosine, -1, 1))
    if (lift and lift[0][1] == 1 and np.ptp(knee_height) >= 0.055
            and flex[int(foot_height.argmax())] >= np.deg2rad(20)):
        text, text_en = ("屈膝抬起后落下", "lifting with the knee bent and then lowering") if len(lift) == 2 else (
            "屈膝抬起", "lifting with the knee bent")
        pattern = ((lift[0][0], "变向"),) if len(lift) == 2 else ()
        tag = "抬膝"
    elif np.ptp(foot_height) >= 0.045 and travel >= 0.13:
        text, text_en = ("抬脚移步", "lifting for a traveling step") if travel >= 0.23 else ("抬脚踏步", "lifting for a step")
        tag = "移步" if travel >= 0.23 else "踏步"
        pattern = ()
    elif lift:
        if lift[0][1] == -1:
            text, text_en = "向下落脚", "lowering to place the foot"
        elif len(lift) == 2:
            text, text_en = "抬脚后落下", "lifting and then lowering"
        else:
            text, text_en = "抬脚", "lifting off the ground"
        tag = "踏步" if lift[0][1] == -1 or len(lift) == 2 else None
        pattern = ()
    else:
        profile = motion_profile(flex, np.deg2rad(12))
        if not profile:
            return Action("腿", side, "随身体小幅移动", "moving slightly with the body", (), (),
                          min(excursion, 0.2), speed)
        if profile[0][1] == -1:
            text, text_en = "逐渐伸膝", "gradually straightening at the knee"
        elif len(profile) == 2:
            text, text_en = "屈膝后伸展", "bending and then extending at the knee"
        else:
            text, text_en = "逐渐屈膝", "gradually bending at the knee"
        tag = "屈膝" if profile[0][1] == 1 else None
        pattern = ()
    return Action("腿", side, text, text_en, (tag,) if tag else (), pattern, excursion, speed)


def torso_action(pose, local):
    pelvis = pose[:, 0]
    speed = joint_speed(pose[:, [0, 9, 16, 17]])
    shoulder = pose[:, 16, :2] - pose[:, 17, :2]
    yaw = np.unwrap(np.arctan2(shoulder[:, 1], shoulder[:, 0]))
    turn = motion_profile(yaw, np.deg2rad(20)) if np.linalg.norm(shoulder, axis=1).min() > 0.10 else ()
    height = motion_profile(pelvis[:, 2], 0.065)
    chest = local[:, 9]
    lean = [motion_profile(chest[:, axis], 0.065) for axis in (0, 1)]
    if height and (not turn or np.ptp(pelvis[:, 2]) / 0.15 >= np.ptp(yaw) / 1.0):
        lowering = height[0][1] == -1
        text, text_en = ("身体下沉", "the body lowers") if lowering else ("身体向上抬起", "the body rises")
        if len(height) == 2:
            text += "后抬起" if lowering else "后下沉"
            text_en += " and then rises" if lowering else " and then lowers"
        phases = tuple((frame, "下沉" if direction == -1 else "起身") for frame, direction in height)
        excursion = float(np.ptp(pelvis[:, 2]) / 0.23)
        return Action("躯干", "", text, text_en, () if lowering else ("起身",), phases, excursion, speed)
    if turn:
        text, text_en = (("躯干转向一侧后转回", "the torso turns to one side and then turns back")
                         if len(turn) == 2 else ("躯干向一侧转动", "the torso turns to one side"))
        phases = ((turn[0][0], "变向"),) if len(turn) == 2 else ()
        return Action("躯干", "", text, text_en, ("转体",), phases, float(np.ptp(yaw) / 1.45), speed)
    if lean[0] and np.ptp(chest[:, 0]) >= np.ptp(chest[:, 1]):
        return Action("躯干", "", "躯干向一侧倾斜", "the torso leans to one side", ("侧倾",), (),
                      float(np.ptp(chest[:, 0]) / 0.24), speed)
    if lean[1] and lean[1][0][1] == 1:
        return Action("躯干", "", "躯干向前倾斜", "the torso leans forward", ("前倾",), (),
                      float(np.ptp(chest[:, 1]) / 0.24), speed)
    return Action("躯干", "", "骨盆随动作轻微起伏", "the pelvis rises and falls slightly", (), (),
                  float(np.ptp(pelvis[:, 2]) / 0.23), speed)


def bilateral(first, second):
    top, other = sorted((first, second), key=lambda action: -action.excursion)
    if (top.text == other.text and other.excursion >= top.excursion * 0.65
            and (top.part != "腿" or abs(int(top.speed.argmax()) - int(other.speed.argmax())) <= 4)
            and all(abs(a[0] - b[0]) <= 5 for a, b in zip(top.phases, other.phases))):
        return [replace(top, side="双", speed=np.maximum(top.speed, other.speed))]
    return [top, other]


def movement_texture(action):
    speed = action.speed
    peak = float(np.quantile(speed, 0.95))
    mean = float(speed.mean())
    if peak < 0.16:
        return [], "", ()
    local_peaks, _ = find_peaks(speed, prominence=max(0.35, peak * 0.27), distance=5)
    if len(local_peaks) >= 2 and peak >= 0.95:
        valley = speed[local_peaks[0]:local_peaks[-1]].min()
        if valley <= 0.43 * peak:
            return ["顿挫"], "动作时快时慢", ()
    holds = np.lib.stride_tricks.sliding_window_view(speed, 3).max(axis=1)
    for index in np.flatnonzero(holds <= min(0.21, 0.26 * peak)):
        if index >= 4 and speed[index - 4:index].mean() >= max(0.75, 0.62 * peak):
            return ["干脆"], "快速收势后短暂停住", ((int(index), "短停"),)
    if peak >= 1.0 and len(local_peaks) and peak >= 1.55 * mean:
        pivot = int(local_peaks[np.argmax(speed[local_peaks])])
        if len(speed) - pivot > 4 and speed[pivot + 1:pivot + 5].mean() < 0.65 * peak:
            return ["干脆"], "加快后明显放慢", ((pivot, "加快"), (pivot + 4, "放慢"))
    if action.excursion < 0.4 and 0.18 <= mean <= 0.55 and peak < 0.95:
        return ["松弛"], "小幅随动", ()
    if peak <= 0.9 and mean >= 0.25 and float(np.quantile(speed, 0.25)) >= mean * 0.50:
        return ["柔和"], "动作均缓", ()
    if action.phases and mean >= 0.35 and peak <= 1.75 * mean:
        return ["连续流动"], "动作持续连贯", ()
    return [], "", ()


def english_clause(action):
    if not action.side:
        return action.text_en
    part = {"臂": "arm", "腿": "leg"}[action.part]
    if action.side == "双":
        return f"both {part}s are {action.text_en}"
    side = {"左": "left", "右": "right"}[action.side]
    return f"the {side} {part} is {action.text_en}"


def describe(joints):
    pose = smooth_positions(joints)
    local = local_coordinates(pose)
    arms = bilateral(arm_action(local, "左", 1, (16, 18, 20)), arm_action(local, "右", -1, (17, 19, 21)))
    legs = bilateral(leg_action(pose, local, "左", (1, 4, 7)), leg_action(pose, local, "右", (2, 5, 8)))
    torso = torso_action(pose, local)
    actions = sorted([*arms, *legs, torso], key=lambda action: -action.excursion)
    main = actions[0]
    support = next((action for action in actions[1:] if action.excursion >= max(0.22, main.excursion * 0.43)
                    and (action.part != main.part or action.tags != main.tags)), None)
    selected = (main, support) if support else (main,)
    texture, detail, timing = movement_texture(main)
    if (not texture and torso.phases and len(torso.phases) == 2 and torso.phases[0][1] == "下沉"
            and torso.phases[1][1] == "起身" and torso.excursion >= 0.40 and len(joints) <= FPS
            and (main.part != "臂" or support is torso)):
        texture, detail = ["弹动"], "下沉后带一点回弹"
    pieces = [f"{action.side}{action.part}{action.text}" if action.side else action.text for action in selected]
    english_pieces = [english_clause(action) for action in selected]
    if detail and not (detail == "小幅随动" and "小幅" in pieces[0]):
        subject = f"{main.side}{main.part}" if main.side else "躯干"
        pieces.append(subject + detail if support else detail)
        english_pieces[0] += ", " + TEXTURE_DETAILS_EN[detail]
    caption = "，".join(pieces) + "。"
    caption_en = ". ".join(piece.capitalize() for piece in english_pieces) + "."
    measured = [*main.phases, *timing]
    if support:
        tags_so_far = {tag for _, tag in measured}
        for frame, tag in support.phases:
            if len(tags_so_far) < 3 and tag not in tags_so_far:
                measured.append((frame, tag))
                tags_so_far.add(tag)
    if not measured and texture and texture[0] in ("连续流动", "柔和", "松弛"):
        measured.append((0, "持续"))
    pattern = list(dict.fromkeys(tag for _, tag in sorted(measured, key=lambda event: event[0])))[:3]
    tags = list(dict.fromkeys(tag for action in selected for tag in action.tags))[:3]
    amplitude = "小" if main.excursion < 0.40 else "大" if main.excursion > 1.0 else "中"
    return {"caption": caption, "action_tags": tags, "texture_tags": texture,
            "amplitude": amplitude, "motion_pattern": pattern,
            "caption_en": caption_en, "action_tags_en": [ACTION_TAGS_EN[tag] for tag in tags],
            "texture_tags_en": [TEXTURE_TAGS_EN[tag] for tag in texture],
            "amplitude_en": AMPLITUDES_EN[amplitude], "motion_pattern_en": [PATTERNS_EN[tag] for tag in pattern]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_TRAIN_DIR.parent)
    parser.add_argument("--curated-dir", type=Path, default=DEFAULT_CURATED_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.curated_dir / "samples_with_captions.jsonl"
    if output.exists():
        parser.error(f"Choose a new output file: {output}")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    clips = list(iter_clip_index(args.curated_dir / "clips.jsonl"))
    anchors = {row["clip_id"]: row for row in iter_clip_index(args.curated_dir / "pose_hits_music_calibrated.jsonl")}
    change = json.loads((args.curated_dir / "motion_change.json").read_text(encoding="utf-8"))
    ids = {clip["clip_id"] for clip in clips}
    if len(ids) != len(clips) or ids != anchors.keys() or ids != change["clips"].keys() or change["fps"] != FPS:
        raise ValueError("Curated index, pose hits and motion change must cover the same unique clips at 30 fps")
    train_dir = args.data_root / "train"
    motion = open_motion(train_dir)
    decoder = AtomicDanceDecoder(args.data_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".caption-samples-", dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        with staged.open("w", encoding="utf-8") as target:
            for index, clip in enumerate(clips, 1):
                key = clip["clip_id"]
                metadata = anchors[key]
                if any(metadata[field] != value for field, value in clip.items()) or metadata["fps"] != FPS:
                    raise ValueError(f"Mismatched source metadata for {key}")
                joints = decoder(load_clip(motion, clip)[0])
                if not np.isfinite(joints).all() or len(joints) < 5:
                    raise ValueError(f"Invalid motion for {key}")
                annotation = describe(joints)
                if not 1 <= len(annotation["caption"]) <= 55:
                    raise ValueError(f"Invalid caption length for {key}")
                genre_code = clip["source_name"].split("_", 1)[0]
                sample = {
                    **metadata,
                    "motion_path": "AtomicDance/atomic_aistpp/train/motion.npy",
                    "source_genre_code": genre_code,
                    "source_genre": AIST_GENRES[genre_code],
                    "motion_change_m_s": change["clips"][key],
                    **annotation,
                    "annotation_method": "joint_trajectory_rules",
                }
                target.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
                if index % 500 == 0:
                    print(f"Annotated {index}/{len(clips)} clips", flush=True)
        output.hardlink_to(staged)
    print(output.resolve())


if __name__ == "__main__":
    main()
