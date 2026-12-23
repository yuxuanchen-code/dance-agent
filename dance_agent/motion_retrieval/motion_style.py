"""Query preferences and measured style features for AtomicDance retrieval."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from .motion_terms import normalize
else:
    from motion_terms import normalize


PACE_LABELS = ("偏慢", "适中", "偏快")
AMPLITUDE_ORDER = {"小": 0, "中": 1, "大": 2}
TEXTURES = frozenset(("顿挫", "连续流动", "柔和", "松弛", "干脆", "弹动"))
PACE = re.compile(
    r"(?P<scope>音乐(?:的)?(?:节奏|速度|拍速)?|配乐(?:的)?(?:节奏|速度)?|伴奏(?:的)?(?:节奏|速度)?|"
    r"拍速|拍子|节拍|节奏|动作速度|运动速度|舞步|动作|速度)"
    r"(?:的|要|比较|相对|略|偏|稍微|稍|较|很|更)*"
    r"(?P<target>不快不慢|中等|正常|适中|快(?!慢)|慢(?!快))"
)
AMPLITUDE = re.compile(
    r"(?:动作(?:的)?幅度|幅度|动作)(?:要|比较|相对|略|偏|稍微|稍|较|很|更)*(?P<size>中等|适中|大|小)"
)
SHORT_PACE = re.compile(r"^(?:要|想要|希望)?(?:比较|偏|稍|较|更)?(?P<target>快|慢)(?:一点|一些|点)?$")
RHYTHM_WORDS = (("rhythm", "快", "快节奏"), ("rhythm", "慢", "慢节奏"), ("rhythm", "中", "中等节奏"))

SHORT_HOLD = re.compile(r"短暂停(?:顿|住|一下)|短停|停一拍|顿一下")
ON_BEAT = re.compile(r"重拍|强拍|踩拍|拍点上|卡拍|卡点")
ACCENT = re.compile(r"发力|动作强调|有冲击力|力度大")
STRETCH = re.compile(r"舒展|大开大合|向外延伸")
PHRASES = re.compile(
    r"(?P<sink>压低(?:身体|身子|重心)|降低重心|身体下沉|下沉蓄力|蹲下)"
    r"|(?P<expand>向上展开|往上展开|向上打开|向上伸展|起身展开|舒展开)"
    r"|(?P<close>收回来|收回|收势|收拢)"
)
STAGE_ALIASES = {"sink": ("下沉",), "expand": ("展开", "起身"), "close": ("收回",)}
BEAT_TOLERANCE_FRAMES = 2


@dataclass(frozen=True)
class StyleRequest:
    paces: tuple[tuple[str, str], ...]
    amplitude: str
    textures: tuple[str, ...]
    pause: bool
    beat: str
    stretch: bool
    stages: tuple[str, ...]


@dataclass(frozen=True)
class ClipStyle:
    speed: float | None
    bpm: float | None
    motion_rank: float | None
    music_rank: float | None

    def rank(self, scope: str) -> float | None:
        if scope == "motion":
            return self.motion_rank
        if scope == "music":
            return self.music_rank
        if self.motion_rank is None:
            return self.music_rank
        if self.music_rank is None:
            return self.motion_rank
        return 0.6 * self.motion_rank + 0.4 * self.music_rank


@dataclass(frozen=True)
class MotionEvidence:
    stages: tuple[str, ...]
    short_hold: bool
    hold_offset: int | None
    accent_offset: int | None
    accent_strength: float


def motion_evidence(row: dict) -> MotionEvidence:
    stages = tuple(row.get("motion_pattern", []))
    short_hold = "短停" in stages or bool(SHORT_HOLD.search(row["caption"]))
    holds, accents = [], []
    for anchor in row.get("anchors") or []:
        offset = anchor.get("motion_minus_music_frames")
        if not isinstance(offset, int) or abs(offset) > BEAT_TOLERANCE_FRAMES:
            continue
        if anchor.get("type") == "pose_hold":
            holds.append(abs(offset))
        elif anchor.get("type") in ("turn_endpoint", "reach_endpoint", "coordinated_endpoint"):
            shift = _measurement(anchor.get("pose_shift_m")) or 0.0
            sharpness = min(1.0, shift / 0.30) * (1.0 - 0.15 * abs(offset))
            accents.append((sharpness, -abs(offset)))
    strength, accent = max(accents, default=(0.0, None))
    return MotionEvidence(stages, short_hold, min(holds, default=None),
                          -accent if accent is not None else None, strength)


def style_caption(row: dict, style: ClipStyle, evidence: MotionEvidence) -> str:
    facts = []
    rhythm = pace_label(style.rank("rhythm"))
    speed = pace_label(style.motion_rank)
    music = pace_label(style.music_rank)
    if rhythm:
        facts.append(f"整体节奏{rhythm}")
    if speed:
        facts.append(f"动作速度{speed}")
    if music:
        facts.append(f"配乐拍速{music}")
    amplitude = row.get("amplitude")
    if amplitude in AMPLITUDE_ORDER:
        facts.append(f"动作幅度{amplitude}")
    textures = row.get("texture_tags") or []
    if textures:
        facts.append("动作质感" + "、".join(textures))
    if evidence.stages:
        facts.append("动作依次为" + "、".join(evidence.stages))
    if evidence.short_hold:
        facts.append("有短暂停顿")
        if evidence.hold_offset is not None:
            facts.append("拍点附近有停顿姿态")
    if evidence.accent_strength >= 0.55:
        facts.append("拍点附近有明显动作强调")
    return "，".join(facts) + "。" + row["caption"] if facts else row["caption"]


def stage_score(wanted: tuple[str, ...], actual: tuple[str, ...]) -> float:
    indices = [
        next((index for index, label in enumerate(actual) if label in STAGE_ALIASES[stage]), None)
        for stage in wanted
    ]
    present = sum(index is not None for index in indices)
    ordered = sum(
        before is not None and after is not None and before < after
        for index, before in enumerate(indices) for after in indices[index + 1:]
    )
    count = len(wanted)
    return 0.45 * present / count + 0.55 * ordered / (count * (count - 1) / 2)


def style_score(request: StyleRequest, paces: tuple[tuple[str, str], ...], profile: ClipStyle,
                evidence: MotionEvidence, amplitude: str | None, cues: frozenset[str]) -> float:
    signals = [(1.0, pace_score(target, profile.rank(scope))) for scope, target in paces]
    signals.extend((0.7, float(texture in cues)) for texture in request.textures)
    if request.amplitude:
        signals.append((1.15, amplitude_score(request.amplitude, amplitude)))
    if request.stretch:
        signals.append((0.6, 1.0 if "展开" in evidence.stages else 0.0))
    if request.pause:
        signals.append((0.9, float(evidence.short_hold)))
    if request.beat == "hold":
        aligned = evidence.short_hold and evidence.hold_offset is not None
        signals.append((0.65, 1.0 - 0.15 * evidence.hold_offset if aligned else 0.0))
    elif request.beat == "accent":
        signals.append((1.4, evidence.accent_strength))
    if request.stages:
        signals.append((2.6, stage_score(request.stages, evidence.stages)))
    return sum(weight * value for weight, value in signals) / sum(weight for weight, _ in signals)


def parse_style(text: str, cues: frozenset[str]) -> StyleRequest:
    text = normalize(text)
    requests: dict[str, set[str]] = {}
    for part in re.split(r"[,;。.!?、]", text):
        for match in PACE.finditer(part):
            word, target = match.group("scope", "target")
            if word.startswith(("音乐", "配乐", "伴奏")) or word in ("拍速", "拍子", "节拍"):
                scope = "music"
            elif word == "节奏":
                scope = "rhythm"
            else:
                scope = "motion"
            requests.setdefault(scope, set()).add(target if target in ("快", "慢") else "中")
        bare = SHORT_PACE.fullmatch(part)
        if bare:
            requests.setdefault("rhythm", set()).add(bare["target"])
        for scope, target, phrase in RHYTHM_WORDS:
            if phrase in part:
                requests.setdefault(scope, set()).add(target)

    amplitudes = {cue.split(":")[1] for cue in cues if cue.startswith("amplitude:")}
    for match in AMPLITUDE.finditer(text):
        size = match["size"]
        amplitudes.add(size if size in ("大", "小") else "中")
    stretch = bool(STRETCH.search(text))
    if stretch:
        amplitudes.add("大")
    amplitude = next(iter(amplitudes)) if len(amplitudes) == 1 else ""
    paces = tuple((scope, next(iter(targets))) for scope, targets in requests.items() if len(targets) == 1)
    pause = bool(SHORT_HOLD.search(text) or re.search(r"停住|停一下", text))
    beat = ""
    if ON_BEAT.search(text):
        beat = "hold" if pause else "accent" if ACCENT.search(text) else ""
    matches = tuple(dict.fromkeys(match.lastgroup for match in PHRASES.finditer(text)))
    stages = matches if len(matches) == 3 and re.search(r"再|接着|然后|最后|随后", text) else ()
    return StyleRequest(paces, amplitude, tuple(sorted(cues & TEXTURES)), pause, beat, stretch, stages)


def _measurement(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else None


def _ranks(values):
    ordered = sorted(value for value in values if value is not None)
    return [
        (bisect_left(ordered, value) + bisect_right(ordered, value)) / (2 * len(ordered))
        if value is not None else None for value in values
    ]


def load_clip_styles(rows: list[dict], samples_path: Path, *, use_curated: bool) -> dict[str, ClipStyle]:
    measurements = {}
    if use_curated:
        style_path = samples_path.with_name("style_features.json")
        if not style_path.is_file():
            raise ValueError(f"Missing {style_path}. Run python -m scripts.build_library.")
        with style_path.open(encoding="utf-8") as source:
            stored = json.load(source)
        digest = hashlib.sha256(samples_path.read_bytes()).hexdigest()
        measurements = stored.get("clips", {})
        if stored.get("samples_sha256") != digest or set(measurements) != {row["clip_id"] for row in rows}:
            raise ValueError("Style features do not match captions. "
                             "Run python -m dance_agent.motion_retrieval.build_style_features.")

    speeds, tempos = [], []
    for row in rows:
        entry = measurements.get(row["clip_id"], {})
        speeds.append(_measurement(entry.get("speed_m_s", row.get("motion_speed_m_s"))))
        tempos.append(_measurement(entry.get("music_bpm", row.get("music_bpm"))))
    return {
        row["clip_id"]: ClipStyle(speed, bpm, motion_rank, music_rank)
        for row, speed, bpm, motion_rank, music_rank in zip(rows, speeds, tempos, _ranks(speeds), _ranks(tempos))
    }


def pace_score(target: str, rank: float | None) -> float:
    if rank is None:
        return 0.0
    if target == "快":
        return rank
    if target == "慢":
        return 1.0 - rank
    return 1.0 - 2.0 * abs(rank - 0.5)


def amplitude_score(target: str, actual: str | None) -> float:
    if actual not in AMPLITUDE_ORDER:
        return 0.0
    return (1.0, 0.35, 0.0)[abs(AMPLITUDE_ORDER[target] - AMPLITUDE_ORDER[actual])]


def pace_label(rank: float | None) -> str | None:
    if rank is None:
        return None
    return PACE_LABELS[min(2, int(3 * rank))]
