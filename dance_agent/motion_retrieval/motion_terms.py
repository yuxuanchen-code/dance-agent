"""Extract the motion terms used by the AtomicDance captions and common aliases."""

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    action: str
    part: str = ""
    side: str = ""


@dataclass(frozen=True)
class MotionTerms:
    parts: frozenset[tuple[str, str]]
    events: tuple[Event, ...]
    transitions: tuple[tuple[Event, Event], ...]
    cues: frozenset[str]


PARTS = {
    "arm": ("手臂", "胳膊", "上肢", "手肘", "肘部", "臂", "手"),
    "leg": ("膝盖", "下肢", "膝", "腿", "脚", "足"),
    "torso": ("上半身", "上身", "躯干", "身体", "骨盆", "身子", "腰部", "重心", "胸口"),
}
SIDE_PREFIXES = {
    "left": ("左侧的", "左边的", "左侧", "左边", "左"),
    "right": ("右侧的", "右边的", "右侧", "右边", "右"),
    "single": ("单只", "一只", "一条", "单"),
    "both": ("两只", "两条", "两支", "两个", "两边的", "两边", "双", "两", "左右"),
}

# Empty parts inherit the subject from nearby text.
ACTIONS = {
    Event("raise"): ("往上举", "向上举", "向上抬起", "往上抬", "举到头顶", "举过头顶",
                     "向上提起来", "往上提起来", "向上提", "往上提", "提起来", "提起", "上抬",
                     "举起来", "抬起来", "举上去", "抬上去", "举起", "举高", "向上抬",
                     "抬起", "抬高", "往上", "抬", "举"),
    Event("raise", "arm"): ("举手", "抬手", "抬臂", "举臂", "举高手臂"),
    Event("lower"): ("向下回落", "向下摆", "往下摆", "往下降", "放下来", "放下", "垂下来",
                     "落下来", "降下来", "向下落", "往下落", "向下放", "往下放", "放低", "下放", "回落", "落下", "压低"),
    Event("lower", "leg"): ("向下落脚", "把脚落地", "脚着地", "脚落地", "落脚"),
    Event("forward", "arm"): ("向前摆出", "向前摆动", "往前甩", "向前甩", "往前摆", "向前摆",
                              "向前伸", "往前伸", "向前带", "往前带", "前伸", "前甩", "前摆"),
    Event("backward", "arm"): ("向后摆动", "向后摆出", "往后甩", "向后甩", "往后摆", "向后摆",
                               "向后伸", "往后伸", "向后划", "往后划", "后甩", "后摆"),
    Event("open", "arm"): ("向外摆开", "向外展开", "向外推开", "向两侧打开", "向两侧张开",
                           "往两边打开", "往两边张开", "向两边打开", "向两边伸展", "向外伸展",
                           "往外摆", "向外摆", "向外打开", "向外伸", "朝外推开", "往外推开", "往外甩开", "向外甩开",
                           "伸开", "展开", "展臂", "张开", "打开", "摆开"),
    Event("close", "arm"): ("向内收拢", "向内合拢", "往里收", "往内收", "向里面收", "向内收",
                            "往里合", "向内合", "朝里合", "朝内合", "朝里收", "合回来", "收起来", "收回来",
                            "缩回身前", "缩回来", "收回", "收拢", "合拢", "收臂"),
    Event("swing", "arm"): ("沿弧线摆动", "挥舞", "挥动", "挥手", "摆臂", "摆动", "甩动"),
    Event("knee_lift", "leg"): ("屈膝抬起", "屈膝抬腿", "屈膝抬", "弯膝抬腿", "抬起膝盖",
                                "膝盖抬高", "提膝", "抬膝", "高抬腿"),
    Event("raise", "leg"): ("抬脚", "抬腿", "提腿", "提脚"),
    Event("step", "leg"): ("抬脚移步", "迈出一步", "迈了一步", "往旁边迈", "向旁边迈",
                           "侧移一步", "移动一步", "迈步", "移步", "跨步", "迈"),
    Event("step_place", "leg"): ("抬脚踏步", "原地踏步", "踏步", "踩一步"),
    Event("kick", "leg"): ("踢腿", "踢脚", "踢"),
    Event("jump", "leg"): ("跳跃", "跳起来", "跳起", "起跳", "跳一下"),
    Event("clap", "arm"): ("拍手", "拍两次手", "拍一下手", "拍一下双手", "拍掌", "鼓掌"),
    Event("pat_shoulder", "arm"): ("拍一下左肩", "拍一下右肩", "拍拍肩膀", "拍左肩", "拍右肩", "拍肩"),
    Event("flip", "torso"): ("空翻", "前空翻", "后空翻"),
    Event("bend_knee", "leg"): ("膝盖弯曲", "弯曲膝盖", "屈膝", "弯膝"),
    Event("extend"): ("伸展", "伸直"),
    Event("extend_knee", "leg"): ("伸直膝盖", "伸直腿", "伸膝", "腿伸直"),
    Event("turn", "torso"): ("躯干向一侧转动", "转向一侧", "向一侧转动", "往一边转", "扭一下",
                             "扭转", "旋转", "转体", "转身", "扭动", "转动", "扭腰", "拧一下腰", "拧腰", "拧身"),
    Event("turn_back", "torso"): ("转回原位", "转回来", "转回", "拧回去", "拧回来"),
    Event("sink", "torso"): ("降低重心", "重心往下", "往下沉", "向下沉", "压低重心", "下蹲", "蹲下", "下沉", "沉一下", "沉下去", "蹲"),
    Event("rise", "torso"): ("站起来", "站起", "直起身", "抬高重心", "起身"),
    Event("side_lean", "torso"): ("向一侧倾斜", "往一侧倾斜", "向侧面倾斜", "往旁边倾", "朝旁边歪", "往一边歪", "朝一侧歪", "侧倾", "侧身倾斜"),
    Event("forward_lean", "torso"): ("向前倾斜", "身体往前倾", "向前倾", "往前倾", "前倾", "鞠一小躬", "欠一欠身"),
    Event("tilt", "torso"): ("倾斜",),
    Event("bob", "torso"): ("随动作轻微起伏", "轻微上下起伏", "起伏"),
    Event("accelerate"): ("加快速度", "加速", "加快"),
    Event("slow"): ("慢下来", "减速", "放慢"),
    Event("pause"): ("短暂停住", "短暂停顿", "停一下", "停住", "顿一下", "短停"),
    Event("reverse"): ("改变方向", "切换方向", "换向", "变向"),
}

CUES = {
    "顿挫": ("动作时快时慢", "时快时慢", "一阵快一阵慢", "忽快忽慢", "有停有走", "一顿一顿", "顿挫"),
    "连续流动": ("动作持续连贯", "流畅连贯", "连续流动", "流畅", "连贯", "一气呵成", "顺滑", "丝滑"),
    "柔和": ("动作均缓", "轻柔", "均缓", "柔和", "舒缓", "平缓", "缓慢", "慢慢"),
    "松弛": ("松弛", "松弛感", "放松", "小幅随动"),
    "干脆": ("利落", "干脆", "果断"),
    "弹动": ("下沉后带一点回弹", "带一点回弹", "带回弹", "带弹性地回来", "回弹", "弹动"),
    "持续": ("持续",),
    "amplitude:小": ("小幅度", "很小的幅度", "幅度小", "幅度较小", "幅度很小", "动作小一点", "小幅"),
    "amplitude:中": ("中等幅度", "幅度中等", "中幅"),
    "amplitude:大": ("大幅度", "很大的幅度", "幅度大", "幅度较大", "幅度很大", "动作大一点", "大幅"),
}

TAG_EVENTS = {
    "摆臂": Event("swing", "arm"),
    "收臂": Event("close", "arm"),
    "展臂": Event("open", "arm"),
    "抬臂": Event("raise", "arm"),
    "转体": Event("turn", "torso"),
    "抬膝": Event("knee_lift", "leg"),
    "移步": Event("step", "leg"),
    "起身": Event("rise", "torso"),
    "侧倾": Event("side_lean", "torso"),
    "踏步": Event("step_place", "leg"),
    "前倾": Event("forward_lean", "torso"),
    "屈膝": Event("bend_knee", "leg"),
}
PHASE_EVENTS = {
    "下沉": Event("sink", "torso"),
    "起身": TAG_EVENTS["起身"],
    "变向": Event("reverse"),
    "短停": Event("pause"),
    "加快": Event("accelerate"),
    "放慢": Event("slow"),
}
# Those actions also need explicit evidence when the query leaves the side open.
EXPLICIT_ACTIONS = {"kick", "jump", "clap", "pat_shoulder", "flip"}

RELATED_ACTIONS = {
    "swing": {"forward", "backward", "lower", "open", "close"},
    "raise": {"knee_lift"},
    "bend_knee": {"knee_lift"},
    "tilt": {"side_lean", "forward_lean"},
    "step": {"step_place"},
    "step_place": {"step"},
}


def normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _tokens():
    tokens = {}
    for part, names in PARTS.items():
        for name in names:
            tokens[name] = ("part", (part, ""))
            if part != "torso":
                for side, prefixes in SIDE_PREFIXES.items():
                    for prefix in prefixes:
                        tokens[prefix + name] = ("part", (part, side))
    for kind, groups in (("event", ACTIONS), ("cue", CUES)):
        for value, aliases in groups.items():
            tokens.update((alias, (kind, value)) for alias in aliases)
    for word in ("然后", "接下来", "随后", "接着", "之后", "以后", "紧接着", "最后", "再", "又", "后"):
        tokens[word] = ("order", None)
    for word in ("同时", "并且", "配合", "伴随", "与此同时", "以及", "先"):
        tokens[word] = ("join", None)
    for word in ("身体中间", "身体内侧", "身体前方"):
        tokens[word] = ("location", None)
    for word in ",、":
        tokens[word] = ("comma", None)
    for word in ".;!?。":
        tokens[word] = ("stop", None)
    return tokens


TOKENS = _tokens()
TOKEN_PATTERN = re.compile("|".join(re.escape(word) for word in sorted(TOKENS, key=len, reverse=True)))


def motion_terms(text: str) -> MotionTerms:
    tokens = list(TOKEN_PATTERN.finditer(normalize(text)))
    parts, events, transitions, cues = set(), [], [], set()
    part = side = body_word = ""
    subject_since_event = ordered = False
    previous = None
    for index, token in enumerate(tokens):
        kind, value = TOKENS[token.group()]
        if kind == "part":
            next_part, next_side = value
            if not (ordered and next_part == part and not next_side):
                part, side = next_part, next_side
            body_word = token.group()
            parts.add(value)
            subject_since_event = True
        elif kind == "location":
            continue
        elif kind == "cue":
            cues.add(value)
        elif kind == "order":
            ordered = previous is not None
        elif kind == "join":
            ordered = False
        elif kind == "comma":
            subject_since_event = False
        elif kind == "stop":
            part = side = body_word = ""
            subject_since_event = ordered = False
            previous = None
        else:
            # In “抬起左手”, the subject follows the verb.
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if not subject_since_event and following and token.end() == following.start():
                next_kind, next_value = TOKENS[following.group()]
                if next_kind == "part":
                    part, side = next_value
                    body_word = following.group()
            if value.part and value.part != part:
                part, side, body_word = value.part, "", ""
            action = value.action
            if part == "torso":
                action = {"raise": "rise", "lower": "sink"}.get(action, action)
            if action == "raise" and body_word.endswith(("膝", "膝盖")):
                action = "knee_lift"
            if action == "extend":
                action = {"leg": "extend_knee", "arm": "open"}.get(part, action)
            event = Event(action, part, side)
            sequence = (event,)
            if token.group() in ("抬脚移步", "抬脚踏步"):
                sequence = (Event("raise", part, side), event)
            for step in sequence:
                events.append(step)
                if ordered and previous != step:
                    transitions.append((previous, step))
                previous, ordered = step, True
            subject_since_event = ordered = False
    return MotionTerms(frozenset(parts), tuple(dict.fromkeys(events)),
                       tuple(dict.fromkeys(transitions)), frozenset(cues))
