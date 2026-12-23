"""Rank AtomicDance clips against a Chinese text query."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .genres import GenreIndex
    from .motion_terms import (
        EXPLICIT_ACTIONS, Event, PHASE_EVENTS, RELATED_ACTIONS, TAG_EVENTS, motion_terms, normalize,
    )
    from .motion_style import (
        load_clip_styles, motion_evidence, pace_label, pace_score, parse_style, style_caption, style_score,
    )
    from .text_encoder import QwenTextIndex
else:
    from genres import GenreIndex
    from motion_terms import (
        EXPLICIT_ACTIONS, Event, PHASE_EVENTS, RELATED_ACTIONS, TAG_EVENTS, motion_terms, normalize,
    )
    from motion_style import (
        load_clip_styles, motion_evidence, pace_label, pace_score, parse_style, style_caption, style_score,
    )
    from text_encoder import QwenTextIndex


DEFAULT_SAMPLES = (Path(__file__).resolve().parents[2] / "data"
                   / "atomicdance_train_curated" / "samples_with_captions.jsonl")
TEXT_WEIGHT = 0.13
EMBEDDING_WEIGHT = 0.75
DEFAULT_STYLE_FEATURE_WEIGHT = 0.60
EXPLICIT_STYLE_FEATURE_WEIGHT = 0.88
BACKENDS = ("hybrid", "embedding", "rules")
GRAM_WEIGHTS = {1: 0.25, 2: 0.65, 3: 1.0}
WORD_PATTERN = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class Match:
    score: float
    sample: dict


@dataclass(frozen=True)
class IndexedSample:
    sample: dict
    caption_key: str
    vector: dict[str, float] | None
    parts: frozenset[tuple[str, str]]
    events: tuple[Event, ...]
    primary_events: tuple[Event, ...]
    transitions: tuple[tuple[Event, Event], ...]
    cues: frozenset[str]
    tagged_events: tuple[Event, ...]
    phases: tuple[Event, ...]


def _read_samples(path: Path):
    clip_ids = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("样本必须是 JSON 对象")
                for field in ("clip_id", "caption"):
                    if not isinstance(row.get(field), str) or not row[field].strip():
                        raise ValueError(f"{field} 必须为非空字符串")
                for field in ("action_tags", "texture_tags", "motion_pattern"):
                    tags = row.get(field, [])
                    if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
                        raise ValueError(f"{field} 必须为字符串数组")
                if row["clip_id"] in clip_ids:
                    raise ValueError(f"重复的 clip_id {row['clip_id']}")
            except ValueError as error:
                raise ValueError(f"{path} 第 {line_number} 行数据无效：{error}") from error
            clip_ids.add(row["clip_id"])
            yield row
    if not clip_ids:
        raise ValueError(f"{path} 没有有效样本")


def _grams(chunks):
    return {
        chunk[start:start + width]
        for chunk in chunks
        for width in GRAM_WEIGHTS
        for start in range(len(chunk) - width + 1)
    }


def _side_match(wanted: str, actual: str) -> float:
    if not wanted or wanted == actual or (wanted == "single" and actual in ("left", "right")):
        return 1.0
    if not actual:
        return 0.4
    if actual == "both":
        return 0.85
    return 0.0


def _event_match(query: Event, candidate: Event) -> float:
    if query.part and candidate.part and query.part != candidate.part:
        return 0.0
    if query.action == candidate.action:
        action_score = 1.0
    elif candidate.action in RELATED_ACTIONS.get(query.action, ()):
        action_score = 0.8
    else:
        return 0.0
    part_score = 0.65 if query.part and not candidate.part else 1.0
    return action_score * part_score * _side_match(query.side, candidate.side)


def _best_event_match(query, candidates):
    return max((_event_match(query, candidate) for candidate in candidates), default=0.0)


def _event_coverage(event: Event, item: IndexedSample) -> float:
    best = _best_event_match(event, item.events)
    if event.side == "both":
        # Separate descriptions of both sides give weaker evidence of a bilateral action.
        left = Event(event.action, event.part, "left")
        right = Event(event.action, event.part, "right")
        left_score = _best_event_match(left, (actual for actual in item.events if actual.side == "left"))
        right_score = _best_event_match(right, (actual for actual in item.events if actual.side == "right"))
        best = max(best, 0.75 * min(left_score, right_score))
    if not event.side and best < 0.8:
        tags = (*item.tagged_events, *item.phases)
        best = max(best, 0.76 * _best_event_match(event, tags))
    return best


def _phase_order(first: Event, second: Event, phases: tuple[Event, ...]) -> bool:
    return any(_event_match(second, after) == 1.0
               for index, before in enumerate(phases) if _event_match(first, before) == 1.0
               for after in phases[index + 1:])


def _order_coverage(pair: tuple[Event, Event], item: IndexedSample) -> float:
    first, second = pair
    best = max((min(_event_match(first, before), _event_match(second, after))
                for before, after in item.transitions), default=0.0)
    if best < 0.75 and not (first.side or second.side) and _phase_order(first, second, item.phases):
        return 0.75
    return best


def _supports_event(query: Event, candidate: Event) -> bool:
    return (
        _side_match(query.side, candidate.side) == 1.0
        and (not query.part or query.part == candidate.part)
        and _event_match(query, candidate) > 0
    )


def _supports_order(pair: tuple[Event, Event], item: IndexedSample) -> bool:
    first, second = pair
    same_side = first.side == second.side == "single" and first.part == second.part
    if any(_supports_event(first, before) and _supports_event(second, after)
           and (not same_side or before.side == after.side)
           for before, after in item.transitions):
        return True
    if first.side or second.side:
        return False
    # Global phase tags can confirm unscoped order when the caption gives no contrary sequence.
    if any(_supports_event(second, before) and _supports_event(first, after)
           for before, after in item.transitions):
        return False
    return _phase_order(first, second, item.phases)


class MotionRetriever:
    """Load a JSONL once, then reuse its in-memory text index across queries."""

    def __init__(self, samples_path: str | Path = DEFAULT_SAMPLES, *, backend: str = "hybrid",
                 model_dir: str | Path | None = None, device: str = "cuda",
                 style_feature_weight: float = DEFAULT_STYLE_FEATURE_WEIGHT):
        if backend not in BACKENDS:
            raise ValueError(f"未知检索方式：{backend}")
        if not math.isfinite(style_feature_weight) or not 0 <= style_feature_weight <= 1:
            raise ValueError("整体质感的特征权重必须在 [0, 1] 范围内")
        self._backend = backend
        self._style_feature_weight = style_feature_weight
        path = Path(samples_path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m scripts.build_library for the default library.")
        self._rows = list(_read_samples(path))
        self._genres = GenreIndex(self._rows)
        self._styles = load_clip_styles(self._rows, path, use_curated=path.resolve() == DEFAULT_SAMPLES.resolve())
        self._pace_scopes = {scope for scope in ("motion", "music", "rhythm")
                             if any(style.rank(scope) is not None for style in self._styles.values())}
        self._evidence = {row["clip_id"]: motion_evidence(row) for row in self._rows}
        self._text_index = None
        if backend != "rules":
            model_path = Path(model_dir) if model_dir is not None else None
            style_captions = None
            if backend == "hybrid":
                style_captions = [
                    style_caption(row, self._styles[row["clip_id"]], self._evidence[row["clip_id"]])
                    for row in self._rows
                ]
            self._text_index = QwenTextIndex([row["caption"] for row in self._rows],
                                             model_dir=model_path, device=device, style_captions=style_captions)
        if backend != "embedding":
            self._index_rules(self._rows)

    def _index_rules(self, rows):
        caption_chunks = [WORD_PATTERN.findall(normalize(row["caption"])) for row in rows]
        vectors = [None] * len(rows)
        if self._backend == "rules":
            grams = [_grams(chunks) for chunks in caption_chunks]
            frequency = Counter(gram for terms in grams for gram in terms)
            self._idf = {
                gram: 1.0 + math.log((len(rows) + 1) / (count + 1))
                for gram, count in frequency.items()
            }
            self._unseen_idf = 1.0 + math.log(len(rows) + 1)
            vectors = [self._vector(terms) for terms in grams]
        self._items = []
        for row, chunks, vector in zip(rows, caption_chunks, vectors):
            observed = motion_terms(row["caption"])
            # The caption generator describes the main movement first.
            main_clause = re.split(r"[，,。；;]", row["caption"], maxsplit=1)[0]
            pattern = row.get("motion_pattern", [])
            cues = observed.cues.union(row.get("texture_tags", []))
            # Amplitude describes the main movement, not every clause in the caption.
            if row.get("amplitude") in ("小", "中", "大"):
                cues = frozenset(cue for cue in cues if not cue.startswith("amplitude:"))
                cues |= {f"amplitude:{row['amplitude']}"}
            if "持续" in pattern:
                cues |= {"持续"}
            self._items.append(IndexedSample(
                sample=row,
                caption_key="".join(chunks),
                vector=vector,
                parts=observed.parts.union((event.part, event.side) for event in observed.events if event.part),
                events=observed.events,
                primary_events=motion_terms(main_clause).events,
                transitions=observed.transitions,
                cues=cues,
                tagged_events=tuple(TAG_EVENTS[tag] for tag in row.get("action_tags", []) if tag in TAG_EVENTS),
                phases=tuple(PHASE_EVENTS[tag] for tag in pattern if tag in PHASE_EVENTS),
            ))

    def _vector(self, grams: set[str]) -> dict[str, float]:
        weights = {
            gram: GRAM_WEIGHTS[len(gram)] * self._idf.get(gram, self._unseen_idf)
            for gram in sorted(grams)
        }
        size = math.sqrt(sum(weight ** 2 for weight in weights.values()))
        return {gram: weight / size for gram, weight in weights.items()}

    def style_details(self, clip_id: str) -> dict:
        style = self._styles[clip_id]
        evidence = self._evidence[clip_id]
        return {"rhythm": pace_label(style.rank("rhythm")), "motion_pace": pace_label(style.motion_rank),
                "motion_speed_m_s": style.speed, "music_bpm": style.bpm,
                "stages": evidence.stages, "short_hold": evidence.short_hold,
                "hold_offset": evidence.hold_offset if evidence.short_hold else None,
                "accent_offset": evidence.accent_offset if evidence.accent_strength >= 0.55 else None}

    def genre_options(self) -> list[dict]:
        return self._genres.options()

    def search(self, query: str, top_k: int | None = 10, *, genre: str | None = None) -> list[Match]:
        """Rank matches, optionally restricted by genre, with zero scores retained for top_k=None."""
        query, genres = self._genres.parse(query, genre)
        chunks = WORD_PATTERN.findall(normalize(query))
        if not chunks and genres is None:
            raise ValueError("请输入动作描述或选择舞种")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k 必须大于 0")
        allowed = [genres is None or GenreIndex.label(row) in genres for row in self._rows]
        if not any(allowed):
            if top_k is None:
                return [Match(0.0, row) for row in self._rows]
            return []
        if not chunks:
            scores = [1.0] * len(self._rows)
        else:
            scores = self._description_scores(query, chunks)
        results = [
            Match(score if eligible else 0.0, row)
            for score, eligible, row in zip(scores, allowed, self._rows, strict=True)
        ]

        # Python's stable sort preserves input order for tied scores.
        results.sort(key=lambda result: result.score, reverse=True)
        if top_k is None:
            return results
        return [result for result in results[:top_k] if result.score > 0]

    def _description_scores(self, query, chunks):
        if self._backend == "embedding":
            return self._text_index.similarities(query)
        terms = motion_terms(query)
        style = parse_style(query, terms.cues) if self._backend == "hybrid" else None
        paces = ()
        style_only = False
        similarities = None
        if style:
            paces = tuple((scope, target) for scope, target in style.paces if scope in self._pace_scopes)
            localized = any(part != "torso" or side for part, side in terms.parts)
            localized = localized or any(event.side or event.action in EXPLICIT_ACTIONS for event in terms.events)
            only_pause = all(event.action == "pause" for event in terms.events)
            has_style = bool(paces or style.amplitude or style.textures or style.pause
                             or style.beat or style.stretch or style.stages)
            style_only = has_style and not localized and (only_pause or bool(style.stages))
            similarities = self._text_index.similarities(query, style=style_only)
        return self._rule_scores(query, chunks, similarities, terms, style, paces, style_only)

    def _rule_scores(self, query, chunks, similarities, terms, style, paces, style_only):
        query_key = "".join(chunks)
        vector = self._vector(_grams(chunks)) if similarities is None else None
        parts = sorted(terms.parts) if not terms.events else []
        cues = set(terms.cues)
        if style and style.amplitude:
            cues.add(f"amplitude:{style.amplitude}")
        cue_weight, order_weight, pace_weight = 0.7, 1.4, 1.0
        max_coverage = (len(terms.events) + len(parts) + cue_weight * len(cues)
                        + order_weight * len(terms.transitions) + pace_weight * len(paces))

        required_events = ()
        required_order = ()
        style_feature_weight = self._style_feature_weight
        if style_only and (paces or style.pause or style.beat or style.stages):
            # Timing and ordered events have direct evidence that general semantic similarity can miss.
            style_feature_weight = max(style_feature_weight, EXPLICIT_STYLE_FEATURE_WEIGHT)
        if self._backend == "hybrid" and not style_only:
            required_events = tuple(event for event in terms.events
                                    if event.side or event.action in EXPLICIT_ACTIONS)
            required_order = terms.transitions

        for index, item in enumerate(self._items):
            if (any(not any(_supports_event(event, actual) for actual in item.events)
                    for event in required_events)
                    or any(not _supports_order(pair, item) for pair in required_order)):
                yield 0.0
                continue
            if item.caption_key == query_key:
                yield 1.0
                continue
            if similarities is None:
                shared = item.vector.keys() & vector.keys()
                text_score = (math.fsum(vector[gram] * item.vector[gram] for gram in shared)
                              if any(len(gram) > 1 for gram in shared) else 0.0)
                text_weight = TEXT_WEIGHT
            else:
                text_score = similarities[index]
                text_weight = EMBEDDING_WEIGHT
            clip_id = item.sample["clip_id"]
            profile = self._styles[clip_id]
            if style_only:
                fit = style_score(style, paces, profile, self._evidence[clip_id],
                                  item.sample.get("amplitude"), item.cues)
                yield style_feature_weight * fit + (1.0 - style_feature_weight) * text_score
                continue
            pace_total = sum(pace_score(target, profile.rank(scope)) for scope, target in paces)
            score = text_score
            if max_coverage:
                coverage = sum(_event_coverage(event, item) for event in terms.events)
                coverage += sum(max((_side_match(side, actual_side) for actual_part, actual_side in item.parts
                                     if part == actual_part), default=0.0) for part, side in parts)
                coverage += cue_weight * sum(cue in item.cues for cue in cues)
                coverage += order_weight * sum(_order_coverage(pair, item) for pair in terms.transitions)
                coverage += pace_weight * pace_total
                score = (1.0 - text_weight) * coverage / max_coverage + text_weight * text_score
                if terms.events:
                    primary_coverage = sum(_best_event_match(event, item.primary_events) for event in terms.events)
                    score *= 0.97 + 0.03 * primary_coverage / len(terms.events)
            yield min(1.0, score)


def main():
    parser = argparse.ArgumentParser(description="按中文文本描述检索 AtomicDance 动作")
    parser.add_argument("query", nargs="?", default="", help="动作描述，可以包含舞种")
    parser.add_argument("--genre", help="只在指定舞种中检索，例如 Hip-Hop 或 Popping")
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES, help="样本 JSONL 文件")
    parser.add_argument("--backend", choices=BACKENDS, default="hybrid", help="评分方式，默认 hybrid")
    parser.add_argument("--model-dir", type=Path, help="本地 Qwen3-Embedding-0.6B 模型目录")
    parser.add_argument("--device", default="cuda", help="推理设备，例如 cuda:0")
    parser.add_argument("--style-feature-weight", type=float, default=DEFAULT_STYLE_FEATURE_WEIGHT,
                        help="混合检索中质感和幅度描述的特征权重，默认 0.60")
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--top-k", type=int, default=10, help="返回条数，默认 10")
    limit.add_argument("--all", action="store_true", help="返回所有样本的分数，包含 0 分")
    parser.add_argument("--json", action="store_true", help="输出 JSON 数组，保留原始样本字段")
    args = parser.parse_args()
    try:
        # Keep library diagnostics separate from the CLI's machine-readable output.
        with redirect_stdout(sys.stderr):
            retriever = MotionRetriever(args.samples, backend=args.backend, model_dir=args.model_dir,
                                        device=args.device, style_feature_weight=args.style_feature_weight)
            matches = retriever.search(args.query, top_k=None if args.all else args.top_k, genre=args.genre)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if args.json:
        output = [{"score": match.score, "sample": match.sample} for match in matches]
        print(json.dumps(output, ensure_ascii=False))
    elif matches:
        print("score\tclip_id\tsample_index\tstart_frame\tend_frame\tcaption")
        for match in matches:
            item = match.sample
            columns = [item.get(field, "") for field in ("clip_id", "sample_index", "start_frame", "end_frame", "caption")]
            print(f"{match.score:.4f}", *columns, sep="\t")
    else:
        print("没有匹配的动作。")


if __name__ == "__main__":
    main()
