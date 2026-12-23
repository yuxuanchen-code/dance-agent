"""Resolve genre names and aliases against the dance library's source labels."""

from collections import Counter
import re
import unicodedata


ALIASES = {
    "LA-style Hip-Hop": ("LA Hip-Hop", "LA式嘻哈", "LA风格嘻哈", "洛杉矶风格嘻哈"),
    "Middle Hip-Hop": ("Middle-style Hip-Hop", "Middle式嘻哈", "Middle风格嘻哈"),
    "Popping": ("震感舞", "机械舞"),
    "Locking": ("锁舞", "锁舞风格"),
    "Breaking": ("Breakdance", "B-boying", "B-boy", "霹雳舞", "地板舞"),
    "Waacking": ("甩手舞",),
    "Krump": ("Krumping",),
    "House": ("House Dance", "浩室舞"),
    "Street Jazz": ("街头爵士", "街爵"),
    "Ballet Jazz": ("芭蕾爵士",),
}
FAMILIES = {
    "Hip-Hop": (("LA-style Hip-Hop", "Middle Hip-Hop"), ("嘻哈", "嘻哈舞")),
    "Jazz": (("Street Jazz", "Ballet Jazz"), ("爵士", "爵士舞")),
}
_DASHES = str.maketrans({ch: "-" for ch in "‐‑‒–—―−"})
_SEPARATORS = re.compile(r"[\s_-]+")
_GENRE_ONLY = re.compile(r"(?:帮我|给我|我想要|想要|找|来|一段|一个|的|舞蹈|舞步|舞|动作|"
                         r"片段|风格|之类|或|和|以及|[\s,、，.。])+")
_PUNCTUATION = " \t\r\n,，、;；:：.!?。！？"


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().translate(_DASHES)


def _key(text: str) -> str:
    return _SEPARATORS.sub("", _fold(text))


def _pattern(alias: str) -> str:
    words = _SEPARATORS.split(_fold(alias).strip())
    phrase = r"[\s_-]*".join(map(re.escape, words))
    if re.match(r"[a-z0-9]", words[0]):
        phrase = r"(?<![a-z0-9])" + phrase
    if re.search(r"[a-z0-9]$", words[-1]):
        phrase += r"(?![a-z0-9])"
    return phrase


class GenreIndex:
    def __init__(self, rows: list[dict]):
        catalogue = {
            row["source_genre"].strip() for row in rows
            if isinstance(row.get("source_genre"), str) and row["source_genre"].strip()
        }
        self.counts = Counter(self.label(row) for row in rows)
        self._aliases = {}

        def register(alias: str, labels):
            self._aliases[_key(alias)] = frozenset(labels)
            spellings.setdefault(_key(alias), alias)

        spellings = {}
        for label, aliases in ALIASES.items():
            for alias in (label, *aliases):
                register(alias, (label,))
        for label, (members, aliases) in FAMILIES.items():
            for alias in (label, *aliases):
                register(alias, members)
        for label in sorted(catalogue):
            register(label, (label,))
        for row in rows:
            code, label = row.get("source_genre_code"), self.label(row)
            if label and isinstance(code, str) and code.strip():
                register(code, (label,))

        patterns = [_pattern(alias) for alias in sorted(spellings.values(), key=lambda word: -len(_key(word)))]
        self._pattern = re.compile("|".join(patterns))

    @staticmethod
    def label(row: dict) -> str:
        raw = row.get("source_genre")
        return raw.strip() if isinstance(raw, str) else ""

    def options(self) -> list[dict]:
        groups = [
            {"value": family, "label": f"{family}（全部）", "count": total}
            for family, (members, _) in FAMILIES.items()
            if (total := sum(self.counts[label] for label in members))
        ]
        return groups + [
            {"value": label, "label": label, "count": self.counts[label]}
            for label in sorted(self.counts) if label
        ]

    def parse(self, query: str, selected: str | None) -> tuple[str, frozenset[str] | None]:
        names = set()

        def remove(match):
            names.update(self._aliases[_key(match.group())])
            return " "

        remaining = self._pattern.sub(remove, _fold(query)).strip(_PUNCTUATION)
        if names and _GENRE_ONLY.fullmatch(remaining):
            remaining = ""
        if not names:
            remaining = query
        requested = frozenset(names) if names else None
        if selected and selected.strip():
            chosen = self._aliases.get(_key(selected))
            if chosen is None:
                raise ValueError(f"未知舞种：{selected}")
            requested = chosen if requested is None else requested & chosen
        return remaining, requested
