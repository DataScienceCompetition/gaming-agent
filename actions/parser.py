"""Pure parser from option-grammar text lines to `Option` objects."""
from __future__ import annotations

import re

from gga.protocol import normalize_key, valid_key
from perception.frame.scene import COLOURS

from .types import MAX_OPTIONS, MOUSE_KINDS, REGIONS, SALIENT, Option


def parse_option(line: str) -> Option | None:
    """Parse one grammar line into an Option, or return None if invalid."""
    text = line.strip().strip("-*•`'\" \t")
    text = re.sub(r"^\d+[.)]\s*", "", text)
    note = ""
    if "|" in text:
        text, note = (part.strip() for part in text.split("|", 1))
    words = text.split(None, 1)
    if not words:
        return None
    kind = words[0].lower().rstrip(":")
    kind = {"press": "tap", "move": "toward", "avoid": "away", "shoot": "fire"}.get(kind, kind)
    rest = words[1].strip() if len(words) > 1 else ""
    if kind == "wait" and not rest:
        return Option("wait", "wait", note=note[:80])
    if kind in ("hold", "tap"):
        keys = [normalize_key(k) for k in re.split(r"\s*\+\s*|\s+and\s+|\s*,\s*", rest) if k.strip()]
        if not keys or len(keys) > (1 if kind == "tap" else 3) or not all(valid_key(k) for k in keys):
            return None
        if len(set(keys)) != len(keys):
            return None
        return Option(f"{kind} {'+'.join(keys)}", kind, keys=tuple(keys), note=note[:80])
    if kind in ("toward", "away"):
        colour = rest.lower().replace("the ", "").strip()
        colour = {"gray": "white", "grey": "white", "violet": "purple", "magenta": "pink"}.get(colour, colour)
        return Option(f"{kind} {colour}", kind, target=colour, note=note[:80]) if colour in COLOURS else None
    if kind in MOUSE_KINDS:
        target = rest.lower().replace(" ", "")
        if target in ("centre", "middle"):
            target = "center"
        if target in REGIONS or target in SALIENT:
            return Option(f"{kind} {target}", kind, target=REGIONS.get(target, target), note=note[:80])
        match = re.fullmatch(r"(\d{1,3})%?,(\d{1,3})%?", target)
        if match:
            x, y = (min(max(int(v), 2), 98) for v in match.groups())
            return Option(f"{kind} {x}%,{y}%", kind, target=(x / 100, y / 100), note=note[:80])
    return None


def parse_options(lines: list[str]) -> list[Option]:
    """Parse grammar lines into at most MAX_OPTIONS distinct options."""
    seen, out = set(), []
    for line in lines:
        option = parse_option(line)
        if option and option.label not in seen:
            seen.add(option.label)
            out.append(option)
        if len(out) == MAX_OPTIONS:
            break
    return out
