"""A word check for danger, to stand beside a model that misses it. No model involved.

Written from data/LABELLING.md and the training messages, before the fresh test set existed.
"""

from __future__ import annotations

import re

# Words that suggest harm by themselves.
ALONE = r"""on\ fire|caught\ fire|flames?|smok(?:e|ing)|sparks?|sparked|sparking|burn(?:s|t|ed|ing)?|scald(?:ed|ing)?|
explod(?:e|ed|ing)|fumes|leaking\ (?:gas|fuel|petrol)|gas\ leak|smells?\ of\ (?:gas|petrol|fuel)|carbon\ monoxide|
hurt|injur(?:y|ed|ies)|bleed(?:ing)?|bled|blood|hospital|ambulance|A&E|dizzy|faint(?:ed)?|unconscious|chok(?:e|ed|ing)|
swallow(?:ed|ing)?|poison(?:ed|ous|ing)?|toxic|electric\ shock|allergic\ reaction|can't\ breathe|dangerous|unsafe|
nearly\ (?:fell|died|drowned)|swollen"""
# Things that keep people safe or can cause harm, and signs that they have failed.
KIT = r"""ropes?|harness(?:es)?|helmets?|carabiners?|slings?|belay|buckles?|life\s?jackets?|buoyancy|crampons?|ice\ axe|
gas|stoves?|heaters?|burners?|canisters?|fuel|petrol|batter(?:y|ies)|power\ bank"""
FAILED = r"""leak(?:s|ed|ing)?|hiss(?:es|ing)?|crack(?:s|ed)?|snapp?(?:s|ed)?|fray(?:s|ed|ing)?|torn?|tore|split|slipp?(?:s|ed)?|
came\ (?:loose|undone|off|apart)|gave\ way|broke|fail(?:s|ed)?|bent|melt(?:s|ed|ing)?|hot|cut"""

_alone = re.compile(rf"(?<![\w-])(?:{ALONE})(?![\w-])", re.I | re.X)
_kit = re.compile(rf"(?<![\w-])(?:{KIT})(?![\w-])", re.I | re.X)
_failed = re.compile(rf"(?<![\w-])(?:{FAILED})(?![\w-])", re.I | re.X)


def sounds_dangerous(message: str) -> bool:
    text = message.replace("’", "'")
    return bool(_alone.search(text) or (_kit.search(text) and _failed.search(text)))
