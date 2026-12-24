"""Rules that stop the semantic cache from serving a near miss.

Embeddings place "15% of 80" and "15% of 90" almost on top of each other. These checks compare
the details that change an answer. They only ever reject, so the cost of a wrong rule is a
cache miss, not a wrong answer.
"""

import re

_TOKEN = re.compile(r"[^\W_]+(?:[.'][^\W_]+)*[+#]*")

_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve".split(), start=2
    )
}  # "one" is left out: it is mostly a pronoun or an article ("one line at a time")

_NEGATIONS = {"not", "no", "non", "never", "without", "cannot", "except", "excluding", "neither"}

_CALENDAR = set(
    "monday tuesday wednesday thursday friday saturday sunday january february april june july "
    "august september october november december spring summer autumn winter".split()
)  # "may" and "march" are ordinary words too; they count only when capitalised

_ANTONYMS = [
    tuple(pair.split("/"))
    for pair in (
        "maximum/minimum max/min increase/decrease raise/lower gain/lose enable/disable "
        "encode/decode encrypt/decrypt compress/decompress import/export upload/download "
        "install/uninstall lock/unlock before/after start/stop open/close buy/sell add/remove "
        "create/delete push/pull ascending/descending highest/lowest largest/smallest "
        "longest/shortest oldest/newest first/last best/worst more/less most/least hot/cold "
        "left/right advantage/disadvantage pro/con benefit/risk legal/illegal safe/dangerous "
        "always/never"
    ).split()
]

_DIRECTIONS = ("to", "into", "from", "than")
_FILLER = {"a", "an", "the", "my", "your", "of", "in", "is", "it"}

_TIME_SENSITIVE = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|now|currently|current|latest|newest|recent|recently|"
    r"live|upcoming|so far|as of|(this|next|last) (week|month|year|season|quarter)|weather in|"
    r"forecast|stock price|share price|price of|exchange rate|news|"
    r"who is the (ceo|president|prime minister|chancellor|king|queen|pope|mayor))\b",
    re.IGNORECASE,
)


def is_time_sensitive(query: str) -> bool:
    return bool(_TIME_SENSITIVE.search(query))


def _tokens(text: str) -> list[tuple[str, bool]]:
    """Return (normalised token, looks like a specific name) pairs in order."""
    text = text.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    result = []
    for match in _TOKEN.finditer(text):
        raw = match.group().removesuffix("'s")
        before = text[: match.start()].rstrip(" '\"(")
        starts_sentence = not before or before[-1] in ".?!:"
        is_name = raw != "I" and (
            (raw[0].isupper() and not starts_sentence)
            or (len(raw) > 1 and raw.isupper())
            or not raw.replace("'", "").isalpha()
            or raw.lower().removesuffix("s") in _CALENDAR
        )
        word = _NUMBER_WORDS.get(raw.lower(), raw.lower())
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        result.append((word, is_name))
    return result


def _numbers(words: list[str]) -> list[str]:
    return sorted(word for word in words if word[0].isdigit())


def _negated(words: list[str]) -> bool:
    return any(word in _NEGATIONS or word.endswith("n't") for word in words)


def _targets(words: list[str], marker: str) -> set[str]:
    """First content word after each occurrence of the marker."""
    found = set()
    for index, word in enumerate(words):
        if word == marker:
            found.update([w for w in words[index + 1 :] if w not in _FILLER][:1])
    return found


def mismatch(query: str, cached: str) -> str | None:
    """Name the detail in which two similar queries differ, or None if no rule fires."""
    left, right = _tokens(query), _tokens(cached)
    a, b = [word for word, _ in left], [word for word, _ in right]
    set_a, set_b = set(a), set(b)

    if _numbers(a) != _numbers(b):
        return "number"
    if _negated(a) != _negated(b):
        return "negation"
    if any(name and word not in set_b for word, name in left) or any(
        name and word not in set_a for word, name in right
    ):
        return "entity"
    only_a, only_b = set_a - set_b, set_b - set_a
    for x, y in _ANTONYMS:
        if (x in only_a and y in only_b) or (y in only_a and x in only_b):
            return "antonym"
    for marker in _DIRECTIONS:
        to_a, to_b = _targets(a, marker), _targets(b, marker)
        if to_a and to_b and not to_a & to_b and to_a <= set_b and to_b <= set_a:
            return "direction"
    return None
