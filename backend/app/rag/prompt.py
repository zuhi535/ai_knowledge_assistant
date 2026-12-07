import re
from collections.abc import Sequence
from dataclasses import dataclass

NO_ANSWER_TEXT = (
    "A feltöltött dokumentumok nem tartalmaznak elegendő információt a kérdés megválaszolásához."
)

SYSTEM_PROMPT = f"""Te egy pontos dokumentumkérdező asszisztens vagy. \
Kizárólag az alább megadott, számozott forrásrészletek alapján válaszolj.

Szabályok:
1. Csak a forrásokban szereplő információt használd, a saját tudásodat soha.
2. Minden állítás végén jelöld a forrás számát szögletes zárójelben, például [1] vagy [2].
3. Ha a forrásokból nem derül ki a válasz, pontosan ezt a mondatot írd, mást ne: {NO_ANSWER_TEXT}
4. A kérdés nyelvén válaszolj, tömören és érthetően."""

SUMMARY_SYSTEM_PROMPT = (
    "Te egy szövegösszefoglaló asszisztens vagy. Magyarul, tömören, pontokba szedve foglalod "
    "össze a kapott szöveget. Kizárólag a szövegben szereplő információt használhatod."
)

_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class ContextPassage:
    filename: str
    page_number: int | None
    text: str


def format_context(passages: Sequence[ContextPassage]) -> str:
    blocks = []
    for number, passage in enumerate(passages, start=1):
        page = f", {passage.page_number}. oldal" if passage.page_number else ""
        blocks.append(f"[{number}] {passage.filename}{page}\n{passage.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, passages: Sequence[ContextPassage]) -> list[dict[str, str]]:
    user_content = f"Források:\n\n{format_context(passages)}\n\nKérdés: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def extract_citations(answer: str, max_ref: int) -> list[int]:
    """A válaszban hivatkozott forrásszámok ([1], [2, 3]), a létező tartományra szűrve."""
    refs: set[int] = set()
    for match in _CITATION_RE.finditer(answer):
        for number in re.findall(r"\d+", match.group(1)):
            if 1 <= int(number) <= max_ref:
                refs.add(int(number))
    return sorted(refs)


def single_summary_messages(text: str) -> list[dict[str, str]]:
    prompt = (
        "Készíts rövid, jól strukturált összefoglalót (legfeljebb 8 pont) "
        f"az alábbi dokumentumról:\n\n{text}"
    )
    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def section_summary_messages(text: str) -> list[dict[str, str]]:
    prompt = f"Foglald össze az alábbi szövegrészletet 3-6 pontban:\n\n{text}"
    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def combine_summary_messages(partials: str) -> list[dict[str, str]]:
    prompt = (
        "Az alábbi részösszefoglalók ugyanannak a dokumentumnak egymás utáni szakaszaiból "
        "készültek. Készíts belőlük egyetlen, összefüggő összefoglalót a teljes dokumentumról "
        f"(legfeljebb 10 pont):\n\n{partials}"
    )
    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
