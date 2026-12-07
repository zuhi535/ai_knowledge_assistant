from app.rag.prompt import ContextPassage, build_messages, extract_citations


def test_build_messages_numbers_sources_and_shows_pages() -> None:
    passages = [
        ContextPassage("a.pdf", 3, "Első részlet."),
        ContextPassage("b.txt", None, "Második részlet."),
    ]

    messages = build_messages("Mi a kérdés?", passages)

    assert messages[0]["role"] == "system"
    user = messages[1]["content"]
    assert "[1] a.pdf, 3. oldal\nElső részlet." in user
    assert "[2] b.txt\nMásodik részlet." in user
    assert user.endswith("Kérdés: Mi a kérdés?")


def test_extract_citations_handles_lists_and_out_of_range() -> None:
    answer = "Ez igaz [1], és az is [3, 2]. Ez nem létezik [9]."

    assert extract_citations(answer, max_ref=3) == [1, 2, 3]
    assert extract_citations("Nincs hivatkozás.", max_ref=3) == []
