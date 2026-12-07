from app.services.summary import group_sections, sample_sections


def test_group_sections_respects_limit() -> None:
    sections = group_sections(["a" * 400] * 10, max_chars=1000)

    assert len(sections) > 1
    assert all(len(section) <= 1000 for section in sections)


def test_sample_sections_keeps_first_and_last() -> None:
    sections = [str(i) for i in range(20)]

    sampled = sample_sections(sections, limit=4)

    assert len(sampled) == 4
    assert sampled[0] == "0"
    assert sampled[-1] == "19"
