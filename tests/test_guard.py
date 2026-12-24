import pytest

from llm_router_cache.guard import is_time_sensitive, mismatch


@pytest.mark.parametrize(
    ("rule", "a", "b"),
    [
        ("number", "Convert 20 miles to km", "Convert 200 miles to km"),
        ("number", "Name three rivers in Asia", "Name five rivers in Asia"),
        ("negation", "Which metals are magnetic?", "Which metals are not magnetic?"),
        ("negation", "Why should I use goto?", "Why shouldn't I use goto?"),
        ("entity", "Who founded Netflix?", "Who founded Spotify?"),
        ("entity", "How do I read a file in C?", "How do I read a file in C++?"),
        ("entity", "Is it hot in Rome in june?", "Is it hot in Rome in december?"),
        ("antonym", "How do I compress a folder?", "How do I decompress a folder?"),
        ("direction", "Convert XML to CSV", "Convert CSV to XML"),
        ("direction", "Is gold denser than lead?", "Is lead denser than gold?"),
    ],
)
def test_rejects_near_misses_in_both_directions(rule, a, b):
    assert mismatch(a, b) == rule
    assert mismatch(b, a) == rule


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("How do I list files in Linux?", "In Linux, how can I list files?"),
        ("Give me 3 tips for Rome", "Give me three tips for Rome"),
        (
            "What is Newton's first law?",
            "Explain Newton\N{RIGHT SINGLE QUOTATION MARK}s first law.",
        ),
        ("How do I move from MySQL to Postgres?", "How do I move to Postgres from MySQL?"),
        ("Is the shop open on Mondays?", "Is the shop open on Monday?"),
    ],
)
def test_accepts_paraphrases(a, b):
    assert mismatch(a, b) is None


def test_time_sensitive_queries():
    assert is_time_sensitive("What is the weather in Paris today?")
    assert is_time_sensitive("Who is the CEO of Intel?")
    assert not is_time_sensitive("What is the boiling point of water?")
    assert not is_time_sensitive("What do you know about knowledge graphs?")
