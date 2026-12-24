import pytest

from llm_router_cache.cache import AnswerCache, namespace_key
from llm_router_cache.embeddings import HashEmbedder


class Clock:
    now = 1_000.0

    def __call__(self) -> float:
        return self.now


def vector(text):
    return HashEmbedder().embed([text])[0]


def put(cache, query, answer="answer", namespace="ns"):
    cache.put(
        namespace, query, vector(query), answer=answer, model="m", input_tokens=1, output_tokens=2
    )


def similar(cache, query, namespace="ns"):
    return cache.find_similar(namespace, query, vector(query))


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cache(clock):
    return AnswerCache(":memory:", threshold=0.7, ttl_s=60, max_entries=3, clock=clock)


def test_exact_and_similar_queries_hit(cache):
    put(cache, "how do i list files in linux")
    assert cache.get_exact("ns", "how do i list files in linux").answer == "answer"
    assert cache.get_exact("ns", "how can i list files in linux") is None
    result = similar(cache, "how can i list files in linux")
    assert result.entry.answer == "answer"
    assert 0.7 <= result.similarity < 1


def test_dissimilar_query_misses(cache):
    put(cache, "how do i list files in linux")
    assert similar(cache, "best pasta recipe for winter").entry is None


def test_guard_rejects_and_falls_through_to_the_next_candidate(cache):
    put(cache, "how do i print 50 lines of a file", "fifty")
    put(cache, "how can i print 5 lines of a file", "five")
    result = similar(cache, "how do i print 5 lines of a file")
    assert result.entry.answer == "five"
    assert result.rejections == {"number": 1}


def test_namespaces_are_isolated(cache):
    put(cache, "same question", namespace="tenant-a")
    assert cache.get_exact("tenant-b", "same question") is None
    assert similar(cache, "same question", namespace="tenant-b").entry is None


def test_namespace_key_does_not_confuse_field_boundaries():
    assert namespace_key(tenant="ab", system="c") != namespace_key(tenant="a", system="bc")


def test_entries_expire(cache, clock):
    put(cache, "question")
    clock.now += 61
    assert cache.get_exact("ns", "question") is None
    assert similar(cache, "question").entry is None
    put(cache, "another")
    assert len(cache) == 1  # the expired row is gone


def test_least_recently_used_entry_is_evicted(cache, clock):
    for name in ("a", "b", "c"):
        put(cache, name)
        clock.now += 1
    cache.get_exact("ns", "a")
    clock.now += 1
    put(cache, "d")
    assert len(cache) == 3
    assert cache.get_exact("ns", "b") is None
    assert cache.get_exact("ns", "a") is not None


def test_answers_survive_a_restart(tmp_path):
    options = {"threshold": 0.7, "ttl_s": 60, "max_entries": 10}
    first = AnswerCache(str(tmp_path / "cache.db"), **options)
    put(first, "question")
    first.close()
    second = AnswerCache(str(tmp_path / "cache.db"), **options)
    assert second.get_exact("ns", "question").answer == "answer"
    assert similar(second, "question").entry is not None
