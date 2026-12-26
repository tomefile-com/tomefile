from tomefile.embedding import embed_texts
from tests.support import fake_embed


class _BatchEmbed:
    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def __call__(self, text: str) -> list[float]:
        return fake_embed(text)

    def many(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if len(texts) > 2:
            raise RuntimeError("batch too large")
        return [fake_embed(text) for text in texts]


def test_embed_texts_falls_back_when_a_batch_fails() -> None:
    embed = _BatchEmbed()
    texts = ["a", "b", "c"]
    vectors = embed_texts(embed, texts, batch_size=0)
    assert vectors == [fake_embed(text) for text in texts]
    assert embed.batches[0] == ["a", "b", "c"]
    assert ["a", "b"] in embed.batches


def test_embed_texts_without_many_stays_sequential() -> None:
    seen: list[str] = []

    def embed(text: str) -> list[float]:
        seen.append(text)
        return fake_embed(text)

    vectors = embed_texts(embed, ["one", "two"], batch_size=0)
    assert seen == ["one", "two"]
    assert vectors == [fake_embed("one"), fake_embed("two")]
