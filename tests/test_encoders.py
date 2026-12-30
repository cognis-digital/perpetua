"""Both retrieval agents must use the same vector space for reads and writes."""
from perpetua.agents import PerpetuaAgent, TopKRAGAgent
from perpetua.embedding import HashedEncoder, embed
from perpetua.harness import horizon_sweep
from perpetua.store import PerpetuaStore


class ToyEncoder:
    dim = 2

    def __init__(self):
        self.seen = []
        self.comparisons = 0

    def embed(self, text):
        self.seen.append(text)
        return [1., 0.] if text in {"home", "Denver"} else [0., 1.]

    def cosine(self, a, b):
        self.comparisons += 1
        return sum(x * y for x, y in zip(a, b))


def test_default_encoder_preserves_hashes_and_custom_dimensions():
    for dim in (32, 128):
        assert HashedEncoder(dim).embed("tea") == embed("tea", dim)
        assert PerpetuaStore(dim=dim).observe("tea").vec == embed("tea", dim)
        rag = TopKRAGAgent(dim=dim)
        rag.observe("tea")
        assert rag.items[0][1] == embed("tea", dim)


def test_encoder_controls_both_sides_of_retrieval():
    for cls in (TopKRAGAgent, PerpetuaAgent):
        encoder = ToyEncoder()
        agent = cls(k=1, encoder=encoder)
        agent.observe("tea", step=1)
        agent.observe("Denver", step=2)
        assert agent.build_context("home") == "Denver"
        assert encoder.seen == ["tea", "Denver", "home"]
        assert encoder.comparisons == 2


def test_content_address_is_independent_of_encoder():
    custom = PerpetuaStore(encoder=ToyEncoder())
    assert custom.dim == 2
    assert custom.observe("tea").addr == PerpetuaStore().observe("tea").addr


def test_sweep_passes_encoder_to_both_retrieval_agents_only():
    encoder = ToyEncoder()
    rows = horizon_sweep(sessions_list=[2], turns_per_session=2, encoder=encoder)
    assert len(rows) == 4
    assert encoder.seen.count("What is my secret number 0?") == 2
    assert encoder.comparisons > 0
