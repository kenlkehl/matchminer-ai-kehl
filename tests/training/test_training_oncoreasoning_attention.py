"""Packed rows of a (tiny, random) Gemma 4 text model: each document's output equals its own run's, whatever is packed
with it. Needs a CUDA GPU with flash attention."""
import pytest
import torch

from matchminer_ai.training.oncoreasoning import gemma_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def tiny_model():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
    config = Gemma4TextConfig(
        vocab_size=512, vocab_size_per_layer_input=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, global_head_dim=64, hidden_size_per_layer_input=16,
        num_kv_shared_layers=0, sliding_window=8, max_position_embeddings=4096,
        layer_types=['sliding_attention', 'full_attention'] * 2)
    torch.manual_seed(0)
    return Gemma4ForCausalLM(config).cuda().eval()


def run(model, documents):
    ids = torch.cat(documents)[None].cuda()
    positions = torch.cat([torch.arange(len(d)) for d in documents])[None].cuda()
    gemma_attention.set_documents(positions)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        return model.model(input_ids=ids, position_ids=positions, use_cache=False).last_hidden_state[0].float()


def test_packed_documents_do_not_see_each_other():
    gemma_attention.register()
    model = tiny_model()
    model.set_attn_implementation(gemma_attention.IMPLEMENTATION)
    documents = [torch.randint(1, 512, (n,)) for n in (40, 17, 65)]
    packed = run(model, documents)
    at = 0
    for d in documents:
        assert torch.allclose(packed[at:at + len(d)], run(model, [d]), atol=0.05)
        at += len(d)
    # changing the first document leaves the later ones exactly as they were
    changed = run(model, [torch.randint(1, 512, (40,)), *documents[1:]])
    assert torch.equal(changed[40:], packed[40:]) and not torch.allclose(changed[:40], packed[:40], atol=0.05)


def test_varlen_matches_sdpa():
    gemma_attention.register()
    model = tiny_model()
    d = torch.randint(1, 512, (50,))
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        reference = model.model(input_ids=d[None].cuda(), use_cache=False).last_hidden_state[0].float()
    model.set_attn_implementation(gemma_attention.IMPLEMENTATION)
    assert torch.nn.functional.cosine_similarity(run(model, [d]), reference, dim=-1).min() > 0.99


def test_a_row_must_start_with_a_document():
    with pytest.raises(ValueError):
        gemma_attention.set_documents(torch.tensor([[3, 4, 0, 1]]))


def test_saved_weights_keep_the_text_models_own_names(tmp_path):
    """The Trainer resumes with a non-strict load_state_dict, so renamed weights would be skipped silently."""
    from safetensors import safe_open
    tiny_model().save_pretrained(tmp_path / 'a')
    model = gemma_attention.load_text_model(tmp_path / 'a')
    model.save_pretrained(tmp_path / 'b')
    with safe_open(tmp_path / 'b' / 'model.safetensors', 'pt') as f:
        saved = set(f.keys())
    assert set(model.state_dict()) - saved <= {'lm_head.weight'} and saved <= set(model.state_dict())
