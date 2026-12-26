"""Attention for packed rows of a text-only Gemma 4 / MedGemma 2 model, so that packed examples never see each other.

Each row holds many examples back to back. Neither of transformers' ready-made ways works for a 75,000-token row on
these models: a dense mask is far too large, and the global layers' heads (512 wide) are refused by flash attention and
crash flex attention. So, by layer type:

- sliding-window layers (most of them): PyTorch's variable-length flash attention over all documents at once;
- global layers: memory-efficient causal attention, one document at a time.

``set_documents`` gives the current row's document lengths before its forward pass. Gradient checkpointing repeats the
forward pass during backward, so the lengths must not change until backward is done.
"""
IMPLEMENTATION = 'varlen'
_ROW = {}


def set_documents(position_ids):
    """Read the row's documents from its position ids, which restart at 0 at each document."""
    import torch
    if position_ids.shape[0] != 1:
        raise ValueError('packed rows are one per micro-batch')
    positions = position_ids[0]
    starts = torch.nonzero(positions == 0).flatten().tolist()
    bounds = [*starts, len(positions)]
    if not starts or starts[0] != 0:
        raise ValueError('a packed row must start with a document')
    _ROW.update(bounds=bounds, longest=max(b - a for a, b in zip(bounds, bounds[1:])),
                offsets=torch.tensor(bounds, dtype=torch.int32, device=positions.device))


def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.varlen import varlen_attn
    query, key, value = (x.to(torch.bfloat16) for x in (query, key, value))
    if module.layer_type == 'sliding_attention':
        flat = [x.transpose(1, 2).flatten(0, 1) for x in (query, key, value)]
        out = varlen_attn(*flat, _ROW['offsets'], _ROW['offsets'], _ROW['longest'], _ROW['longest'], scale=scaling,
                          window_size=(module.config.sliding_window - 1, 0), enable_gqa=True)
        return out[None], None
    repeat = query.shape[1] // key.shape[1]
    key, value = (x.repeat_interleave(repeat, dim=1) for x in (key, value))
    bounds = _ROW['bounds']
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        parts = [F.scaled_dot_product_attention(query[:, :, a:b], key[:, :, a:b], value[:, :, a:b], is_causal=True,
                                                scale=scaling) for a, b in zip(bounds, bounds[1:])]
    return torch.cat(parts, 2).transpose(1, 2), None


def register():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface
    AttentionInterface.register(IMPLEMENTATION, attention)
    AttentionMaskInterface.register(IMPLEMENTATION, lambda *args, **kwargs: None)


def is_gemma4(config):
    return config.model_type in ('gemma4', 'gemma4_text')


def load_text_model(path, revision=None, **kwargs):
    """The language model alone (``Gemma4ForCausalLM``) from a multimodal or an already text-only checkpoint; the
    vision and audio weights are left out."""
    from transformers import AutoConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
    config = AutoConfig.from_pretrained(path, revision=revision)
    model, info = Gemma4ForCausalLM.from_pretrained(
        path, revision=revision, config=getattr(config, 'text_config', config),
        key_mapping={r'^model\.language_model\.': 'model.'}, output_loading_info=True, **kwargs)
    unexpected = [k for k in info['unexpected_keys'] if not any(part in k for part in ('vision', 'audio'))]
    if info['missing_keys'] or unexpected:
        raise RuntimeError(f"the language model did not load whole: missing {sorted(info['missing_keys'])[:5]}, "
                           f'unexpected {unexpected[:5]}')
    # Save under the text model's own names. transformers would otherwise restore the multimodal names, which the
    # Trainer's resume (a non-strict load_state_dict) skips without an error.
    model._weight_conversions = []
    return model


def freeze_embeddings(model):
    """Freeze the token tables (tied to the output layer, and the per-layer table): two thirds of the parameters,
    mostly rows of other languages, which this data would leave untrained anyway."""
    for name, parameter in model.named_parameters():
        if name.endswith(('embed_tokens.weight', 'embed_tokens_per_layer.weight')):
            parameter.requires_grad_(False)
