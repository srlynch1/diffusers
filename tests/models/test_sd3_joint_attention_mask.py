# coding=utf-8
import torch
from diffusers.models.attention_processor import Attention, JointAttnProcessor2_0
from ..testing_utils import enable_full_determinism, torch_device
enable_full_determinism()

class TestSD3JointAttentionMaskProcessor:
    def test_joint_attention_mask_makes_padding_invariant(self):
        attn = Attention(
            query_dim=32, added_kv_proj_dim=32, dim_head=8, heads=4, out_dim=32,
            context_pre_only=False, bias=True, processor=JointAttnProcessor2_0(), eps=1e-6,
        ).eval().to(torch_device)
        batch_size, image_seq_len, short_text_len, long_text_len, dim = 1, 64, 20, 40, 32
        gen = torch.Generator(device=torch_device).manual_seed(0)
        hidden_states = torch.randn(batch_size, image_seq_len, dim, generator=gen, device=torch_device)
        encoder_short = torch.randn(batch_size, short_text_len, dim, generator=gen, device=torch_device)
        encoder_long = torch.zeros(batch_size, long_text_len, dim, device=torch_device, dtype=encoder_short.dtype)
        encoder_long[:, :short_text_len] = encoder_short
        mask_short = torch.ones((batch_size, short_text_len), device=torch_device)
        mask_long = torch.zeros((batch_size, long_text_len), device=torch_device)
        mask_long[:, :short_text_len] = 1.0
        with torch.no_grad():
            out_s_hs, out_s_enc = attn(hidden_states=hidden_states, encoder_hidden_states=encoder_short, attention_mask=mask_short)
            out_l_hs, out_l_enc = attn(hidden_states=hidden_states, encoder_hidden_states=encoder_long, attention_mask=mask_long)
        assert (out_s_hs - out_l_hs).abs().max().item() < 1e-5
        assert (out_s_enc - out_l_enc[:, :short_text_len]).abs().max().item() < 1e-5
