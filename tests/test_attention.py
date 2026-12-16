import torch
from sera_seg.five_model import FiveDatasetSegmentation
from sera_seg.five_population_attention import RegionalAttentionBlock
from sera_seg.crossed_response import RegionalResponse
from sera_seg.care_dynamic_medsam2 import run_static_and_dynamic_medsam2


def test_region_order():
    torch.manual_seed(11)
    block = RegionalAttentionBlock(width=16, heads=4, inner=32)
    tokens = torch.randn(3, 16)
    bias = torch.randn(4, 3, 3)
    order = torch.tensor([2, 0, 1])
    reordered = block(tokens[order], bias[:, order][:, :, order])
    torch.testing.assert_close(reordered, block(tokens, bias)[order])
