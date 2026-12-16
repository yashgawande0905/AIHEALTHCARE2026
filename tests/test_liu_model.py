"""Shape/structure checks of the Liu et al. port (random SYNTHETIC inputs)."""
import torch

from src.models.liu_baseline import LiuCNN


def test_layer_order_matches_original_replacement_semantics():
    names = [n for n, _ in LiuCNN(expansion=1).image_embedding_model.conv.named_children()]
    assert names.index("pool2_s1") == names.index("relu2_s1") + 1      # replaced in place, not appended
    assert names[-1] == "relu3_s1"
    pool = dict(LiuCNN(expansion=1).image_embedding_model.conv.named_children())["pool2_s1"]
    assert pool.kernel_size == 5


def test_96_cube_gives_5x5x5_and_three_logits():
    m = LiuCNN(expansion=1).eval()
    x = torch.rand(2, 1, 96, 96, 96)
    assert m.image_embedding_model.conv(x).shape[2:] == (5, 5, 5)
    assert m(x).shape == (2, 3)


def test_parameter_count_expansion8():
    n = sum(p.numel() for p in LiuCNN(expansion=8).parameters())
    assert 85e6 < n < 95e6   # ~89 M parameters, dominated by fc6 (512*125*1024)
