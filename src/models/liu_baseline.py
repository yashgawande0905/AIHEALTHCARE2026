"""3D CNN of Liu et al. (2022), ported from NYUMedML/CNN_design_for_AD (commit 603d0a2, models/models.py,
models/classifier.py, models/build_model.py; AGPL-3.0).

Faithfulness notes
* Module names and `add_module` order are kept exactly. In the original, `pool2_s1` is added twice; PyTorch
  replaces the first one in place, so the effective layer order is
      conv0(1x1) -> IN -> ReLU -> maxpool(3,2)
      conv1(3, dil 2)        -> IN -> ReLU -> maxpool(3,2)
      conv2(5, pad 2, dil 2) -> IN -> ReLU -> maxpool(5,2)   <- the replaced pool2_s1
      conv3(3, pad 1, dil 2) -> IN -> ReLU                   (no pooling after conv3)
  which maps a 96^3 crop to 64*expansion x 5 x 5 x 5, matching fc6's input size.
* Classifier head: Linear(feat_dim, nhid) -> Linear(nhid, n_label) with no non-linearity, N(0, 0.01) init.
* Released config: expansion 8, feature_dim 1024, nhid 512, n_label 3, InstanceNorm, use_age False.
  (The README's released "best model" used age; age conditioning is available but off by default.)
* `dropout_p` > 0 inserts dropout before the classifier. That is NOT in the original and exists only for an
  explicitly labelled MC-dropout ablation; the faithful configuration uses dropout_p = 0.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class AgeEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float, out_dim: int, max_len: int = 240):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)
        self.fc6 = nn.Sequential()
        self.fc6.add_module("fc6_s1", nn.Linear(d_model, 512))
        self.fc6.add_module("lrn0_s1", nn.LayerNorm(512))
        self.fc6.add_module("fc6_s3", nn.Linear(512, out_dim))

    def forward(self, x, age_id):
        return self.dropout(x + self.fc6(self.pe[age_id, :]))


class NetWork(nn.Module):
    def __init__(self, in_channel: int = 1, feat_dim: int = 1024, expansion: int = 8, norm_type: str = "Instance"):
        super().__init__()
        norm = nn.InstanceNorm3d if norm_type == "Instance" else nn.BatchNorm3d
        c = self.conv = nn.Sequential()
        c.add_module("conv0_s1", nn.Conv3d(in_channel, 4 * expansion, kernel_size=1))
        c.add_module("lrn0_s1", norm(4 * expansion))
        c.add_module("relu0_s1", nn.ReLU(inplace=True))
        c.add_module("pool0_s1", nn.MaxPool3d(kernel_size=3, stride=2))
        c.add_module("conv1_s1", nn.Conv3d(4 * expansion, 32 * expansion, kernel_size=3, padding=0, dilation=2))
        c.add_module("lrn1_s1", norm(32 * expansion))
        c.add_module("relu1_s1", nn.ReLU(inplace=True))
        c.add_module("pool1_s1", nn.MaxPool3d(kernel_size=3, stride=2))
        c.add_module("conv2_s1", nn.Conv3d(32 * expansion, 64 * expansion, kernel_size=5, padding=2, dilation=2))
        c.add_module("lrn2_s1", norm(64 * expansion))
        c.add_module("relu2_s1", nn.ReLU(inplace=True))
        c.add_module("pool2_s1", nn.MaxPool3d(kernel_size=3, stride=2))
        c.add_module("conv3_s1", nn.Conv3d(64 * expansion, 64 * expansion, kernel_size=3, padding=1, dilation=2))
        c.add_module("lrn3_s1", norm(64 * expansion))
        c.add_module("relu3_s1", nn.ReLU(inplace=True))
        c.add_module("pool2_s1", nn.MaxPool3d(kernel_size=5, stride=2))  # replaces the earlier pool2_s1 (as original)
        self.fc6 = nn.Sequential()
        self.fc6.add_module("fc6_s1", nn.Linear(64 * expansion * 5 * 5 * 5, feat_dim))
        self.age_encoder = AgeEncoding(512, 0.1, feat_dim)

    def forward(self, x, age_id=None):
        z = self.fc6(self.conv(x).view(x.shape[0], -1))
        return self.age_encoder(z, age_id) if age_id is not None else z


class LinearClassifier(nn.Module):
    def __init__(self, in_dim: int, n_hid: int = 512, n_label: int = 3, dropout_p: float = 0.0):
        super().__init__()
        self.classifier = nn.Sequential()
        if dropout_p > 0:
            self.classifier.add_module("Dropout", nn.Dropout(p=dropout_p))
        self.classifier.add_module("LinearClassifier", nn.Linear(in_dim, n_hid))
        self.classifier.add_module("LinearClassifier2", nn.Linear(n_hid, n_label))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.fill_(0.0)

    def forward(self, x):
        return self.classifier(x)


class LiuCNN(nn.Module):
    """image_embedding_model + classifier, matching the original `alex_net_complete` wrapper."""

    def __init__(self, expansion: int = 8, feat_dim: int = 1024, nhid: int = 512, n_label: int = 3,
                 norm_type: str = "Instance", dropout_p: float = 0.0):
        super().__init__()
        self.image_embedding_model = NetWork(1, feat_dim, expansion, norm_type)
        self.classifier = LinearClassifier(feat_dim, nhid, n_label, dropout_p)

    def forward(self, x, age_id=None):
        return self.classifier(self.image_embedding_model(x, age_id))

    def features(self, x, age_id=None):
        return self.image_embedding_model(x, age_id)


def build_model(cfg: dict) -> LiuCNN:
    m = cfg["model"]
    return LiuCNN(m.get("expansion", 8), m.get("feature_dim", 1024), m.get("nhid", 512), m.get("n_label", 3),
                  m.get("norm_type", "Instance"), m.get("dropout_p", 0.0))
