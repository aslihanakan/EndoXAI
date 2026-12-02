"""ResNet18 + 5 boyutlu yardımcı regresyon başlığı.

A referansıyla uyum için:
  - omurga + 3 sınıflı `fc` başlığı A ile aynı sırada kurulur (ImageNet ön eğitimli ResNet18)
  - yardımcı başlık SONRADAN eklenir ve başlatılırken torch RNG durumu geri yüklenir; böylece
    λ=0 ile (A deneyi) rastgelelik akışı A referansıyla aynı kalır
Çıkış: (logits [B,3], aux [B,5]). Yardımcı başlık yalnızca eğitimde kayba girer; çıkarımda tip
tahmini logits'ten yapılır.
"""
import torch
import torch.nn as nn
from torchvision import models

from training_protocol import BACKBONE

PRETRAINED_WEIGHTS = models.ResNet18_Weights.DEFAULT
AUX_DIM = 5


class AuxResNet18(nn.Module):
    def __init__(self, n_classes: int = 3, aux_dim: int = AUX_DIM):
        super().__init__()
        m = getattr(models, BACKBONE.lower())(weights=PRETRAINED_WEIGHTS)
        m.fc = nn.Linear(m.fc.in_features, n_classes)   # A ile aynı
        self.backbone = m
        state = torch.get_rng_state()                   # yardımcı başlık RNG akışını bozmasın
        self.aux = nn.Linear(m.fc.in_features, aux_dim)
        torch.set_rng_state(state)

    def forward(self, x):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        f = torch.flatten(b.avgpool(x), 1)
        return b.fc(f), self.aux(f)
