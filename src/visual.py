import torch, hashlib
from torch import nn
from pathlib import Path

WEIGHT = Path("weights/resnet18-f37072fd.pth")
SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


class Block(nn.Module):
    def __init__(self, a, b, s, norm):
        super().__init__()
        self.conv1 = nn.Conv2d(a, b, 3, s, 1, bias=False)
        self.bn1 = norm(b)
        self.conv2 = nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.bn2 = norm(b)
        self.downsample = (
            None
            if a == b
            else nn.Sequential(nn.Conv2d(a, b, 1, s, bias=False), norm(b))
        )

    def forward(self, x):
        y = self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))
        return (y + (x if self.downsample is None else self.downsample(x))).relu()


class Backbone(nn.Module):
    def __init__(self, pre):
        super().__init__()
        self.pre = pre
        norm = nn.BatchNorm2d if pre else lambda d: nn.GroupNorm(d // 16, d)
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = norm(64)
        self.pool = nn.MaxPool2d(3, 2, 1)
        a = 64
        for i, b in enumerate([64, 128, 256] if pre else [64, 128, 256, 512], 1):
            setattr(
                self,
                "layer" + str(i),
                nn.Sequential(
                    Block(a, b, 1 if i == 1 else 2, norm), Block(b, b, 1, norm)
                ),
            )
            a = b
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
        if pre:
            self.train()

    def initialize(self):
        assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest() == SHA
        w = torch.load(WEIGHT, map_location="cpu", weights_only=True)
        self.load_state_dict(
            {k: v for k, v in w.items() if not k.startswith(("layer4.", "fc."))},
            strict=True,
        )

    def train(self, mode=True):
        super().train(mode)
        if self.pre:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        x = self.layer3(
            self.layer2(self.layer1(self.pool(self.bn1(self.conv1(x)).relu())))
        )
        return x if self.pre else self.layer4(x)


class Front(nn.Module):
    def __init__(self, c, pro):
        super().__init__()
        self.pro = pro
        self.kind = c["obs"]
        if self.kind == "O1":
            self.proj = nn.Sequential(
                nn.Linear(4, 256), nn.SiLU(), nn.Linear(256, 4096)
            )
        else:
            self.cnn = Backbone(self.kind != "R1").to(memory_format=torch.channels_last)
            if self.kind == "R1":
                self.maps = nn.Conv2d(512, 32, 1)
                self.proj = nn.Linear(4, 256)
                a = torch.linspace(-1, 1, 4)
                self.register_buffer("grid", torch.cartesian_prod(a, a).flip(1))
            else:
                self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
                self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))
                self.proj = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256))
        n = 8 if self.kind in ("R2", "H2") else 4
        self.row = nn.Parameter(torch.randn(n, 1, 256) * 0.02)
        self.col = nn.Parameter(torch.randn(1, n, 256) * 0.02)

    def forward(self, inp):
        x, prop = inp
        if self.kind == "O1":
            z = self.proj(x).reshape(-1, 16, 256)
        else:
            x = x.float() / 255
            if self.kind != "R1":
                x = (x - self.mean) / self.std
            f = self.cnn(x.permute(0, 3, 1, 2))
            if self.kind == "R1":
                loc = self.maps(f).flatten(2).float().softmax(-1) @ self.grid
                z = self.proj(loc.reshape(-1, 16, 4))
            else:
                z = self.proj(f.flatten(2).transpose(1, 2))
        return torch.cat((z + (self.row + self.col).flatten(0, 1), self.pro(prop)), 1)
