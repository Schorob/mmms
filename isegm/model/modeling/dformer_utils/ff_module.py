import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """
    Layer Normalization for the shape [B, dim, H, W]
    """
    def __init__(self, dim, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        sigma = torch.sqrt(
            (x - mu).pow(2).mean(1, keepdim=True) + self.eps
        )
        x_normalized = (x - mu) / sigma

        x_normalized = x_normalized * self.gamma[None, :, None, None] + self.beta[None, :, None, None]
        return x_normalized

class CrossModulation(nn.Module):
    def __init__(self, in_channels, in_channels_e):
        super(CrossModulation, self).__init__()
        assert in_channels // 2 == in_channels_e
        self.modulate_std_to_e = nn.Sequential(
            nn.Conv2d(in_channels, in_channels_e, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_channels_e, in_channels_e, kernel_size=11, padding=5, groups=in_channels_e)
        )

        self.modulate_e_to_std = nn.Sequential(
            nn.Conv2d(in_channels_e, in_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=11, padding=5, groups=in_channels)
        )

        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v_e = nn.Conv2d(in_channels_e, in_channels_e, kernel_size=1)
        self.proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.proj_e = nn.Conv2d(in_channels_e, in_channels_e, kernel_size=1)
        self.norm = LayerNorm2d(in_channels)
        self.norm_e = LayerNorm2d(in_channels_e)

    def forward(self, x, x_e):
        x_res, x_e_res = x, x_e
        A_std_to_e = self.modulate_std_to_e(x)
        A_e_to_std = self.modulate_e_to_std(x_e)

        x = A_e_to_std * self.v(x)
        x = self.proj(x)
        x = self.norm(x + x_res)

        x_e = A_std_to_e * self.v_e(x_e)
        x_e = self.proj_e(x_e)
        x_e = self.norm_e(x_e + x_e_res)

        return x, x_e


class ModulatingBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ModulatingBlock, self).__init__()
        self.modulate = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=11, padding=5, groups=out_channels)
        )
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.v = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.proj = nn.Conv2d(out_channels, out_channels, kernel_size=1)

        self.norm = LayerNorm2d(out_channels)

    def forward(self, x):
        modulation = self.modulate(x)
        x_res = self.residual(x)

        x = modulation * self.v(x)
        x = self.proj(x)

        x = self.norm(x + x_res)
        return x

class FusionModule(nn.Module):
    def __init__(self, in_channels, in_channels_e):
        super(FusionModule, self).__init__()
        self.cross_modulations = nn.ModuleList([
            CrossModulation(ic, ic_e) for ic, ic_e in zip(in_channels, in_channels_e)
        ])
        self.modulators = nn.ModuleList([
            ModulatingBlock(ic + ic_e, ic) for ic, ic_e in zip(in_channels, in_channels_e)
        ])

    def forward(self, x_list, x_e_list):
        outputs = []
        for i, (x, x_e) in enumerate(zip(x_list, x_e_list)):
            x_mod, x_e_mod = self.cross_modulations[i](x, x_e)
            x_cat = torch.cat([x_mod, x_e_mod], dim=1)

            outputs.append(self.modulators[i](x_cat))

        return outputs


if __name__ == "__main__":
    in_channels, in_channels_e = [64, 128, 256, 512], [32, 64, 128, 256]
    model = FusionModule(in_channels, in_channels_e)

    x_list = [
        torch.randn(4, 64, 64, 64),
        torch.randn(4, 128, 32, 32),
        torch.randn(4, 256, 16, 16),
        torch.randn(4, 512, 8, 8)
    ]
    x_e_list = [
        torch.randn(4, 32, 64, 64),
        torch.randn(4, 64, 32, 32),
        torch.randn(4, 128, 16, 16),
        torch.randn(4, 256, 8, 8)
    ]

    outputs = model(x_list, x_e_list)
    for out in outputs:
        print(out.shape)
