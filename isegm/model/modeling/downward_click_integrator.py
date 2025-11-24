import torch
import torch.nn as nn
from functools import partial

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import math
import time
from .transformer_helper.segformer_pp import SegFormerPPMHSA

if __name__ == "__main__":
    from transformer_helper import PatchEmbed
    from transformer_helper.shape_convert import nlc_to_nchw, nchw_to_nlc
else:
    from .transformer_helper import PatchEmbed
    from .transformer_helper.shape_convert import nlc_to_nchw, nchw_to_nlc


class DWConv(nn.Module):
    """
    Depthwise convolution bloc: input: x with size(B N C); output size (B N C)
    """
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, H, W).contiguous() # B N C -> B C N -> B C H W
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2) # B C H W -> B N C

        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        """
        MLP Block: 
        """
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # Linear embedding
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        B, N, C = x.shape
        # B N C -> B N num_head C//num_head -> B C//num_head N num_heads
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class Block(nn.Module):
    """
    Transformer Block: Self-Attention -> Mix FFN -> OverLap Patch Merging
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1, tome_cfg=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        if tome_cfg is None:
            self.attn = Attention(
                dim,
                num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        else:
            # The presence of a tome_cfg indicates the intent to use the SegFormer++ attention
            self.attn = SegFormerPPMHSA(
                embed_dims=dim, num_heads = num_heads, attn_drop = attn_drop, proj_drop = drop,
                dropout_layer = None, init_cfg = None, batch_first = True, qkv_bias = qkv_bias,
                tome_cfg = tome_cfg, norm_cfg = dict(type='LN'), sr_ratio = sr_ratio
            )
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))

        return x




class SegFormerDownIntegrator(nn.Module):
    def __init__(
            self, embed_dims=[32, 64, 160, 256], stage_depths=[2, 2, 2, 2],
            num_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4],
            norm_layer=partial(nn.LayerNorm, eps=1e-6), sr_ratios=[8, 4, 2, 1],
            drop_rate=0.0, drop_path_rate=0.0, qkv_bias=True, tome_cfg_list=None,
    ):
        super(SegFormerDownIntegrator, self).__init__()
        self.embed_dims = embed_dims
        self.stage_depths = stage_depths
        self.num_heads = num_heads
        self.mlp_ratios = mlp_ratios
        self.norm_layer = norm_layer
        self.sr_ratios = sr_ratios
        self.drop_rate = drop_rate
        self.drop_path_rate = drop_path_rate
        if tome_cfg_list is None:
            tome_cfg_list = [None, None, None, None] # We always want to access a list

        self.downsample_4_to_8 = PatchEmbed(
            in_channels=embed_dims[0], embed_dims=embed_dims[1], kernel_size=3, stride=2,
            padding=1, norm_cfg=dict(type='LN', eps=1e-6), pad_to_patch_size=False
        )
        self.downsample_8_to_16 = PatchEmbed(
            in_channels=embed_dims[1], embed_dims=embed_dims[2], kernel_size=3, stride=2,
            padding=1, norm_cfg=dict(type='LN', eps=1e-6), pad_to_patch_size=False
        )
        self.downsample_16_to_32 = PatchEmbed(
            in_channels=embed_dims[2], embed_dims=embed_dims[3], kernel_size=3, stride=2,
            padding=1, norm_cfg=dict(type='LN', eps=1e-6), pad_to_patch_size=False
        )

        self.stages = nn.ModuleList()
        for stage_num in range(4):
            self.stages.append(nn.ModuleList([
                Block(
                    dim=embed_dims[stage_num], num_heads=num_heads[stage_num], mlp_ratio=mlp_ratios[stage_num],
                    qkv_bias=qkv_bias, qk_scale=None, drop=drop_rate, attn_drop=0.,
                    drop_path=drop_path_rate, act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=sr_ratios[stage_num],
                    tome_cfg=tome_cfg_list[stage_num]
                ) for _ in range(stage_depths[stage_num])
            ]))
            # self.stages[i][j] will contain the j-th block of the i-th stage
        self.norms = nn.ModuleList([
            norm_layer(embed_dim) for embed_dim in embed_dims
        ])


    def forward(self, f_img_list, f_coord_list):
        """

        Args:
            f_img_list: Float tensors with shapes
                [B, H/4, W/4, embed_dims[0]], [B, H/8, W/8, embed_dims[1]],
                [B, H/16, W/16, embed_dims[2]], [B, H/32, W/32, embed_dims[3]]
            f_coord_list:  Float tensors with shapes
                [B, H/4, W/4, embed_dims[0]], [B, H/8, W/8, embed_dims[1]],
                [B, H/16, W/16, embed_dims[2]], [B, H/32, W/32, embed_dims[3]]
        Returns:  Float tensors with shapes
                [B, H/4, W/4, embed_dims[0]], [B, H/8, W/8, embed_dims[1]],
                [B, H/16, W/16, embed_dims[2]], [B, H/32, W/32, embed_dims[3]]

        """
        F_1 = f_img_list[0] + f_coord_list[0] # [B, H/4, W/4, embed_dims[0]]
        grid_size_1 = F_1.shape[2], F_1.shape[3]
        F_1 = nchw_to_nlc(F_1) # [B, embed_dims[0], H/4 * W/4]
        for block in self.stages[0]:
            F_1 = block(F_1, grid_size_1[0], grid_size_1[1])
        F_1 = self.norms[0](F_1)
        F_1 = nlc_to_nchw(F_1, grid_size_1) # [B, H/4, W/4, embed_dims[0]]

        F_2 = self.downsample_4_to_8(F_1)  # [B, embed_dims[1], H/8 * W/8]
        grid_size_2 = self.downsample_4_to_8.DH, self.downsample_4_to_8.DW
        F_2 = nlc_to_nchw(F_2, grid_size_2)  # [B, H/8, W/8, embed_dims[1]]

        F_2 = F_2 + f_img_list[1] + f_coord_list[1]
        F_2 = nchw_to_nlc(F_2)  # [B, embed_dims[1], H/8 * W/8]
        for block in self.stages[1]:
            F_2 = block(F_2, grid_size_2[0], grid_size_2[1])
        F_2 = self.norms[1](F_2)
        F_2 = nlc_to_nchw(F_2, grid_size_2)  # [B, H/8, W/8, embed_dims[1]]

        F_3 = self.downsample_8_to_16(F_2)  # [B, embed_dims[2], H/16 * W/16]
        grid_size_3 = self.downsample_8_to_16.DH, self.downsample_8_to_16.DW
        F_3 = nlc_to_nchw(F_3, grid_size_3)  # [B, H/16, W/16, embed_dims[2]]

        F_3 = F_3 + f_img_list[2] + f_coord_list[2]
        F_3 = nchw_to_nlc(F_3)  # [B, embed_dims[2], H/16 * W/16]
        for block in self.stages[2]:
            F_3 = block(F_3, grid_size_3[0], grid_size_3[1])
        F_3 = self.norms[2](F_3)
        F_3 = nlc_to_nchw(F_3, grid_size_3)  # [B, H/16, W/16, embed_dims[2]]

        F_4 = self.downsample_16_to_32(F_3)  # [B, embed_dims[3], H/32 * W/32]
        grid_size_4 = self.downsample_16_to_32.DH, self.downsample_16_to_32.DW
        F_4 = nlc_to_nchw(F_4, grid_size_4)  # [B, H/32, W/32, embed_dims[3]]

        F_4 = F_4 + f_img_list[3] + f_coord_list[3]
        F_4 = nchw_to_nlc(F_4)  # [B, embed_dims[3], H/32 * W/32]
        for block in self.stages[3]:
            F_4 = block(F_4, grid_size_4[0], grid_size_4[1])
        F_4 = self.norms[3](F_4)
        F_4 = nlc_to_nchw(F_4, grid_size_4)  # [B, H/32, W/32, embed_dims[3]]

        return [F_1, F_2, F_3, F_4]


class CoordEmbedder(nn.Module):
    def __init__(self, embed_dims=[32, 64, 160, 256], strides=[4, 8, 16, 32]):
        super(CoordEmbedder, self).__init__()
        assert len(embed_dims) == len(strides)
        self.embed_dims = embed_dims
        self.strides = strides
        self.embedders = nn.ModuleList([
            PatchEmbed(
                in_channels=3, embed_dims=embed_dims[stage_num], kernel_size=strides[stage_num],
                stride=strides[stage_num], padding=0, norm_cfg=dict(type='LN', eps=1e-6), pad_to_patch_size=False
            ) for stage_num in range(len(embed_dims))
        ])

    def forward(self, coord_map):
        f_coord_list = []
        for embedder in self.embedders:
            current_features = embedder(coord_map) # nlc
            current_grid_size = embedder.DH, embedder.DW
            f_coord_list.append(
                nlc_to_nchw(current_features, current_grid_size)
            )

        return f_coord_list


if __name__ == '__main__':
    f_img_list = [
        torch.randn(2, 32, 112, 112), torch.randn(2, 64, 56, 56),
        torch.randn(2, 160, 28, 28), torch.randn(2, 256, 14, 14)
    ]

    f_coord_list = [
        torch.randn(2, 32, 112, 112), torch.randn(2, 64, 56, 56),
        torch.randn(2, 160, 28, 28), torch.randn(2, 256, 14, 14)
    ]

    click_integ = SegFormerDownIntegrator()
    start_time = time.time()
    f_out_list = click_integ(f_img_list, f_coord_list)
    print("Duration :", time.time() - start_time)
    for F in f_out_list:
        print(F.shape)

