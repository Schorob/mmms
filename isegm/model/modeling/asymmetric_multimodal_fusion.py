import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from .cmx_utils.cmx_mix_vision_transformer import obtain_singlemit_intseg
import numpy as np

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import math
import time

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



class CrossAttention(nn.Module):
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

    def forward(self, x_q, x_kv, H, W):
        B, N_q, C = x_q.shape
        # B N_q C -> B N_q num_head C//num_head -> B C//num_head N_q num_heads
        q = self.q(x_q).reshape(B, N_q, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_kv_ = x_kv.permute(0, 2, 1).reshape(B, C, H, W)
            x_kv_ = self.sr(x_kv_).reshape(B, C, -1).permute(0, 2, 1)
            x_kv_ = self.norm(x_kv_)
            kv = self.kv(x_kv_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x_kv).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N_q, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x




class OverlapPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)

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

    def forward(self, x):
        # B C H W
        x = self.proj(x)
        _, _, H, W = x.shape
        self.grid_size = H, W
        x = x.flatten(2).transpose(1, 2)
        # B H*W/16 C
        x = self.norm(x)

        return x, H, W



class Block(nn.Module):
    """
    Transformer Block: Self-Attention -> Mix FFN -> OverLap Patch Merging
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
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

class CrossBlock(nn.Module):
    """
    Transformer Block: Self-Attention -> Mix FFN -> OverLap Patch Merging
    """
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1, num_other_modalities=1,
                 use_mlp=True, use_ca=True):
        super().__init__()
        self.use_mlp = use_mlp
        self.use_ca = use_ca

        self.norms_q, self.norms_kv, self.cross_attentions = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for mod_idx in range(num_other_modalities):
            self.norms_q.append(norm_layer(dim))
            self.norms_kv.append(norm_layer(dim))
            self.cross_attentions.append(
                CrossAttention(
                    dim=dim, num_heads=num_heads, sr_ratio=sr_ratio,
                    qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
                )
            )
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm_mlp = norm_layer(dim)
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

    def forward(self, main_feat, other_mod_feat, H, W):
        main_feat_q = torch.empty_like(main_feat).copy_(main_feat)
        for mod_idx, mod_feat in enumerate(other_mod_feat):
            if self.use_ca:
                main_feat = main_feat + self.drop_path(self.cross_attentions[mod_idx](
                    self.norms_q[mod_idx](main_feat_q), self.norms_kv[mod_idx](mod_feat), H, W
                ))
            main_feat = main_feat + mod_feat

        if self.use_mlp:
            main_feat = main_feat + self.drop_path(self.mlp(self.norm_mlp(main_feat), H, W))

        return main_feat




class AsymetricMultiFusion(nn.Module):
    def __init__(
            self, embed_dims=[32, 64, 160, 256], stage_depths=[2, 2, 2, 2],
            num_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4], patch_size=14,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), sr_ratios=[8, 4, 2, 1],
            drop_rate=0.0, drop_path_rate=0.0, qkv_bias=True, num_other_modalities=1
    ):
        super(AsymetricMultiFusion, self).__init__()
        self.embed_dims = embed_dims
        self.stage_depths = stage_depths
        self.num_heads = num_heads
        self.mlp_ratios = mlp_ratios
        self.norm_layer = norm_layer
        self.sr_ratios = sr_ratios
        self.drop_rate = drop_rate
        self.drop_path_rate = drop_path_rate
        self.num_other_modalities = num_other_modalities
        self.patch_size = patch_size

        self.downsample_4_to_8 = nn.ModuleList([
            PatchEmbed(
                in_channels=embed_dims[0], embed_dims=embed_dims[1], kernel_size=3, stride=2,
                padding=1, norm_cfg=dict(type='LN', eps=1e-6), pad_to_patch_size=False
            ) for _ in range(num_other_modalities + 1)
        ])
        self.downsample_8_to_16 = nn.ModuleList([
            PatchEmbed(
                in_channels=embed_dims[1], embed_dims=embed_dims[2], kernel_size=3, stride=2,
                padding=1, norm_cfg=dict(type='LN', eps=1e-6), pad_to_patch_size=False
            ) for _ in range(num_other_modalities + 1)
        ])
        self.downsample_16_to_32 = nn.ModuleList([
            PatchEmbed(
                in_channels=embed_dims[2], embed_dims=embed_dims[3], kernel_size=3, stride=2,
                padding=1, norm_cfg=dict(type='LN', eps=1e-6), pad_to_patch_size=False
            ) for _ in range(num_other_modalities + 1)
        ])

        # The main path of the network, this will process the image features
        self.main_stages = nn.ModuleList()
        for stage_num in range(4):
            self.main_stages.append(nn.ModuleList([
                Block(
                    dim=embed_dims[stage_num], num_heads=num_heads[stage_num], mlp_ratio=mlp_ratios[stage_num],
                    qkv_bias=qkv_bias, qk_scale=None, drop=drop_rate, attn_drop=0.,
                    drop_path=drop_path_rate, act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=sr_ratios[stage_num]
                ) for _ in range(stage_depths[stage_num])
            ]))
            # self.stages[i][j] will contain the j-th block of the i-th stage
        self.main_norms = nn.ModuleList([
            norm_layer(embed_dim) for embed_dim in embed_dims
        ])

        # Indexed [other_modality]
        self.initial_other_modal_patch_embeds = nn.ModuleList([
            OverlapPatchEmbed(patch_size=7, stride=4, in_chans=3, embed_dim=embed_dims[0]) for _ in range(num_other_modalities)
        ])

        # Indexed [other_modality][block_num]
        self.initial_other_modal_stages = nn.ModuleList([nn.ModuleList([
            Block(
                dim=embed_dims[0], num_heads=num_heads[0], mlp_ratio=mlp_ratios[0],
                qkv_bias=qkv_bias, qk_scale=None, drop=drop_rate, attn_drop=0.,
                drop_path=drop_path_rate, act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=sr_ratios[0]
            ) for _ in range(stage_depths[0])
        ]) for _ in range(num_other_modalities)])

        # Indexed [other_modality]
        self.initial_other_modal_norms = nn.ModuleList([
            norm_layer(embed_dims[0]) for _ in range(num_other_modalities)
        ])


        # There has one path for each modality
        # Indexed [other_modality][stange_num][block_num]
        self.other_mod_stages = nn.ModuleList([
            nn.ModuleList([
                nn.ModuleList([]) for stage_num in range(4)
            ]) for _ in range(num_other_modalities)
        ])
        for mod_idx in range(num_other_modalities):
            for stage_num in range(4):
                for block_idx in range(stage_depths[stage_num]):
                    self.other_mod_stages[mod_idx][stage_num].append(
                        Block(
                            dim=embed_dims[stage_num], num_heads=num_heads[stage_num], mlp_ratio=mlp_ratios[stage_num],
                            qkv_bias=qkv_bias, qk_scale=None, drop=drop_rate, attn_drop=0.,
                            drop_path=drop_path_rate, act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                            sr_ratio=sr_ratios[stage_num]
                        )
                    )

        # Indexed [other_modality][stage_num]
        self.other_mod_norms = nn.ModuleList([
            nn.ModuleList([
                norm_layer(embed_dims[stage_num]) for stage_num in range(4)
            ]) for mod_idx in range(num_other_modalities)
        ])

        # Cross attentions to mix the modalities
        # Indexed [other_modality][stage], Stages 0, 1, 2, 3, 4
        self.cross_blocks = nn.ModuleList()
        self.cross_blocks.append(
            CrossBlock(
                dim=embed_dims[0], num_heads=num_heads[0], sr_ratio=sr_ratios[0],
                qkv_bias=qkv_bias, qk_scale=None, attn_drop=0.,
                mlp_ratio = 4.,drop = 0.,  drop_path = 0., act_layer = nn.GELU,
                norm_layer = nn.LayerNorm, num_other_modalities = num_other_modalities
            )
        )
        for stage_num in range(4):
            self.cross_blocks.append(
                CrossBlock(
                    dim=embed_dims[stage_num], num_heads=num_heads[stage_num], sr_ratio=sr_ratios[stage_num],
                    qkv_bias=qkv_bias, qk_scale=None, attn_drop=0.,
                    mlp_ratio = 4.,drop = 0.,  drop_path = 0., act_layer = nn.GELU,
                    norm_layer = nn.LayerNorm, num_other_modalities = num_other_modalities
                )
            )


    def forward(self, f_img_list, other_modalities):
        """

        Args:
            f_img_list: Float tensors with shapes
                [B, H/4, W/4, embed_dims[0]], [B, H/8, W/8, embed_dims[1]],
                [B, H/16, W/16, embed_dims[2]], [B, H/32, W/32, embed_dims[3]]
            other_modalities:  A dictionary with each value being the list of modalities.
                Each modality has size [B, H, W, 3]
        Returns:  Float tensors with shapes
                [B, H/4, W/4, embed_dims[0]], [B, H/8, W/8, embed_dims[1]],
                [B, H/16, W/16, embed_dims[2]], [B, H/32, W/32, embed_dims[3]]

        """

        ###########################################
        ################# STAGE 0 #################
        ###########################################
        # 0.1 The Initial Stage 0 for initial extraction of information from other modalities
        other_mod_features_0 = []
        grid_size_0 = None
        for mod_idx, (_, v_mod) in enumerate(other_modalities.items()):
            v_mod, _, _ = self.initial_other_modal_patch_embeds[mod_idx](v_mod)
            grid_size_0 = self.initial_other_modal_patch_embeds[mod_idx].grid_size
            for block in self.initial_other_modal_stages[mod_idx]:
                v_mod = block(v_mod, grid_size_0[0], grid_size_0[1])
            v_mod = self.initial_other_modal_norms[mod_idx](v_mod)
            other_mod_features_0.append(v_mod) # [B, H/4 * W/4, embed_dims[0]]

        # 0.2 Cross Blocks after stage 0
        F_1 = nchw_to_nlc(f_img_list[0])
        F_1 = self.cross_blocks[0](
            main_feat=F_1, other_mod_feat=other_mod_features_0, H=grid_size_0[0], W=grid_size_0[1]
        ) # [B, H/4 * W/4, embed_dims[0]]

        #for mod_idx, mod_feat in enumerate(other_mod_features_0):
        #    F_1_q = F_1
        #    F_1 = F_1 + self.cross_attentions[mod_idx][0](
        #        F_1_q, mod_feat, grid_size_0[0], grid_size_0[1]
        #    ) # [B, H/4 * W/4, embed_dims[0]]


        ###########################################
        ################# STAGE 1 #################
        ###########################################
        # 1.1 Stage 1 blocks on image features
        grid_size_1 = grid_size_0 # There is no change in grid size between stages 0 and 1
        for block in self.main_stages[0]:
            F_1 = block(F_1, grid_size_1[0], grid_size_1[1])
        F_1 = self.main_norms[0](F_1) # [B, H/4 * W/4, embed_dims[0]]

        # 1.2 Stage 1 blocks for all other modalities
        other_mod_features_1 = []
        for mod_idx, mod_feat in enumerate(other_mod_features_0):
            for block in self.other_mod_stages[mod_idx][0]:
                mod_feat = block(mod_feat, grid_size_1[0], grid_size_1[1])
            mod_feat = self.other_mod_norms[mod_idx][0](mod_feat) # [B, H/4 * W/4, embed_dims[0]]
            other_mod_features_1.append(mod_feat)

        # 1.3 Cross Blocks after stage 1
        F_1 = self.cross_blocks[1](
            main_feat=F_1, other_mod_feat=other_mod_features_1, H=grid_size_1[0], W=grid_size_1[1]
        ) # [B, H/4 * W/4, embed_dims[0]]

        #for mod_idx, mod_feat in enumerate(other_mod_features_1):
        #    F_1_q = F_1
        #    F_1 = F_1 + self.cross_attentions[mod_idx][1](
        #        F_1_q, mod_feat, grid_size_1[0], grid_size_1[1]
        #    ) # [B, H/4 * W/4, embed_dims[0]]

        # 1.4 Reshape to image-like tensor shape after stage 1
        F_1 = nlc_to_nchw(F_1, grid_size_1)
        other_mod_features_1 = [nlc_to_nchw(m, grid_size_1) for m in other_mod_features_1]

        ###########################################
        ################# STAGE 2 #################
        ###########################################
        # 2.1 Reduction of the features sizes from 1/4 to 1/8 of H and W
        F_2 = self.downsample_4_to_8[0](F_1)  # [B, H/8 * W/8, embed_dims[1]]
        F_2 = F_2 + nchw_to_nlc(f_img_list[1])
        grid_size_2 = self.downsample_4_to_8[0].DH, self.downsample_4_to_8[0].DW
        other_mod_features_2 = []
        for mod_idx, mod_feat in enumerate(other_mod_features_1):
            mod_feat = self.downsample_4_to_8[mod_idx + 1](mod_feat)  # [B, H/8 * W/8, embed_dims[1]]
            other_mod_features_2.append(mod_feat)

        # 2.2 Stage 2 blocks on image features
        for block in self.main_stages[1]:
            F_2 = block(F_2, grid_size_2[0], grid_size_2[1])
        F_2 = self.main_norms[1](F_2)  # [B, H/8 * W/8, embed_dims[1]]

        # 2.3 Stage 2 blocks for all other modalities
        for mod_idx, mod_feat in enumerate(other_mod_features_2):
            for block in self.other_mod_stages[mod_idx][1]:
                mod_feat = block(mod_feat, grid_size_2[0], grid_size_2[1])
            mod_feat = self.other_mod_norms[mod_idx][1](mod_feat)  # [B, H/8 * W/8, embed_dims[1]]
            other_mod_features_2[mod_idx] = mod_feat

        # 2.4 Cross Blocks after stage 2
        F_2 = self.cross_blocks[2](
            main_feat=F_2, other_mod_feat=other_mod_features_2, H=grid_size_2[0], W=grid_size_2[1]
        ) # [B, H/8 * W/8, embed_dims[1]]

        #for mod_idx, mod_feat in enumerate(other_mod_features_2):
        #    F_2_q = F_2
        #    F_2 = F_2 + self.cross_attentions[mod_idx][2](
        #        F_2_q, mod_feat, grid_size_2[0], grid_size_2[1]
        #    )  # [B, H/8 * W/8, embed_dims[1]]

        # 2.5 Reshape to image-like tensor shape after stage 2
        F_2 = nlc_to_nchw(F_2, grid_size_2)
        other_mod_features_2 = [nlc_to_nchw(m, grid_size_2) for m in other_mod_features_2]

        ###########################################
        ################# STAGE 3 #################
        ###########################################
        # 3.1 Reduction of the features sizes from 1/8 to 1/16 of H and W
        F_3 = self.downsample_8_to_16[0](F_2)  # [B, H/16 * W/16, embed_dims[2]]
        F_3 = F_3 + nchw_to_nlc(f_img_list[2])
        grid_size_3 = self.downsample_8_to_16[0].DH, self.downsample_8_to_16[0].DW
        other_mod_features_3 = []
        for mod_idx, mod_feat in enumerate(other_mod_features_2):
            mod_feat = self.downsample_8_to_16[mod_idx + 1](mod_feat)  # [B, H/16 * W/16, embed_dims[2]]
            other_mod_features_3.append(mod_feat)

        # 3.2 Stage 3 blocks on image features
        for block in self.main_stages[2]:
            F_3 = block(F_3, grid_size_3[0], grid_size_3[1])
        F_3 = self.main_norms[2](F_3)  # [B, H/16 * W/16, embed_dims[2]]

        # 3.3 Stage 3 blocks for all other modalities
        for mod_idx, mod_feat in enumerate(other_mod_features_3):
            for block in self.other_mod_stages[mod_idx][2]:
                mod_feat = block(mod_feat, grid_size_3[0], grid_size_3[1])
            mod_feat = self.other_mod_norms[mod_idx][2](mod_feat)  # [B, H/16 * W/16, embed_dims[2]]
            other_mod_features_3[mod_idx] = mod_feat

        # 3.4 Cross Blocks after stage 3
        F_3 = self.cross_blocks[3](
            main_feat=F_3, other_mod_feat=other_mod_features_3, H=grid_size_3[0], W=grid_size_3[1]
        ) # [B, H/16 * W/16, embed_dims[2]]

        #for mod_idx, mod_feat in enumerate(other_mod_features_3):
        #    F_3_q = F_3
        #    F_3 = F_3 + self.cross_attentions[mod_idx][3](
        #        F_3_q, mod_feat, grid_size_3[0], grid_size_3[1]
        #    )  # [B, H/16 * W/16, embed_dims[2]]

        # 3.5 Reshape to image-like tensor shape after stage 3
        F_3 = nlc_to_nchw(F_3, grid_size_3)
        other_mod_features_3 = [nlc_to_nchw(m, grid_size_3) for m in other_mod_features_3]


        ###########################################
        ################# STAGE 4 #################
        ###########################################
        # 4.1 Reduction of the features sizes from 1/16 to 1/32 of H and W
        F_4 = self.downsample_16_to_32[0](F_3) # [B, H/32 * W/32, embed_dims[3]]
        F_4 = F_4 + nchw_to_nlc(f_img_list[3])
        grid_size_4 = self.downsample_16_to_32[0].DH, self.downsample_16_to_32[0].DW
        other_mod_features_4 = []
        for mod_idx, mod_feat in enumerate(other_mod_features_3):
            mod_feat = self.downsample_16_to_32[mod_idx+1](mod_feat) # [B, H/32 * W/32, embed_dims[3]]
            other_mod_features_4.append(mod_feat)

        # 4.2 Stage 4 blocks on image features
        for block in self.main_stages[3]:
            F_4 = block(F_4, grid_size_4[0], grid_size_4[1])
        F_4 = self.main_norms[3](F_4) # [B, H/32 * W/32, embed_dims[3]]

        # 4.3 Stage 4 blocks for all other modalities
        for mod_idx, mod_feat in enumerate(other_mod_features_4):
            for block in self.other_mod_stages[mod_idx][3]:
                mod_feat = block(mod_feat, grid_size_4[0], grid_size_4[1])
            mod_feat = self.other_mod_norms[mod_idx][3](mod_feat) # [B, H/32 * W/32, embed_dims[3]]
            other_mod_features_4[mod_idx] = mod_feat

        # 4.4 Cross Blocks after stage 4
        F_4 = self.cross_blocks[4](
            main_feat=F_4, other_mod_feat=other_mod_features_4, H=grid_size_4[0], W=grid_size_4[1]
        )  # [B, H/32 * W/32, embed_dims[3]]

        #for mod_idx, mod_feat in enumerate(other_mod_features_4):
        #    F_4_q = F_4
        #    F_4 = F_4 + self.cross_attentions[mod_idx][4](
        #        F_4_q, mod_feat, grid_size_4[0], grid_size_4[1]
        #    ) # [B, H/32 * W/32, embed_dims[3]]

        # 3.5 Reshape to image-like tensor shape after stage 3
        F_4 = nlc_to_nchw(F_4, grid_size_4)

        return [F_1, F_2, F_3, F_4]


class Binomial2d(nn.Module):
    def __init__(self, kernel_size=5, padding=True):
        super(Binomial2d, self).__init__()
        assert kernel_size >= 2
        self.kernel_size = kernel_size
        self.padding = padding

        # Apply reflection padding, since we only want to avoid anti-aliasing
        if self.padding:
            self.pad = nn.ReflectionPad2d(kernel_size // 2)

        # First, create an (unnormalized) 1D binomial filter kernel
        # by convolving [1., 1.] with itself
        source_kernel = np.array([1., 1.])
        binomial_kernel_1d = np.array([1., 1.])
        for i in range(kernel_size - 2):
            binomial_kernel_1d = np.convolve(binomial_kernel_1d, source_kernel)

        # Create the 2D kernel and normalize it
        binomial_kernel_2d = torch.Tensor(
            binomial_kernel_1d[:, None] * binomial_kernel_1d[None, :]
        )  # [kernel_size, kernel_size]
        binomial_kernel_2d = binomial_kernel_2d / torch.sum(binomial_kernel_2d)  # [kernel_size, kernel_size]
        self.register_buffer('binomial_kernel_2d', binomial_kernel_2d)

    def forward(self, x):
        channels = x.shape[1]
        if self.padding:
            x = self.pad(x)
        dynamic_binomial_kernel_2d = self.binomial_kernel_2d[None, None, :, :].repeat(
            (channels, 1, 1, 1)
        )  # [channels, 1, kernel_size, kernel_size]
        dynamic_binomial_kernel_2d = dynamic_binomial_kernel_2d.detach()
        dynamic_binomial_kernel_2d.requires_grad_(False)
        x = F.conv2d(x, dynamic_binomial_kernel_2d, stride=1, groups=channels)

        return x


class BlurInterpolate(nn.Module):
    def __init__(self, kernel_size=5, padding=True, conditional_blur=False):
        super(BlurInterpolate, self).__init__()
        self.blur = Binomial2d(kernel_size=kernel_size, padding=padding)
        self.conditional_blur = conditional_blur

    def forward(self, x, size, mode='bilinear'):
        if self.conditional_blur and (x.shape[2] >= size[0] or x.shape[3] >= size[1]):
            # We encounter a downsampling operation, so we blur
            x = self.blur(x)
        x = F.interpolate(x, size, mode=mode)

        return x


class ParallelFPN(nn.Module):
    def __init__(self, input_dims=768, embed_dims=[32, 64, 160, 256], conditional_blur=False):
        super(ParallelFPN, self).__init__()
        self.embed_dims = embed_dims
        self.input_dims = input_dims
        self.conditional_blur = conditional_blur
        self.interpolate = BlurInterpolate(kernel_size=5, conditional_blur=conditional_blur)

        self.hidden_dim_4 = max(embed_dims[0] * 2, input_dims // 2)
        self.rescale_4 = nn.ModuleList([
            nn.Conv2d(input_dims, self.hidden_dim_4, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_4),
            nn.GELU(),
            nn.Conv2d(self.hidden_dim_4, self.hidden_dim_4 // 2, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_4 // 2),
            nn.Conv2d(self.hidden_dim_4 // 2, embed_dims[0], 1),
            nn.GroupNorm(1, embed_dims[0]),
            nn.GELU()
        ])

        self.hidden_dim_8 = max(embed_dims[1], input_dims // 2)
        self.rescale_8 = nn.ModuleList([
            nn.Conv2d(input_dims, self.hidden_dim_8, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_8),
            nn.Conv2d(self.hidden_dim_8, embed_dims[1], 1),
            nn.GroupNorm(1, embed_dims[1]),
            nn.GELU()
        ])

        self.hidden_dim_16 = max(embed_dims[2], input_dims)
        self.rescale_16 = nn.Sequential(
            nn.Conv2d(input_dims, self.hidden_dim_16, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_16),
            nn.Conv2d(self.hidden_dim_16, embed_dims[2], 1),
            nn.GroupNorm(1, embed_dims[2]),
            nn.GELU()
        )

        self.hidden_dim_32 = max(embed_dims[3], input_dims * 2)
        self.rescale_32 = nn.ModuleList([
            nn.Conv2d(input_dims, self.hidden_dim_32, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_32),
            nn.Conv2d(self.hidden_dim_32, embed_dims[3], 1),
            nn.GroupNorm(1, embed_dims[3]),
            nn.GELU()
        ])


    def forward(self, feature_list, H, W):
        F_img_1 = feature_list[0]
        for idx, module in enumerate(self.rescale_4):
            if idx == 0:
                F_img_1 = self.interpolate(F_img_1, size=(H//8, W//8), mode='bilinear')
            if idx == 3:
                F_img_1 = self.interpolate(F_img_1, size=(H//4, W//4), mode='bilinear')
            F_img_1 = module(F_img_1)

        F_img_2 = feature_list[1]
        for idx, module in enumerate(self.rescale_8):
            if idx == 0:
                F_img_2 = self.interpolate(F_img_2, size=(H // 8, W // 8), mode='bilinear')
            F_img_2 = module(F_img_2)

        F_img_3 = feature_list[2]
        for idx, module in enumerate(self.rescale_16):
            F_img_3 = module(F_img_3)
            if idx == 0:
                F_img_3 = self.interpolate(F_img_3, size=(H // 16, W // 16), mode='bilinear')


        F_img_4 = feature_list[3]
        for idx, module in enumerate(self.rescale_32):
            F_img_4 = module(F_img_4)
            if idx == 0:
                F_img_4 = self.interpolate(F_img_4, size=(H // 32, W // 32), mode='bilinear')

        return [F_img_1, F_img_2, F_img_3, F_img_4]



class ReverseParallelFPN(nn.Module):
    def __init__(self, input_dims=768, embed_dims=[32, 64, 160, 256], conditional_blur=False):
        super(ReverseParallelFPN, self).__init__()
        self.embed_dims = embed_dims
        self.input_dims = input_dims
        self.conditional_blur = conditional_blur
        self.interpolate = BlurInterpolate(kernel_size=5, conditional_blur=conditional_blur)


        self.hidden_dim_4 = max(embed_dims[0] * 2, input_dims // 2)
        self.rescale_4 = nn.ModuleList([
            nn.Conv2d(embed_dims[0], self.hidden_dim_4 // 2, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_4 // 2),
            nn.GELU(),
            nn.Conv2d(self.hidden_dim_4 // 2, self.hidden_dim_4, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_4),
            nn.Conv2d(self.hidden_dim_4, input_dims, 1),
            nn.GroupNorm(1, input_dims),
            nn.GELU()
        ])

        self.hidden_dim_8 = max(embed_dims[1], input_dims // 2)
        self.rescale_8 = nn.ModuleList([
            nn.Conv2d(embed_dims[1], self.hidden_dim_8, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_8),
            nn.Conv2d(self.hidden_dim_8, input_dims, 1),
            nn.GroupNorm(1, input_dims),
            nn.GELU()
        ])

        self.hidden_dim_16 = max(embed_dims[2], input_dims)
        self.rescale_16 = nn.Sequential(
            nn.Conv2d(embed_dims[2], self.hidden_dim_16, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_16),
            nn.Conv2d(self.hidden_dim_16, input_dims, 1),
            nn.GroupNorm(1, input_dims),
            nn.GELU()
        )

        self.hidden_dim_32 = max(embed_dims[3], input_dims * 2)
        self.rescale_32 = nn.ModuleList([
            nn.Conv2d(embed_dims[3], self.hidden_dim_32, 3, stride=1, padding='same'),
            nn.GroupNorm(1, self.hidden_dim_32),
            nn.Conv2d(self.hidden_dim_32, input_dims, 1),
            nn.GroupNorm(1, input_dims),
            nn.GELU()
        ])


    def forward(self, feature_list, H, W, factor=14):
        F_img_1 = feature_list[0]
        for idx, module in enumerate(self.rescale_4):
            if idx == 0:
                F_img_1 = self.interpolate(F_img_1, size=(H//8, W//8), mode='bilinear')
            if idx == 3:
                F_img_1 = self.interpolate(F_img_1, size=(H//factor, W//factor), mode='bilinear')
            F_img_1 = module(F_img_1)

        F_img_2 = feature_list[1]
        for idx, module in enumerate(self.rescale_8):
            if idx == 0:
                F_img_2 = self.interpolate(F_img_2, size=(H // factor, W // factor), mode='bilinear')
            F_img_2 = module(F_img_2)

        F_img_3 = feature_list[2]
        for idx, module in enumerate(self.rescale_16):
            F_img_3 = module(F_img_3)
            if idx == 0:
                F_img_3 = self.interpolate(F_img_3, size=(H // factor, W // factor), mode='bilinear')


        F_img_4 = feature_list[3]
        for idx, module in enumerate(self.rescale_32):
            if idx == 0:
                F_img_4 = self.interpolate(F_img_4, size=(H // factor, W // factor), mode='bilinear')
            F_img_4 = module(F_img_4)

        return [F_img_1, F_img_2, F_img_3, F_img_4]



class PostFusion(nn.Module):
    def __init__(
            self, embed_dims=[32, 64, 160, 256], segformer_type="b0",
            num_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4], patch_size=14,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), sr_ratios=[8, 4, 2, 1],
            drop_rate=0.0, drop_path_rate=0.0, qkv_bias=True, num_other_modalities=1,
            segformer_checkpoint=None, use_cross_ca = True, use_cross_mlp=True
    ):
        super(PostFusion, self).__init__()
        self.embed_dims = embed_dims
        self.segformer_type = segformer_type
        self.num_heads = num_heads
        self.mlp_ratios = mlp_ratios
        self.norm_layer = norm_layer
        self.sr_ratios = sr_ratios
        self.drop_rate = drop_rate
        self.drop_path_rate = drop_path_rate
        self.num_other_modalities = num_other_modalities
        self.patch_size = patch_size
        self.use_cross_ca = use_cross_ca
        self.use_cross_mlp = use_cross_mlp

        # The other modalities will each be processed by a segformer backbone
        self.other_backbones = nn.ModuleList()
        for mod_idx in range(num_other_modalities):
            self.other_backbones.append(
                obtain_singlemit_intseg(
                    weight_path=segformer_checkpoint, model_size=segformer_type, add_channels=False
                )
            )

        # Cross attentions to mix the modalities
        # Indexed[stage], Stages 1, 2, 3, 4
        self.cross_blocks = nn.ModuleList()
        for stage_num in range(4):
            self.cross_blocks.append(
                CrossBlock(
                    dim=embed_dims[stage_num], num_heads=num_heads[stage_num], sr_ratio=sr_ratios[stage_num],
                    qkv_bias=qkv_bias, qk_scale=None, attn_drop=0.,
                    mlp_ratio = 4.,drop = 0.,  drop_path = 0., act_layer = nn.GELU,
                    norm_layer = nn.LayerNorm, num_other_modalities = num_other_modalities,
                    use_ca=use_cross_ca, use_mlp=use_cross_mlp
                )
            )

    def forward(self, f_img_list, other_modalities):
        """

        Args:
            f_img_list: Float tensors with shapes
                [B, H/4, W/4, embed_dims[0]], [B, H/8, W/8, embed_dims[1]],
                [B, H/16, W/16, embed_dims[2]], [B, H/32, W/32, embed_dims[3]]
            other_modalities:  A dictionary with each value being the list of modalities.
                Each modality has size [B, H, W, 3]
        Returns:  Float tensors with shapes
                [B, H/4, W/4, embed_dims[0]], [B, H/8, W/8, embed_dims[1]],
                [B, H/16, W/16, embed_dims[2]], [B, H/32, W/32, embed_dims[3]]

        """
        # 1. Obtain the features pyramids of the other modalities
        other_mod_feature_pyramids = [[], [], [], []] # List of features per stage
        for mod_idx, (mod_name, mod_map) in enumerate(other_modalities.items()):
            mod_fp = self.other_backbones[mod_idx](mod_map)
            for stage_num in range(4):
                other_mod_feature_pyramids[stage_num].append(
                    mod_fp[stage_num]
                )

        # 2. Mix via the cross blocks
        outs = []
        for stage_num in range(4):
            # Turn to nlc format
            h, w = f_img_list[stage_num].shape[-2:]
            f_img_curr = nchw_to_nlc(f_img_list[stage_num])
            f_mod_list_curr = [nchw_to_nlc(mod_map) for mod_map in other_mod_feature_pyramids[stage_num]]


            out = self.cross_blocks[stage_num](
                main_feat=f_img_curr, other_mod_feat=f_mod_list_curr, H=h, W=w
            )  # [B, H / 2^(stage_num+2) * W / 2^(stage_num+2), embed_dims[stage_num]]

            outs.append(nlc_to_nchw(out, (h, w)))

        return outs


if __name__ == '__main__':
    orig_h, orig_w = 448, 448
    features_list_img = [torch.randn(2, 768, 32, 32) for _ in range(4)]
    modalities_dict = {
        'lidar' : torch.randn(2, 3, 448, 448),
        'depth' : torch.randn(2, 3, 448, 448),
    }

    fpnet = ParallelFPN(input_dims=768, embed_dims=[32, 64, 160, 256])
    #multi_bb = AsymetricMultiFusion(num_other_modalities=2)
    multi_bb = PostFusion(num_other_modalities=2, segformer_type="b0", segformer_checkpoint="/data/raid_ssd/schoerob/weights/cmx_segformer/mit_b0.pth")
    start_time = time.time()

    feature_pyramid = fpnet(features_list_img, orig_h, orig_w)
    f_out_list = multi_bb(feature_pyramid, modalities_dict)

    print("Duration :", time.time() - start_time)
    for F in f_out_list:
        print(F.shape)

