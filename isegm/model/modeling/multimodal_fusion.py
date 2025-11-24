import torch
import torch.nn as nn
import torch.nn.functional as F
import time


class Mlp(nn.Module):
    """ MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer() if act_layer else nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DualMHSA(nn.Module):
    ''' Multi-head self-attention '''
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv_img = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv_mod = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_img = nn.Linear(dim, dim)
        self.proj_mod = nn.Linear(dim, dim)

        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_img, x_mod):
        B, N, C = x_img.shape
        assert x_img.shape == x_mod.shape
        qkv_img = self.qkv_img(x_img).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv_mod = self.qkv_mod(x_mod).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv_common = torch.cat((qkv_img, qkv_mod), dim=1)
        qkv_common = qkv_common.permute(2, 0, 3, 1, 4)
        q, k, v = qkv_common[0], qkv_common[1], qkv_common[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1,2).reshape(B, 2*N, C)
        x_img, x_mod = x[:, :N], x[:, N:]

        x_img = self.proj_img(x_img)
        x_img = self.proj_drop(x_img)
        x_mod = self.proj_img(x_mod)
        x_mod = self.proj_drop(x_mod)

        return x_img, x_mod


class DualEncoderLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., mlp_drop=0., qkv_bias=False, attn_drop=0.,
        proj_drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1_img = norm_layer(dim)
        self.norm1_mod = norm_layer(dim)
        self.norm2_img = norm_layer(dim)
        self.norm2_mod = norm_layer(dim)

        self.attn = DualMHSA(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop,
            proj_drop=proj_drop)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp_img = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=mlp_drop)
        self.mlp_mod = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=mlp_drop)

    def forward(self, x_img, x_mod):
        # 1. Normalized and apply attention
        x_img_normed = self.norm1_img(x_img)
        x_mod_normed = self.norm1_mod(x_mod)
        x_img_normed, x_mod_normed = self.attn(x_img_normed, x_mod_normed)
        x_img = x_img + x_img_normed
        x_mod = x_mod + x_mod_normed

        # 2. Normalize again and apply the MLPs
        x_img = x_img + self.mlp_img(self.norm2_img(x_img))
        x_mod = x_mod + self.mlp_mod(self.norm2_mod(x_mod))

        return x_img, x_mod


class MHSA(nn.Module):
    ''' Multi-head self-attention '''
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1,2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class EncoderLayer(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., mlp_drop=0., qkv_bias=False, attn_drop=0.,
        proj_drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

        self.attn = MHSA(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop,
            proj_drop=proj_drop)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=mlp_drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x



class ModalityFuser(nn.Module):
    def __init__(self, img_size=(448,448), patch_size=(14, 14), embed_dim=768, depth=1, num_heads=12, mlp_ratio=4., qkv_bias=True, pos_drop_rate=0., attn_drop_rate=0.,
                 proj_drop_rate=0., sr_ratio=1):
        super(ModalityFuser, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.pos_drop_rate = pos_drop_rate
        self.attn_drop_rate = attn_drop_rate
        self.proj_drop_rate = proj_drop_rate
        self.sr_ratio = sr_ratio
        self.grid_size = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        num_patches = self.grid_size[0] * self.grid_size[1]

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim)) # learnable positional embedding
        self.pos_drop = nn.Dropout(p=pos_drop_rate)

        self.common_att_blocks = nn.ModuleList([
            DualEncoderLayer(
                embed_dim, num_heads, mlp_ratio=4., mlp_drop=0., qkv_bias=False, attn_drop=attn_drop_rate,
                proj_drop=proj_drop_rate, act_layer=nn.GELU, norm_layer=nn.LayerNorm
            ) for _ in range(depth)
        ])
        self.linear_fusion = nn.Linear(2 * embed_dim, embed_dim)

    def interpolated_pos_embed(self, h, w):
        h0, w0 = h // self.patch_size[0], w // self.patch_size[1]

        if h0 == self.grid_size[0] and w0 == self.grid_size[1]:
            return self.pos_embed
        else:
            pos_emb_2d = self.pos_embed[:, 1:].reshape(1, self.grid_size[0], self.grid_size[1],
                                                       self.embed_dim).permute(0, 3, 1, 2)
            pos_emb_2d_scaled = F.interpolate(
                pos_emb_2d, size=(h0, w0), mode='bicubic'
            )
            pos_emb_scaled = pos_emb_2d_scaled.permute(0, 2, 3, 1).reshape(1, h0 * w0, self.embed_dim)
            pos_emb_scaled = torch.cat([self.pos_embed[:, :1], pos_emb_scaled], dim=1)
            return pos_emb_scaled

    def forward(self, x_img, x_modality, h, w):
        pos_emb_scaled = self.interpolated_pos_embed(h, w)
        x_img = self.pos_drop(x_img + pos_emb_scaled) # [B, patch_num, embed_dim]
        x_modality = self.pos_drop(x_modality + pos_emb_scaled) # [B, patch_num, embed_dim]
        assert x_img.shape == x_modality.shape

        
        for blk in self.common_att_blocks:
            x_img, x_modality = blk(x_img, x_modality) # ([B, patch_num, embed_dim], [B, patch_num, embed_dim])

        x_combined = torch.cat((x_img, x_modality), dim=2) # [B, patch_num, 2*embed_dim]
        x_combined = self.linear_fusion(x_combined) # [B, patch_num, embed_dim]
        return x_combined



class ModalityIntegrationNetwork(nn.Module):
    def __init__(self, img_size=(448,448), patch_size=(14, 14), embed_dim=768, num_heads=12, mlp_ratio=4., qkv_bias=True, pos_drop_rate=0., attn_drop_rate=0.,
                 proj_drop_rate=0., sr_ratio=1, stages=4, fuser_depths=[1, 1, 1, 1], stage_depths=[1, 1, 1, 1]):
        super(ModalityIntegrationNetwork, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.pos_drop_rate = pos_drop_rate
        self.attn_drop_rate = attn_drop_rate
        self.proj_drop_rate = proj_drop_rate
        self.sr_ratio = sr_ratio
        self.grid_size = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.stages = stages
        self.fuser_depths = fuser_depths
        self.stage_depths = stage_depths

        num_patches = self.grid_size[0] * self.grid_size[1]
        self.stage_fusers = nn.ModuleList([
            ModalityFuser(
                img_size=img_size, patch_size= patch_size, embed_dim=embed_dim, depth=fuser_depths[i],
                num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                pos_drop_rate=pos_drop_rate, attn_drop_rate=attn_drop_rate, proj_drop_rate=proj_drop_rate,
                sr_ratio=1
            ) for i in range(len(self.fuser_depths))
        ])

        self.stage_blocks = nn.ModuleList()
        for current_stage_depth in self.stage_depths:
            self.stage_blocks.append(nn.Sequential(*[
                EncoderLayer(
                    dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, mlp_drop=0., qkv_bias=qkv_bias,
                    attn_drop=attn_drop_rate, proj_drop=proj_drop_rate, act_layer=nn.GELU, norm_layer=nn.LayerNorm
                ) for _ in range(current_stage_depth)
            ]))

    def forward(self, image_feature_list, x_modality, h, w):
        assert len(image_feature_list) == self.stages

        x_mixed = x_modality
        outputs = []
        for i in range(self.stages):
            x_mixed = self.stage_fusers[i](image_feature_list[i], x_mixed, h, w)
            x_mixed = self.stage_blocks[i](x_mixed)
            outputs.append(x_mixed)

        return outputs


if __name__ == '__main__':
    test_img_feat_list = [torch.randn(2, 32*32, 768) for _ in range(4)]
    test_modality = torch.randn(2, 32*32, 768)
    test_integrator = ModalityIntegrationNetwork()

    start_time = time.time()
    test_out = test_integrator(test_img_feat_list, test_modality, 448, 448)
    print("Duration: ", time.time() - start_time)

    for f_out in test_out:
        print(f_out.shape)