# Copyright (c) OpenMMLab. All rights reserved.
import math
import warnings

import torch
from mmcv.cnn import Conv2d, build_norm_layer
from mmcv.cnn.bricks.transformer import MultiheadAttention

from tomesd.merge import bipartite_soft_matching_random2d

from .shape_convert import nchw_to_nlc, nlc_to_nchw



class SegFormerPPMHSA(MultiheadAttention):
    """An implementation of Efficient Multi-head Attention of Segformer.

    This module is modified from MultiheadAttention which is a module from
    mmcv.cnn.bricks.transformer.
    Args:
        embed_dims (int): The embedding dimension.
        num_heads (int): Parallel attention heads.
        attn_drop (float): A Dropout layer on attn_output_weights.
            Default: 0.0.
        proj_drop (float): A Dropout layer after `nn.MultiheadAttention`.
            Default: 0.0.
        dropout_layer (obj:`ConfigDict`): The dropout_layer used
            when adding the shortcut. Default: None.
        init_cfg (obj:`mmcv.ConfigDict`): The Config for initialization.
            Default: None.
        batch_first (bool): Key, Query and Value are shape of
            (batch, n, embed_dim)
            or (n, batch, embed_dim). Default: False.
        qkv_bias (bool): enable bias for qkv if True. Default True.
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='LN').
        sr_ratio (int): The ratio of spatial reduction of Efficient Multi-head
            Attention of Segformer. Default: 1.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 attn_drop=0.,
                 proj_drop=0.,
                 dropout_layer=None,
                 init_cfg=None,
                 batch_first=True,
                 qkv_bias=False,
                 tome_cfg=dict(),
                 norm_cfg=dict(type='LN'),
                 sr_ratio=1):
        super().__init__(
            embed_dims,
            num_heads,
            attn_drop,
            proj_drop,
            dropout_layer=dropout_layer,
            init_cfg=init_cfg,
            batch_first=batch_first,
            bias=qkv_bias)

        self.q_mode = tome_cfg.get('q_mode')
        self.kv_mode = tome_cfg.get('kv_mode')
        self.tome_cfg = tome_cfg

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = Conv2d(
                in_channels=embed_dims,
                out_channels=embed_dims,
                kernel_size=sr_ratio,
                stride=sr_ratio)
            # The ret[0] of build_norm_layer is norm name.
            self.norm = build_norm_layer(norm_cfg, embed_dims)[1]

    def forward(self, x, H, W, identity=None):
        x_q = x
        hw_shape = H, W

        if self.sr_ratio > 1:
            x_kv = nlc_to_nchw(x, hw_shape)
            x_kv = self.sr(x_kv)
            x_kv = nchw_to_nlc(x_kv)
            x_kv = self.norm(x_kv)
        else:
            x_kv = x

        # 2D Neighbour Merging KV
        if self.kv_mode == 'n2d':
            kv_hw_shape = (int(hw_shape[0] / self.sr_ratio), int(hw_shape[1] / self.sr_ratio))
            x_kv = nlc_to_nchw(x_kv, kv_hw_shape)
            x_kv = torch.nn.functional.avg_pool2d(x_kv, kernel_size=self.tome_cfg['kv_s'],
                                                  stride=self.tome_cfg['kv_s'],
                                                  ceil_mode=True)
            x_kv = nchw_to_nlc(x_kv)

        # Bipartite Soft Matching (tomesd) KV
        if self.kv_mode == 'bsm':
            w_kv = int(hw_shape[1] / self.sr_ratio)
            h_kv = int(hw_shape[0] / self.sr_ratio)
            merge, unmerge = bipartite_soft_matching_random2d(metric=x_kv, w=w_kv, h=h_kv,
                                                              r=int(x_kv.size()[1] * self.tome_cfg['kv_r']),
                                                              sx=self.tome_cfg['kv_sx'], sy=self.tome_cfg['kv_sy'],
                                                              no_rand=True)
            x_kv = merge(x_kv)

        if identity is None:
            identity = x_q

        # 1D Neighbor Merging Q
        if self.q_mode == 'n1d':
            x_q = x_q.transpose(-2, -1)
            x_q = torch.nn.functional.avg_pool1d(x_q, kernel_size=self.tome_cfg['q_s'],
                                                 stride=self.tome_cfg['q_s'],
                                                 ceil_mode=True)
            x_q = x_q.transpose(-2, -1)

        # 2D Neighbor Merging Q
        if self.q_mode == 'n2d':
            reduced_hw = (int(torch.ceil(torch.tensor(hw_shape[0] / self.tome_cfg['q_s'][0]))),
                          int(torch.ceil(torch.tensor(hw_shape[1] / self.tome_cfg['q_s'][1]))))
            x_q = nlc_to_nchw(x_q, hw_shape)
            x_q = torch.nn.functional.avg_pool2d(x_q, kernel_size=self.tome_cfg['q_s'],
                                                 stride=self.tome_cfg['q_s'],
                                                 ceil_mode=True)
            x_q = nchw_to_nlc(x_q)

        # Bipartite Soft Matching (tomesd) Q
        if self.q_mode == 'bsm':
            merge, unmerge = bipartite_soft_matching_random2d(metric=x_q, w=hw_shape[1], h=hw_shape[0],
                                                              r=int(x_q.size()[1] * self.tome_cfg['q_r']),
                                                              sx=self.tome_cfg['q_sx'], sy=self.tome_cfg['q_sy'],
                                                              no_rand=True)
            x_q = merge(x_q)

        # Because the dataflow('key', 'query', 'value') of
        # ``torch.nn.MultiheadAttention`` is (num_query, batch,
        # embed_dims), We should adjust the shape of dataflow from
        # batch_first (batch, num_query, embed_dims) to num_query_first
        # (num_query ,batch, embed_dims), and recover ``attn_output``
        # from num_query_first to batch_first.

        if self.batch_first:
            x_q = x_q.transpose(0, 1)
            x_kv = x_kv.transpose(0, 1)
        out = self.attn(query=x_q, key=x_kv, value=x_kv)[0]
        if self.batch_first:
            out = out.transpose(0, 1)

        # Unmerging BSM (tome+tomesd)
        if self.q_mode == 'bsm':
            out = unmerge(out)

        # Unmerging 1D Neighbour Merging
        if self.q_mode == 'n1d':
            out = out.transpose(-2, -1)
            out = torch.nn.functional.interpolate(out, size=identity.size()[-2])
            out = out.transpose(-2, -1)

        # Unmerging 2D Neighbor Merging
        if self.q_mode == 'n2d':
            out = nlc_to_nchw(out, reduced_hw)
            out = torch.nn.functional.interpolate(out, size=hw_shape)
            out = nchw_to_nlc(out)

        return self.proj_drop(out)