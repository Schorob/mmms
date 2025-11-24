# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F

from functools import partial

from .modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer



def build_sam_vit_h(checkpoint=None):
    return _build_sam(
        encoder_embed_dim=1280,
        encoder_depth=32,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[7, 15, 23, 31],
        checkpoint=checkpoint,
    )


build_sam = build_sam_vit_h


def build_sam_vit_l(checkpoint=None):
    return _build_sam(
        encoder_embed_dim=1024,
        encoder_depth=24,
        encoder_num_heads=16,
        encoder_global_attn_indexes=[5, 11, 17, 23],
        checkpoint=checkpoint,
    )


def build_sam_vit_b(checkpoint=None):
    return _build_sam(
        encoder_embed_dim=768,
        encoder_depth=12,
        encoder_num_heads=12,
        encoder_global_attn_indexes=[2, 5, 8, 11],
        checkpoint=checkpoint,
    )


sam_model_registry = {
    "default": build_sam_vit_h,
    "vit_h": build_sam_vit_h,
    "vit_l": build_sam_vit_l,
    "vit_b": build_sam_vit_b,
}


def _build_sam(
    encoder_embed_dim,
    encoder_depth,
    encoder_num_heads,
    encoder_global_attn_indexes,
    checkpoint=None,
):
    prompt_embed_dim = 256
    image_size = 1024
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    sam = Sam(
        image_encoder=ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )
    sam.eval()
    if checkpoint is not None:
        with open(checkpoint, "rb") as f:
            state_dict = torch.load(f)
        sam.load_state_dict(state_dict)
    return sam


class SAMExtractor(nn.Module):
    def __init__(self, extractor_type, backbone_weight_path, extraction_blocks=[2, 5, 8, 11]):
        super(SAMExtractor, self).__init__()
        self.extractor_type = extractor_type
        self.extraction_blocks = extraction_blocks
        self.feature_map_dict = dict()

        assert extractor_type in ["sam_b", "sam_l", "sam_h"]

        if extractor_type == "sam_b":
            sam_model = build_sam_vit_b(checkpoint=backbone_weight_path)
            assert extraction_blocks == [2, 5, 8, 11]
        elif extractor_type == "sam_l":
            sam_model = build_sam_vit_l(checkpoint=backbone_weight_path)
            assert extraction_blocks == [5, 11, 17, 23]
        elif extractor_type == "sam_h":
            sam_model = build_sam_vit_h(checkpoint=backbone_weight_path)
            assert extraction_blocks == [7, 15, 23, 31]

        self.backbone = sam_model.image_encoder
        self.patch_size = self.backbone.patch_size

        for blk in self.backbone.blocks:
            blk.register_forward_hook(partial(self.feature_hook))

    def feature_hook(self, module, input, output):
        self.feature_map_dict[str(output.device)].append(output)


    def forward(self, input):
        patch_size = self.patch_size
        grid_size = input.shape[2] // patch_size, input.shape[3] // patch_size

        self.feature_map_dict[str(input.device)] = []
        original_size = input.shape[2], input.shape[3]
        input = F.interpolate(input, (self.backbone.img_size, self.backbone.img_size), mode="bilinear", align_corners=False)
        self.backbone.forward(input)
        out_features = []
        for block_num in self.extraction_blocks:
            features = self.feature_map_dict[str(input.device)][block_num] # [batch_size, seq_len, channels]

            inner_grid_size = self.backbone.img_size // self.patch_size
            features = features.permute(0, 3, 1, 2)
            features = F.interpolate(features, grid_size, mode="bilinear", align_corners=False)
            features = features.permute(0, 2, 3, 1)
            features = features.reshape(features.shape[0], grid_size[0] * grid_size[1], features.shape[3])

            out_features.append(features)

        self.feature_map_dict = dict()

        return out_features