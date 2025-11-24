import math
import torch.nn as nn
from isegm.utils.serialization import serialize
from .is_model import ISModel
from .modeling.models_vit import PatchEmbed, EncoderStack, MAEExtractor
from .modeling.models_conv import SimpleModulationStack
from .modeling.swin_transformer import SwinTransfomerSegHead
from .modeling.asymmetric_multimodal_fusion import PostFusion, ParallelFPN
from .modeling.downward_click_integrator import SegFormerDownIntegrator, CoordEmbedder
from .modeling.segment_anything.build_sam import SAMExtractor
from .modeling.i_jepa import IJEPAExtractor
import torch
import time
from functools import partial


class DinoExtractor(nn.Module):
    def __init__(self, extractor_type, extraction_blocks=[2, 5, 8, 11]):
        super(DinoExtractor, self).__init__()
        self.extractor_type = extractor_type
        self.extraction_blocks = extraction_blocks
        self.dinov2 = torch.hub.load('facebookresearch/dinov2', extractor_type)

        self.feature_map_dict = dict()
        self.patch_size = self.dinov2.patch_size

        for blk in self.dinov2.blocks:
            blk.register_forward_hook(partial(self.feature_hook))

    def feature_hook(self, module, input, output):
        self.feature_map_dict[str(output.device)].append(output)


    def forward(self, input):
        patch_size = self.dinov2.patch_embed.proj.stride
        grid_size = input.shape[2] // patch_size[0], input.shape[3] // patch_size[1]

        self.feature_map_dict[str(input.device)] = []
        self.dinov2(input)

        out_features = []
        for block_num in self.extraction_blocks:
            features = self.feature_map_dict[str(input.device)][block_num] # [batch_size, seq_len, channels]

            # At this point we may have seq_len = 1 + num_register_tokens + grid_size[0] * grid_size[1], since
            # we still have one class token and might have multiple register tokens. We will fix that in the next line.
            out_features.append(features[:, 1 + self.dinov2.num_register_tokens:])

        self.feature_map_dict = dict()

        return out_features



class PostFuseModel(ISModel):
    """
    Extractor types:
        'dinov2_vitb14_reg', 'dinov2_vitg14_reg',
        'mae_vitb16'
    """
    @serialize
    def __init__(
        self,
        parallel_fpn_params={},
        mm_backbone_params={},
        coord_embedder_params={},
        neck_params={}, 
        head_params={},
        random_split=False,
        extractor_type = 'dinov2_vitb14_reg',
        backbone_weight_path = None,
        trained_extractor = False,
        use_intermediate = [2, 5, 8, 11],
        skip_connections=False,
        use_conv_stack=False,
        process_seg_intent=False,
        use_other_modalities=[],
        **kwargs
        ):

        super().__init__(**kwargs)
        self.random_split = random_split
        self.use_other_modalities = use_other_modalities
        self.extractor_type = extractor_type
        self.trained_extractor = trained_extractor

        self.use_intermediate = use_intermediate
        self.skip_connections = skip_connections
        self.use_conv_stack = use_conv_stack
        self.process_seg_intent = process_seg_intent


        if self.extractor_type[:6] == "dinov2":
            self.feature_extractor = DinoExtractor(extractor_type, extraction_blocks=use_intermediate)
        elif self.extractor_type[:3] == "mae":
            self.feature_extractor = MAEExtractor(
                extractor_type, backbone_weight_path=backbone_weight_path, extraction_blocks=use_intermediate
            )
        elif self.extractor_type[:3] == "sam":
            self.feature_extractor = SAMExtractor(
                extractor_type, backbone_weight_path=backbone_weight_path, extraction_blocks=use_intermediate
            )
        elif self.extractor_type[:5] == "ijepa":
            self.feature_extractor = IJEPAExtractor(
                extractor_type, backbone_weight_path=backbone_weight_path, extraction_blocks=use_intermediate
            )

        self.parallel_fpn = ParallelFPN(**parallel_fpn_params)
        self.aysmmm_backbone = PostFusion(**mm_backbone_params)
        self.coord_embedder = CoordEmbedder(**coord_embedder_params)
        self.neck = SegFormerDownIntegrator(**neck_params)

        self.head = SwinTransfomerSegHead(**head_params)


        self.dsum = 0.0
        self.dcount = 0


    def set_image(self, image, other_modalities=dict()):
        # From is_model.py ########################
        image = self.normalization(image)
        self.image = image
        ###########################################

        h, w = image.shape[-2], image.shape[-1]

        if self.trained_extractor:
            image_features = self.feature_extractor(image)
        else:
            with torch.no_grad():
                image_features = self.feature_extractor(image)
                image_features = [feat.detach() for feat in image_features]
        # List of features for skip connections

        bb_grid_h, bb_grid_w = h // self.feature_extractor.patch_size, w // self.feature_extractor.patch_size
        image_features = [
            f.reshape(f.shape[0], bb_grid_h, bb_grid_w, f.shape[2]).permute(0, 3, 1, 2)
            for f in image_features]
        f_img_pyramid = self.parallel_fpn(image_features, h, w)
        for mod_name, mod_map in other_modalities.items():
            if len(mod_map.shape) == 3:
                # Each modality has to take the shape of an image
                mod_map = mod_map.unsqueeze(1).repeat(1, 3, 1, 1)
            elif len(mod_map.shape) == 4 and mod_map.shape[1] == 1:
                mod_map = mod_map.repeat(1, 3, 1, 1)
            elif len(mod_map.shape) == 4 and mod_map.shape[3] == 3:
                mod_map = mod_map.permute(0, 3, 1, 2)
            other_modalities[mod_name] = mod_map

        self.mm_feature_pyramid = self.aysmmm_backbone(f_img_pyramid, other_modalities)

    def apply_click(self, points, seg_intent, prev_mask):
        #start_time = time.time()

        # From is_model.py ########################
        coord_features = self.get_coord_features(self.image, prev_mask, points)
        coord_features = self.maps_transform(coord_features)
        ###########################################

        coord_pyramid = self.coord_embedder(coord_features)
        mixed_pyramid = self.neck(self.mm_feature_pyramid, coord_pyramid)
        instances = self.head(mixed_pyramid)

        # From is_model.py ########################
        outputs=dict()
        outputs['instances'] = nn.functional.interpolate(instances, size=self.image.size()[2:],
                                                         mode='bilinear', align_corners=True)
        if self.with_aux_output:
            outputs['instances_aux'] = None

        #print(time.time() - start_time)
        return outputs
        ###########################################


    def backbone_forward(self, image, coord_features=None, seg_intent=None, other_modalities=dict()):
        h, w = image.shape[-2], image.shape[-1]

        if self.trained_extractor:
            image_features = self.feature_extractor(image)
        else:
            with torch.no_grad():
                image_features = self.feature_extractor(image)
                image_features = [feat.detach() for feat in image_features]
        # List of features for skip connections

        bb_grid_h, bb_grid_w = h // self.feature_extractor.patch_size, w // self.feature_extractor.patch_size
        image_features = [
            f.reshape(f.shape[0], bb_grid_h, bb_grid_w, f.shape[2]).permute(0, 3, 1, 2)
            for f in image_features]
        f_img_pyramid = self.parallel_fpn(image_features, h, w)
        for mod_name, mod_map in other_modalities.items():
            if len(mod_map.shape) == 3:
                # Each modality has to take the shape of an image
                mod_map = mod_map.unsqueeze(1).repeat(1, 3, 1, 1)
            elif len(mod_map.shape) == 4 and mod_map.shape[1] == 1:
                mod_map = mod_map.repeat(1, 3, 1, 1)
            elif len(mod_map.shape) == 4 and mod_map.shape[3] == 3:
                mod_map = mod_map.permute(0, 3, 1, 2)
            other_modalities[mod_name] = mod_map


        mm_feature_pyramid = self.aysmmm_backbone(f_img_pyramid, other_modalities)
        coord_pyramid = self.coord_embedder(coord_features)
        mixed_pyramid = self.neck(mm_feature_pyramid, coord_pyramid)
        instances = self.head(mixed_pyramid)


        return {'instances': instances, 'instances_aux': None}


