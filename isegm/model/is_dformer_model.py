import math
import os

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torchvision
from isegm.utils.serialization import serialize
from .is_model import ISModel
from .modeling.dformer_utils import dformer, di_decoder, ff_module, ham_head
from .modeling.cmx_utils import cmx_mlp_decoder


def visualize(image, coord_features, depth, img_counter):
    image = np.transpose(image.detach().cpu().numpy()[0], (1, 2, 0))
    image = (image - image.min()) / (image.max() - image.min())
    coord_features = coord_features.detach().cpu().numpy()[0]
    depth = depth.detach().cpu().numpy()[0]

    fig, ax = plt.subplots(5, 1, figsize=(5, 20))
    ax[0].imshow(image)
    ax[1].imshow(depth)
    ax[2].imshow(coord_features[0])
    ax[3].imshow(coord_features[1])
    ax[4].imshow(coord_features[2])
    os.makedirs("/home/mmc-user/Projects/DepthIntSeg/DepthIntSeg/test_plots", exist_ok=True)
    plt.savefig(f"/home/mmc-user/Projects/DepthIntSeg/DepthIntSeg/test_plots/img_{img_counter}.png")
    plt.close()




class DFormerModel(ISModel):
    @serialize
    def __init__(
        self,
        backbone_params={},
        head_params={},
        head_type="simple_head",
        use_ff_module=False,
        random_split=False,
        pretrain_path = None,
        **kwargs
        ):
        """
        backbone_params={'model_type': "b0"}
            -> head_params = {'in_channels':[32, 64, 160, 256], 'num_classes':1, 'embed_dim':512}
        """
        super().__init__(**kwargs)
        self.random_split = random_split
        self.head_type = head_type
        self.use_ff_module = use_ff_module
        self.img_counter = 0 # ONly for test plotting
        # Due to the usage of pretrained weights the input image needs to be rescaled
        self.image_normalization = torchvision.transforms.Normalize(
            mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
        )

        self.backbone = dformer.obtain_dformer_intseg(weight_path=pretrain_path, model_size=backbone_params['model_type'])
        if head_type == "protgen":
            self.decoder = di_decoder.ProtGenHead(**head_params)
        elif head_type == "simplehead":
            self.decoder = cmx_mlp_decoder.DecoderHead(**head_params) # This should work; if not try the hamburger decoder from the paper
        elif head_type == "hamburger":
            self.decoder = ham_head.LightHamHead(**head_params)

        if self.use_ff_module:
            in_channels = head_params["in_channels"]
            in_channels_e = [in_c // 2 for in_c in in_channels]
            self.fusion_module = ff_module.FusionModule(in_channels, in_channels_e)


    def backbone_forward(self, image, coord_features=None, seg_intent=None, depth=None):
        #visualize(image, coord_features, depth, self.img_counter); self.img_counter += 1 ;
        image = self.image_normalization(image) # [B, 3, H, W] | float
        if depth is not None: # The second input is no image and only posesses a single channel
            depth = depth.unsqueeze(1)# [B, 1, H, W] | float
        else: # The second input is an image as well
            depth = image.clone().mean(dim=1, keepdims=True) # [B, 1, H, W] | float
        input_res = image.shape[-2:]

        img_and_coord = torch.cat([image, coord_features], dim=1)
        depth_and_coord = torch.cat([depth, coord_features], dim=1)

        rgb_features, depth_features = self.backbone(img_and_coord, depth_and_coord)

        # Potentially use features fusion modules
        if self.use_ff_module:
            # Apply the feature fusion module
            out_features = self.fusion_module(rgb_features, depth_features)
        else:
            out_features = rgb_features

        if self.head_type == "protgen":
            net_prediction = self.decoder(out_features, coord_features[:, 1:]) # [B, 2, H/4, w/4] | float
        else: # self.head_type in ["simplehead", "hamburger"]
            net_prediction = self.decoder(out_features) # [B, 2, H/4, w/4] | float
        net_prediction = F.interpolate(net_prediction, size=input_res, mode="bilinear") # [B, 2, H, w] | float

        return {'instances': net_prediction, 'instances_aux': None}
