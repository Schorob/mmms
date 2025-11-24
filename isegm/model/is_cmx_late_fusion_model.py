import math
import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torchvision
from isegm.utils.serialization import serialize
from .is_model import ISModel
from .modeling.cmx_utils import cmx_components, cmx_mix_vision_transformer, cmx_mlp_decoder
from .modeling.downward_click_integrator import SegFormerDownIntegrator, CoordEmbedder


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




class CMXModelLF(ISModel):
    @serialize
    def __init__(
        self,
        backbone_params={},
        head_params={},
        integrator_params={},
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
        self.img_counter = 0 # ONly for test plotting
        # Due to the usage of pretrained weights the input image needs to be rescaled
        self.image_normalization = torchvision.transforms.Normalize(
            mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
        )
        self.coord_embedder = CoordEmbedder(
            embed_dims=integrator_params['embed_dims'],
            strides=integrator_params['strides'],
        )

        self.backbone = cmx_mix_vision_transformer.obtain_mit_intseg(
            weight_path=pretrain_path, model_size=backbone_params['model_type'], add_channels=False
        )
        self.coord_integrator = SegFormerDownIntegrator(
            embed_dims=integrator_params['embed_dims'], stage_depths=integrator_params['stage_depths'],
            num_heads=integrator_params['num_heads'],
        )
        self.decoder = cmx_mlp_decoder.DecoderHead(**head_params)

    def backbone_forward(self, image, coord_features=None, seg_intent=None, depth=None):
        #visualize(image, coord_features, depth, self.img_counter); self.img_counter += 1 ;
        image = self.image_normalization(image) # [B, 3, H, W] | float
        if depth is not None: # The second input is no image and only posesses a single channel
            depth = depth.unsqueeze(1)
            depth = torch.cat([depth, depth, depth], dim=1) # [B, 3, H, W] | float
        else: # The second input is an image as well
            depth = image.clone() # [B, 3, H, W] | float
        input_res = image.shape[-2:]


        start_time = time.time()
        f_img_list = self.backbone(image, depth)

        f_coord_list = self.coord_embedder(coord_features)
        f_integrated_list = self.coord_integrator(f_img_list, f_coord_list)
        net_prediction = self.decoder(f_integrated_list) # [B, 2, H/4, w/4] | float
        net_prediction = F.interpolate(net_prediction, size=input_res, mode="bilinear") # [B, 2, H, w] | float
        print("Duration: ", time.time() - start_time)
        return {'instances': net_prediction, 'instances_aux': None}
