import torch
from functools import partial
from easydict import EasyDict as edict
from albumentations import *

from isegm.data.datasets import *
from isegm.model.losses import *
from isegm.data.transforms import *
from isegm.engine.trainer import ISTrainer
from isegm.model.metrics import AdaptiveIoU
from isegm.data.points_sampler import MultiPointSampler
from isegm.utils.log import logger
from isegm.model import initializer

from isegm.model.is_hrnet_model import HRNetModel
from isegm.model.is_deeplab_model import DeeplabModel
from isegm.model.is_segformer_late_fusion_model import SegformerModelLF
from isegm.model.is_hrformer_model import HRFormerModel
from isegm.model.is_swinformer_model import SwinformerModel
from isegm.model.is_plainvit_model import PlainVitModel
from isegm.model.is_featurevit_model import FeatureVitModel
from isegm.model.is_cmx_model import CMXModel
from isegm.model.is_cmx_late_fusion_model import CMXModelLF
from isegm.model.is_dformer_model import DFormerModel
from isegm.model.is_asym_multimodal import AsymMMModel
from isegm.model.is_asym_singlemodal import AsymMMModelRGBOnly
from isegm.model.is_parallelfpn_lf import ParallelFPNandLF
from isegm.model.is_postfuse_multimodal import PostFuseModel
from isegm.model.is_postfuse_skipclick_model import PostFuseSkipClickModel