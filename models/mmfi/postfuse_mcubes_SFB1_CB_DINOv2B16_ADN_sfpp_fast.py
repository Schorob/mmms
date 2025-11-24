from isegm.utils.exp_imports.default import *
from isegm.model.modeling.transformer_helper.cross_entropy_loss import CrossEntropyLoss

MODEL_NAME = 'postfuse_mcubes_SFB1_CB_DINOv2B16_ADN_sfpp_fast'


def main(cfg):
    model, model_cfg = init_model(cfg)
    train(model, cfg, model_cfg)


def init_model(cfg):
    model_cfg = edict()
    model_cfg.crop_size = (448, 448)
    model_cfg.num_max_points = 24

    parallel_fpn_params = dict(
        input_dims=768,
        embed_dims=[64, 128, 320, 512]
    )

    mm_backbone_params = dict(
        embed_dims=[64, 128, 320, 512],
        segformer_type="b1",
        segformer_checkpoint=cfg.IMAGENET_PRETRAINED_MODELS.CMX_B1,
        num_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4],
        patch_size=14,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0,
        drop_path_rate=0.0,
        qkv_bias=True,
        num_other_modalities=3
    )

    coord_embedder_params = dict(
        embed_dims=[64, 128, 320, 512],
        strides=[4, 8, 16, 32],
    )

    neck_params = dict(
        embed_dims=[64, 128, 320, 512],
        stage_depths=[2, 2, 2, 2],
        num_heads=[1, 2, 5, 8],
        mlp_ratios=[4, 4, 4, 4],
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        sr_ratios=[8, 4, 2, 1],
        drop_rate=0.0,
        drop_path_rate=0.0,
        qkv_bias=True,
        tome_cfg_list = [ # Taken from https://github.com/KieDani/SegformerPlusPlus/blob/main/model/segformer_plusplus/utils/tome_presets.py
            dict(q_mode=None, kv_mode='bsm_r2D', kv_r=0.9, kv_sx=4, kv_sy=4),
            dict(q_mode=None, kv_mode='bsm_r2D', kv_r=0.9, kv_sx=4, kv_sy=4),
            dict(q_mode='bsm_r2D', kv_mode=None, q_r=0.9, q_sx=4, q_sy=4),
            dict(q_mode='bsm_r2D', kv_mode=None, q_r=0.9, q_sx=4, q_sy=4)
        ]
    )

    head_params = dict(
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        dropout_ratio=0.1,
        num_classes=1,
        loss_decode=CrossEntropyLoss(),
        align_corners=False,
        upsample=cfg.upsample,
        channels={'x1':256, 'x2': 128, 'x4': 64}[cfg.upsample]
    )

    model = PostFuseModel(
        use_disks=True,
        norm_radius=5,
        with_prev_mask=True,
        extractor_type = 'dinov2_vitb14_reg',
        mm_backbone_params=mm_backbone_params,
        parallel_fpn_params=parallel_fpn_params,
        coord_embedder_params=coord_embedder_params,
        neck_params=neck_params,
        head_params=head_params,
        random_split=cfg.random_split,
        trained_extractor=False,
        use_intermediate = [2, 5, 8, 11],
        skip_connections=True,
        process_seg_intent=False,
        use_other_modalities=['aolp', 'dolp', 'nir'],
    )


    model.to(cfg.device)

    return model, model_cfg


def train(model, cfg, model_cfg):
    cfg.batch_size = 32 if cfg.batch_size < 1 else cfg.batch_size
    cfg.val_batch_size = cfg.batch_size
    crop_size = model_cfg.crop_size

    loss_cfg = edict()
    loss_cfg.instance_loss = NormalizedFocalLossSigmoid(alpha=0.5, gamma=2)
    loss_cfg.instance_loss_weight = 1.0

    train_augmentator = Compose([
        UniformRandomResize(scale_range=(0.75, 1.25)),
        Flip(),
        RandomRotate90(),
        ShiftScaleRotate(shift_limit=0.03, scale_limit=0,
                         rotate_limit=(-3, 3), border_mode=0, p=0.75),
        PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=0, value=0, mask_value=0),
        RandomCrop(*crop_size),
        RandomBrightnessContrast(brightness_limit=(-0.25, 0.25), contrast_limit=(-0.15, 0.4), p=0.75),
        RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10, p=0.75)
    ], p=1.0)

    val_augmentator = Compose([
        UniformRandomResize(scale_range=(0.75, 1.25)),
        PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=0, value=0, mask_value=0),
        RandomCrop(*crop_size)
    ], p=1.0)

    points_sampler = MultiPointSampler(model_cfg.num_max_points, prob_gamma=0.80,
                                       merge_objects_prob=0.15,
                                       max_num_merged_objects=2)

    trainset = MCubeS(
        cfg.MCUBES_PATH,
        split='train',
        augmentator=train_augmentator,
        min_object_area=80,
        keep_background_prob=0.01,
        points_sampler=points_sampler,
        samples_scores_gamma=1.25,
        modalities=['aolp', 'dolp', 'nir']
    )

    valset = MCubeS(
        cfg.MCUBES_PATH,
        split='val',
        augmentator=val_augmentator,
        min_object_area=80,
        points_sampler=points_sampler,
        epoch_len=500,
        modalities=['aolp', 'dolp', 'nir']
    )

    optimizer_params = {
        'lr': 5e-5, 'betas': (0.9, 0.999), 'eps': 1e-8,
    }

    lr_scheduler = partial(torch.optim.lr_scheduler.MultiStepLR,
                           milestones=[390, 400], gamma=0.1)
    trainer = ISTrainer(model, cfg, model_cfg, loss_cfg,
                        trainset, valset,
                        optimizer='adam',
                        optimizer_params=optimizer_params,
                        layerwise_decay=cfg.layerwise_decay,
                        lr_scheduler=lr_scheduler,
                        checkpoint_interval=[(0, 50), (390, 1)],
                        image_dump_interval=300,
                        metrics=[AdaptiveIoU()],
                        max_interactive_points=model_cfg.num_max_points,
                        max_num_next_clicks=3,
                        used_modalities=['aolp', 'dolp', 'nir'])
    trainer.run(num_epochs=400, validation=False)
