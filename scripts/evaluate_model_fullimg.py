import sys
import pickle
import argparse
from pathlib import Path

import cv2
import torch
import numpy as np


sys.path.insert(0, '.')
from isegm.inference import utils
from isegm.utils.exp import load_config_file
from isegm.utils.vis import draw_probmap, draw_with_blend_and_clicks
from isegm.inference.predictors import get_predictor
from isegm.inference.evaluation_fullimg import evaluate_dataset
from isegm.model.modeling.pos_embed import interpolate_pos_embed_inference


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('mode', choices=['NoBRS'],
                        help='')

    group_checkpoints = parser.add_mutually_exclusive_group(required=True)
    group_checkpoints.add_argument('--checkpoint', type=str, default='',
                                   help='The path to the checkpoint. '
                                        'This can be a relative path (relative to cfg.INTERACTIVE_MODELS_PATH) '
                                        'or an absolute path. The file extension can be omitted.')
    group_checkpoints.add_argument('--exp-path', type=str, default='',
                                   help='The relative path to the experiment with checkpoints.'
                                        '(relative to cfg.EXPS_PATH)')

    #parser.add_argument('--datasets', type=str, default='GrabCut,Berkeley,DAVIS,PascalVOC,SBD,BraTS,ssTEM,OAIZIB,COCO_MVal',
    parser.add_argument('--datasets', type=str, default='GrabCut,Berkeley,DAVIS,SBD,BraTS,OAIZIB,HQSeg',
                        help='List of datasets on which the model should be tested. '
                             'Datasets are separated by a comma. Possible choices: '
                             'GrabCut, Berkeley, DAVIS, SBD, PascalVOC')
    parser.add_argument("--full-sam-eval", action='store_true', default=False)
    parser.add_argument("--wseseg-eval", action='store_true', default=False)

    group_device = parser.add_mutually_exclusive_group()
    group_device.add_argument('--gpus', type=str, default='0',
                              help='ID of used GPU.')
    group_device.add_argument('--cpu', action='store_true', default=False,
                              help='Use only CPU for inference.')

    group_iou_thresh = parser.add_mutually_exclusive_group()
    group_iou_thresh.add_argument('--target-iou', type=float, default=0.95,
                                  help='Target IoU threshold for the NoC metric. (min possible value = 0.8)')
    parser.add_argument("--min-avg-iou", type=float, default=0.9)
    group_iou_thresh.add_argument('--iou-analysis', action='store_true', default=False,
                                  help='Plot mIoU(number of clicks) with target_iou=1.0.')

    parser.add_argument('--n-clicks', type=int, default=20,
                        help='Maximum number of clicks for the NoC metric.')
    parser.add_argument('--min-n-clicks', type=int, default=1,
                        help='Minimum number of clicks for the evaluation.')
    parser.add_argument('--thresh', type=float, required=False, default=0.49,
                        help='The segmentation mask is obtained from the probability outputs using this threshold.')
    parser.add_argument('--clicks-limit', type=int, default=None)
    parser.add_argument('--eval-mode', type=str, default='cvpr',
                        help="Possible choices: cvpr, fixed<number>, or fixed<number>,<number>,(e.g. fixed400, fixed400,600).")

    parser.add_argument('--eval-ritm', action='store_true', default=False)
    parser.add_argument('--suppress-zoom', action='store_true', default=False)
    parser.add_argument('--shared-clicks', type=int, default=0)
    parser.add_argument('--eval-fvit', action='store_true', default=False)
    parser.add_argument('--eval-cmx', action='store_true', default=False)
    parser.add_argument('--save-ious', action='store_true', default=False)
    parser.add_argument('--print-ious', action='store_true', default=False)
    parser.add_argument('--vis-preds', action='store_true', default=False)
    parser.add_argument('--model-name', type=str, default=None,
                        help='The model name that is used for making plots.')
    parser.add_argument('--config-path', type=str, default='./config.yml',
                        help='The path to the config file.')
    parser.add_argument('--logs-path', type=str, default='',
                        help='The path to the evaluation logs. Default path: cfg.EXPS_PATH/evaluation_logs.')
    parser.add_argument('--visualize-results', action='store_true', default=False)
    parser.add_argument('--visualization-path', type=str, default='',
                        help='The path to the visualization directory. Will be created if it does not exist.')

    parser.add_argument('--worsen-visualize-results', action='store_true', default=False)
    parser.add_argument('--worsen-visualization-path', type=str, default='',
                        help='The path to the visualization directory. Will be created if it does not exist.')
    parser.add_argument('--palette-name', type=str, default='deliver',)
    #parser.add_argument('--use-other-modalities', type=str, default='depth',
    #                    help='A comma-separated list of other modalities to use. No whitespace allowed.')
    parser.add_argument('--fast-predictor', action='store_true', default=False,
                        help='Whether to use the fast predictor or not. '
                             'The is_model subclass must implement set_image and apply_click')

    parser.add_argument("--other-modalities", type=str, default='')

    args = parser.parse_args()
    if args.cpu:
        args.device = torch.device('cpu')
    else:
        args.device = torch.device(f"cuda:{args.gpus.split(',')[0]}")

    if (args.iou_analysis or args.print_ious) and args.min_n_clicks <= 1:
        args.target_iou = 1.01
    else:
        args.target_iou = max(0.5, args.target_iou)

    cfg = load_config_file(args.config_path, return_edict=True)
    cfg.EXPS_PATH = Path(cfg.EXPS_PATH)

    if args.logs_path == '':
        args.logs_path = cfg.EXPS_PATH / 'evaluation_logs'
    else:
        args.logs_path = Path(args.logs_path)

    if args.visualize_results:
        assert args.visualization_path != ''
        Path(args.visualization_path).mkdir(parents=True, exist_ok=True)

    return args, cfg


def main():
    args, cfg = parse_args()

    if args.full_sam_eval:
        args.datasets = "PPDLS,BBBC038,DOORS,TimberSeg,NDD20,LVIS,STREETS,ZerowasteF,IShape,ADE20kSubsampled"
    if args.wseseg_eval:
        args.datasets = "WSESeg_flickr_bobsleighs,WSESeg_flickr_curling_stone,WSESeg_flickr_ski_helmets,WSESeg_flickr_snow_kites,WSESeg_yt_sports,WSESeg_flickr_curling_brooms,WSESeg_flickr_ski_goggles,WSESeg_flickr_ski_misc,WSESeg_flickr_slalom_obstacles,WSESeg_flickr_snowboards"

    checkpoints_list, logs_path, logs_prefix = get_checkpoints_list_and_logs_path(args, cfg)
    logs_path.mkdir(parents=True, exist_ok=True)

    single_model_eval = len(checkpoints_list) == 1
    assert not args.iou_analysis if not single_model_eval else True, \
        "Can't perform IoU analysis for multiple checkpoints"
    print_header = single_model_eval
    if args.other_modalities == '':
        other_modalities = []
    else:
        other_modalities = args.other_modalities.split(',')
    for dataset_name in args.datasets.split(','):
        dataset = utils.get_dataset(dataset_name, cfg, other_modalities=other_modalities)

        for checkpoint_path in checkpoints_list:
            model = utils.load_is_model(checkpoint_path, args.device, args.eval_ritm)

            print("Computing number of parameters... ", end=" ")
            num_params = 0
            for param in model.parameters():
                num_params += param.numel()
            print("Done: ", num_params)

            predictor_params, zoomin_params = get_predictor_and_zoomin_params(args, dataset_name, eval_ritm=args.eval_ritm)
            if args.suppress_zoom:
                zoomin_params['suppress'] = True
            else:
                zoomin_params['suppress'] = False

            # For SimpleClick models, we usually need to interpolate the positional embedding
            if (not args.eval_ritm) and (not args.eval_cmx) and (not args.eval_fvit):
                interpolate_pos_embed_inference(model.backbone, zoomin_params['target_size'], args.device)

            predictor = get_predictor(model, args.mode, args.device,
                                      prob_thresh=args.thresh,
                                      predictor_params=predictor_params,
                                      zoom_in_params=zoomin_params,
                                      fast_predictor = args.fast_predictor)

            dataset_results = evaluate_dataset(dataset, predictor, min_avg_iou=args.min_avg_iou, pred_thr=args.thresh,
                                               max_iou_thr=args.target_iou,
                                               max_clicks=args.n_clicks,
                                               shared_clicks=args.shared_clicks,
                                               dataset_name=dataset_name,
                                               visualize_results=args.visualize_results,
                                               visualization_path=args.visualization_path,
                                               worsen_visualize_results=args.worsen_visualize_results,
                                               worsen_visualization_path=args.worsen_visualization_path,
                                               palette_name=args.palette_name)


            all_surface_clicks = []
            for surface_on_img in dataset_results[0]:
                for clicks_on_surface in surface_on_img:
                    all_surface_clicks.append(clicks_on_surface)
            avg_clicks_per_surface = np.array(all_surface_clicks).mean()

            failure_rate_surfaces = np.array(dataset_results[2]).mean()

            print("Dataset name: ", dataset_name)
            print("Theta IoU (all surface average): ", args.min_avg_iou)
            print("Theta IoU (single surface):", args.target_iou)
            print("Avg number of clicks per surface: ", avg_clicks_per_surface)
            print("Surface failure rate: ", failure_rate_surfaces)

            row_name = args.mode if single_model_eval else checkpoint_path.stem

    # # uncomment the following lines for memory analysis
    # print("torch.cuda.memory_allocated: %fGB"%(torch.cuda.memory_allocated(0)/1024/1024/1024))
    # print("torch.cuda.memory_reserved: %fGB"%(torch.cuda.memory_reserved(0)/1024/1024/1024))
    # print("torch.cuda.max_memory_reserved: %fGB"%(torch.cuda.max_memory_reserved(0)/1024/1024/1024))

def get_predictor_and_zoomin_params(args, dataset_name, apply_zoom_in=True, eval_ritm=False):
    predictor_params = {}

    if args.clicks_limit is not None:
        if args.clicks_limit == -1:
            args.clicks_limit = args.n_clicks
        predictor_params['net_clicks_limit'] = args.clicks_limit

    zoom_in_params = None
    if apply_zoom_in and eval_ritm:
        if args.eval_mode == 'cvpr':
            if dataset_name == 'DAVIS':
                target_size = 600
            elif dataset_name == 'HQSeg':
                target_size = 1024
            elif dataset_name[:6] == 'WSESeg' or dataset_name == "SHSeg":
                target_size = 1024
            else:
                target_size = 400
            zoom_in_params = {
                'target_size': target_size
            }
        elif args.eval_mode.startswith('fixed'):
            crop_size = int(args.eval_mode[5:])
            zoom_in_params = {
                'skip_clicks': -1,
                'target_size': (crop_size, crop_size)
            }
        else:
            raise NotImplementedError

    if apply_zoom_in and not eval_ritm:
        if args.eval_mode == 'cvpr':
            if dataset_name == 'DAVIS':
                target_size = (672, 672)
            elif dataset_name == 'HQSeg':
                target_size = (896, 896)
            elif dataset_name[:6] == 'WSESeg' or dataset_name == "SHSeg":
                target_size = (896, 896)
            else:
                target_size = (448, 448)
            zoom_in_params = {
                'skip_clicks': -1,
                'target_size': target_size
            }
        elif args.eval_mode.startswith('fixed'):
            crop_size = args.eval_mode.split(',')
            crop_size_h = int(crop_size[0][5:])
            crop_size_w = crop_size_h
            if len(crop_size) == 2:
                crop_size_w = int(crop_size[1])
            zoom_in_params = {
                'skip_clicks': -1,
                'target_size': (crop_size_h, crop_size_w)
            }
        else:
            raise NotImplementedError

    return predictor_params, zoom_in_params


def get_checkpoints_list_and_logs_path(args, cfg):
    logs_prefix = ''
    if args.exp_path:
        rel_exp_path = args.exp_path
        checkpoint_prefix = ''
        if ':' in rel_exp_path:
            rel_exp_path, checkpoint_prefix = rel_exp_path.split(':')

        exp_path_prefix = cfg.EXPS_PATH / rel_exp_path
        candidates = list(exp_path_prefix.parent.glob(exp_path_prefix.stem + '*'))
        assert len(candidates) == 1, "Invalid experiment path."
        exp_path = candidates[0]
        checkpoints_list = sorted((exp_path / 'checkpoints').glob(checkpoint_prefix + '*.pth'), reverse=True)
        assert len(checkpoints_list) > 0, "Couldn't find any checkpoints."

        if checkpoint_prefix:
            if len(checkpoints_list) == 1:
                logs_prefix = checkpoints_list[0].stem
            else:
                logs_prefix = f'all_{checkpoint_prefix}'
        else:
            logs_prefix = 'all_checkpoints'

        logs_path = args.logs_path / exp_path.relative_to(cfg.EXPS_PATH)
    else:
        checkpoints_list = [Path(utils.find_checkpoint(cfg.INTERACTIVE_MODELS_PATH, args.checkpoint))]
        logs_path = args.logs_path / 'others' / checkpoints_list[0].stem

    return checkpoints_list, logs_path, logs_prefix



if __name__ == '__main__':
    main()
