import copy
from cgitb import small
from time import time

import numpy as np
import torch

from isegm.inference import utils
from isegm.inference.clicker import Clicker
from . import visualization

try:
    get_ipython()
    from tqdm import tqdm_notebook as tqdm
except NameError:
    from tqdm import tqdm


def evaluate_dataset(dataset, predictor,  min_avg_iou, max_iou_thr,
                     max_clicks=20, shared_clicks=False, dataset_name=None, palette_name="deliver",
                     visualize_results=False, visualization_path=None, worsen_visualize_results=False,
                     worsen_visualization_path=None, **kwargs):
    all_surface_clicks = []
    failed_surfaces = []

    start_time = time()
    worsened_counter = 0
    for index in tqdm(range(len(dataset)), leave=False):
        sample = dataset.get_sample(index)

        other_modalities = sample.other_modalities
        # Accumulate the ground truth
        # cidx is a counting index that enumerates all the objids starting from 1,
        # cidx values are the classes in the multi_gt_mask and multi_pred_mask
        multi_gt_mask, cidx2objid, seg_intents = sample.multi_surface_gt_mask()
        multi_pred_mask = np.zeros_like(multi_gt_mask)

        single_gt_masks = {oid: sample.gt_mask(oid) for oid in sample.objects_ids}
        conf_masks = {oid : np.zeros_like(single_gt_masks[oid]) for oid in sample.objects_ids}
        clickers = {oid : Clicker(gt_mask = single_gt_masks[oid]) for oid in sample.objects_ids}
        click_nums = {oid : 0 for oid in sample.objects_ids}

        next_cidx, success = get_next_cidx(
            multi_gt_mask, multi_pred_mask, click_nums, max_clicks, min_avg_iou, cidx2objid, max_iou_thr
        )

        while next_cidx > 0 and not success:
            # Potentially gather positive clicks from other clickers as negative clicks for the current
            # surface
            if shared_clicks > 0:
                other_clickers = [cl for oid, cl in clickers.items() if oid != cidx2objid[next_cidx]]
            else:
                other_clickers = None

            # Improve the surface
            current_click_list, pred_probs, pred_mask = evaluate_surface(
                image=sample.image,
                gt_mask = sample.gt_mask(cidx2objid[next_cidx]), predictor = predictor,
                max_iou_thr = max_iou_thr,
                clicker=clickers[cidx2objid[next_cidx]], done_clicks= click_nums[cidx2objid[next_cidx]],
                prev_mask = conf_masks[cidx2objid[next_cidx]],
                sample_id = index, seg_intent= seg_intents[cidx2objid[next_cidx]], other_clickers=other_clickers,
                shared_clicks = shared_clicks, other_modalities = other_modalities, **kwargs
            )
            old_multi_pred_mask = copy.deepcopy(multi_pred_mask)
            # Update the data
            # Extension of surface
            multi_pred_mask[pred_mask] = next_cidx
            # Retraction of surface
            multi_pred_mask[np.logical_and(
                np.logical_not(pred_mask),
                multi_pred_mask == next_cidx
            )] = 0
            # Update the masks
            for cidx, oid in cidx2objid.items():
                if cidx == next_cidx:
                    # We have a fresh mask for the item at next_cidx
                    conf_masks[oid] = pred_probs
                else:
                    # Everything that has been changed to the next_cidx surface is set to 0 on all other masks
                    conf_masks[oid][pred_mask] = 0.0

            # Update the click number
            click_nums[cidx2objid[next_cidx]] = len(current_click_list)

            next_cidx, success = get_next_cidx(
                multi_gt_mask, multi_pred_mask, click_nums, max_clicks, min_avg_iou, cidx2objid, max_iou_thr
            )

            if worsen_visualize_results:
                vizualize_worsening(
                    multi_gt_mask=multi_gt_mask, multi_pred_mask=multi_pred_mask, old_multi_pred_mask=old_multi_pred_mask,
                    image=sample.image, clickers=clickers, cidx2objid=cidx2objid, palette_name=palette_name, dataset_name=dataset_name,
                    worsened_counter=worsened_counter, worsen_visualization_path=worsen_visualization_path, other_modalities=other_modalities
                )
                worsened_counter += 1

        surface_clicks = [click_num for oid, click_num in click_nums.items()]
        all_surface_clicks.append(surface_clicks)

        _, class_ious = get_avg_iou(multi_gt_mask, multi_pred_mask)
        for c_iou in class_ious:
            if c_iou < min_avg_iou:
                failed_surfaces.append(1.0)
            else:
                failed_surfaces.append(0.0)

        if visualize_results:
            visualization.draw_qualitative_example_multi_surface(
                image=sample.image, clickers=clickers, cidx2objid=cidx2objid, palette_name=palette_name,
                multi_pred_mask=multi_pred_mask, multi_gt_mask=multi_gt_mask, dataset_name=dataset_name,
                sample_id=index, visualization_path=visualization_path, other_modalities=other_modalities
            )

    end_time = time()
    elapsed_time = end_time - start_time

    return all_surface_clicks, elapsed_time, failed_surfaces


def evaluate_surface(image, gt_mask, predictor, max_iou_thr, clicker, done_clicks,
                    prev_mask,
                    pred_thr=0.49, max_clicks=20,
                    sample_id=None, seg_intent= None, other_clickers=None, shared_clicks=0,
                    dataset_name=None, visualize_results=False, visualization_path=None, other_modalities=dict()):

    pred_mask = np.zeros_like(gt_mask)

    with torch.no_grad():
        predictor.set_input_image(image, other_modalities=other_modalities)

        for click_indx in range(done_clicks, max_clicks):
            clicker.make_next_click(pred_mask)
            prev_mask_torch = torch.tensor(prev_mask).unsqueeze(0).unsqueeze(0)
            prev_mask_torch = prev_mask_torch.to(predictor.device)
            seg_intent = torch.tensor(seg_intent).unsqueeze(0).to(predictor.device)

            pred_probs = predictor.get_prediction(clicker, prev_mask_torch,
                                                  seg_intent, other_clickers, shared_clicks,
                                                  pred_thr)

            pred_mask = pred_probs > pred_thr

            iou = utils.get_iou(gt_mask, pred_mask)

            if iou >= max_iou_thr:
                break


        return clicker.clicks_list, pred_probs, pred_mask


def get_avg_iou(multi_gt_mask, multi_pred_mask):
    gt_classes = np.unique(multi_gt_mask)
    if np.all(multi_gt_mask == 0):
        return 1.0, []

    if 0 in gt_classes:
        gt_classes = gt_classes[1:]

    class_ious = []
    for gt_class in gt_classes:
        # TODO: Do we need to account for the ignore label here?
        class_ious.append(utils.get_iou(
            np.where(multi_gt_mask == gt_class, 1, 0),
            multi_pred_mask == gt_class
        ))

    avg_iou = np.mean(np.array(class_ious))
    return avg_iou, class_ious


def get_next_cidx(multi_gt_mask, multi_pred_mask,
        click_nums, max_clicks, min_avg_iou, cidx2objid, max_iou_thr):
    # Do we even need one click (might be 100% background) ?
    avg_iou, class_ious = get_avg_iou(multi_gt_mask, multi_pred_mask)
    if avg_iou < min_avg_iou:
        smallest_iou_cidx, smallest_iou = -1, 1.0
        for cidx, class_iou in enumerate(class_ious, start=1):
            oid = cidx2objid[cidx]
            if click_nums[oid] < max_clicks and class_iou < smallest_iou and class_iou < max_iou_thr:
                # We are allowed do some more clicks on this object.
                smallest_iou_cidx = cidx
                smallest_iou = class_iou
        success = False

    else:
        smallest_iou_cidx, success = -1, True

    return smallest_iou_cidx, success

def vizualize_worsening(
        multi_gt_mask, multi_pred_mask, old_multi_pred_mask,
        image, clickers, cidx2objid, palette_name, dataset_name,
        worsened_counter, worsen_visualization_path, other_modalities, worsening_threshold=-0.1
):
    _, old_ious = get_avg_iou(multi_gt_mask, old_multi_pred_mask)
    _, new_ious = get_avg_iou(multi_gt_mask, multi_pred_mask)

    min_worsening = 1.0 # If worsening is a negative number, a mask will have worsened
    worst_cidx = 0
    for cidx, (o_iou, n_iou) in enumerate(zip(old_ious, new_ious), start=1):
        cidx_worsening = n_iou - o_iou
        if cidx_worsening < min_worsening:
            min_worsening = cidx_worsening
            worst_cidx = cidx

    if min_worsening < worsening_threshold:
        print("WORSENING: ", min_worsening, "|", worst_cidx)
        visualization.draw_worsened_example_multi_surface(
            image = image, clickers = clickers, cidx2objid = cidx2objid, palette_name = palette_name,
            multi_pred_mask = multi_pred_mask, old_multi_pred_mask=old_multi_pred_mask, multi_gt_mask = multi_gt_mask, dataset_name = dataset_name,
            worsened_counter = worsened_counter, worsen_visualization_path = worsen_visualization_path, other_modalities = other_modalities
        )