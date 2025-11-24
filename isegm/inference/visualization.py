import matplotlib.pyplot as plt
import numpy as np
from skimage.draw import disk, circle_perimeter
from pathlib import Path
import cv2
from copy import deepcopy


# Palettes copied from https://github.com/jamycheung/DELIVER/blob/main/semseg/datasets

DELIVER_PALETTE = np.array([ # 25 classes
    [70, 70, 70],
    [100, 40, 40],
    [55, 90, 80],
    [220, 20, 60],
    [153, 153, 153],
    [157, 234, 50],
    [128, 64, 128],
    [244, 35, 232],
    [107, 142, 35],
    [0, 0, 142],
    [102, 102, 156],
    [220, 220, 0],
    [70, 130, 180],
    [81, 0, 81],
    [150, 100, 100],
    [230, 150, 140],
    [180, 165, 180],
    [250, 170, 30],
    [110, 190, 160],
    [170, 120, 50],
    [45, 60, 150],
    [145, 170, 100],
    [  0,  0, 230],
    [  0, 60, 100],
    [  0,  0, 70],
])

MCUBES_PALETTE = np.array([ # 20 Classes
    [ 44, 160,  44],
    [ 31, 119, 180],
    [255, 127,  14],
    [214,  39,  40],
    [140,  86,  75],
    [127, 127, 127],
    [188, 189,  34],
    [255, 152, 150],
    [ 23, 190, 207],
    [174, 199, 232],
    [196, 156, 148],
    [197, 176, 213],
    [247, 182, 210],
    [199, 199, 199],
    [219, 219, 141],
    [158, 218, 229],
    [ 57,  59, 121],
    [107, 110, 207],
    [156, 158, 222],
    [ 99, 121,  57]
])


def draw_qualitative_example_multi_surface(
        image, clickers, cidx2objid,
        multi_pred_mask, multi_gt_mask, dataset_name,
        sample_id, visualization_path, other_modalities,
        saturation_decay=0.3, palette_name="deliver",
        mask_opacity=0.3
    ):

    if palette_name == "mcubes": # ["mcubes", "deliver"]
        palette = MCUBES_PALETTE / 255.0
    else:
        palette = DELIVER_PALETTE / 255.0

    image = (image - image.min()) / (image.max() - image.min())

    # 1. Decrease saturation for better visibility
    image_gray = image.mean(axis=2, keepdims=True)
    image = saturation_decay*image_gray + (1.-saturation_decay)*image

    # 2. Plot the predicted mask to the image
    img_pred = plot_multi_mask(
        image, mask=multi_pred_mask, palette=palette,
        cidx2objid=cidx2objid, mask_opacity=mask_opacity,
    )
    img_pred_no_points = deepcopy(img_pred)

    # 3. Draw the clicks into the image
    for objid, clicker in clickers.items():
        current_color = palette[objid]
        current_click_list = clickers[objid].get_clicks()
        for cl in current_click_list:
            if cl.is_positive:
                # First draw a slightly larger whiter circle to serve as a boundary
                # ring for better visualization
                img_pred = draw_point_autosize(
                    img=img_pred, x=cl.coords[1], y=cl.coords[0],
                    color=np.array([1.,1.,1.]), factor=0.012
                )
                img_pred = draw_point_autosize(
                    img=img_pred, x=cl.coords[1], y=cl.coords[0],
                    color=current_color, factor=0.01
                )

    # 4. Draw the ground truth mask
    img_gt = plot_multi_mask(
        image, mask=multi_gt_mask, palette=palette,
        cidx2objid=cidx2objid, mask_opacity=mask_opacity,
    )

    folder = Path(visualization_path) / dataset_name
    folder.mkdir(parents=True, exist_ok=True)

    gt_name = str(folder / "{:05d}_gt_plot.jpg".format(sample_id))
    img_name = str(folder / "{:05d}_img.jpg".format(sample_id))
    pred_name = str(folder / "{:05d}_pred_plot.jpg".format(sample_id))
    pred_name_no_points = str(folder / "{:05d}_pred_plot_no_points.jpg".format(sample_id))

    cv2.imwrite(gt_name, img_gt[:, :, ::-1] * 255.0)
    cv2.imwrite(img_name, image[:, :, ::-1] * 255.0)
    cv2.imwrite(pred_name, img_pred[:, :, ::-1] * 255.0)
    cv2.imwrite(pred_name_no_points, img_pred_no_points[:, :, ::-1] * 255.0)

    # 5. Save the other modalities
    for mod_name, mod_map in other_modalities.items():
        mod_save_path = str(folder / "{:05d}_mod_{mod_name}.jpg".format(sample_id, mod_name=mod_name))
        if len(mod_map.shape) == 3:
            mod_map_plot = mod_map[:, :, ::-1]
        else:
            mod_map_plot = mod_map

        if mod_name == "lidar":
            mod_map_plot = mod_map_plot.mean(axis=2)
            mod_map_plot = (mod_map_plot - mod_map_plot.min()) / (mod_map_plot.max() - mod_map_plot.min())
            mod_map_plot = (mod_map_plot * 255.0).astype(np.uint8)
            mod_map_plot = cv2.applyColorMap(mod_map_plot, cv2.COLORMAP_VIRIDIS) / 255.

        cv2.imwrite(mod_save_path, mod_map_plot * 255.0)



def draw_worsened_example_multi_surface(
        image, clickers, cidx2objid,
        multi_pred_mask, old_multi_pred_mask, multi_gt_mask, dataset_name,
        worsened_counter, worsen_visualization_path, other_modalities,
        saturation_decay=0.3, palette_name="deliver",
        mask_opacity=0.3
    ):

    if palette_name == "mcubes": # ["mcubes", "deliver"]
        palette = MCUBES_PALETTE / 255.0
    else:
        palette = DELIVER_PALETTE / 255.0

    image = (image - image.min()) / (image.max() - image.min())

    # 1. Decrease saturation for better visibility
    image_gray = image.mean(axis=2, keepdims=True)
    image = saturation_decay*image_gray + (1.-saturation_decay)*image

    # 2. Plot the new predicted mask to the image
    img_pred_new = plot_multi_mask(
        image, mask=multi_pred_mask, palette=palette,
        cidx2objid=cidx2objid, mask_opacity=mask_opacity,
    )

    # 3. Draw the old predicted mask onto the image
    img_pred_old = plot_multi_mask(
        image, mask=old_multi_pred_mask, palette=palette,
        cidx2objid=cidx2objid, mask_opacity=mask_opacity,
    )

    # 4. Draw the ground truth mask
    img_gt = plot_multi_mask(
        image, mask=multi_gt_mask, palette=palette,
        cidx2objid=cidx2objid, mask_opacity=mask_opacity,
    )

    folder = Path(worsen_visualization_path) / dataset_name
    folder.mkdir(parents=True, exist_ok=True)

    gt_name = str(folder / "{:05d}_gt_plot.jpg".format(worsened_counter))
    pred_new_name = str(folder / "{:05d}_pred_new.jpg".format(worsened_counter))
    pred_old_name = str(folder / "{:05d}_pred_old.jpg".format(worsened_counter))

    cv2.imwrite(gt_name, img_gt[:, :, ::-1] * 255.0)
    cv2.imwrite(pred_new_name, img_pred_new[:, :, ::-1] * 255.0)
    cv2.imwrite(pred_old_name, img_pred_old[:, :, ::-1] * 255.0)

    # 5. Save the other modalities
    for mod_name, mod_map in other_modalities.items():
        mod_save_path = str(folder / "{:05d}_mod_{mod_name}.jpg".format(worsened_counter, mod_name=mod_name))
        if len(mod_map.shape) == 3:
            mod_map_plot = mod_map[:, :, ::-1]
        else:
            mod_map_plot = mod_map

        if mod_name == "lidar":
            mod_map_plot = mod_map_plot.mean(axis=2)
            mod_map_plot = (mod_map_plot - mod_map_plot.min()) / (mod_map_plot.max() - mod_map_plot.min())
            mod_map_plot = (mod_map_plot * 255.0).astype(np.uint8)
            mod_map_plot = cv2.applyColorMap(mod_map_plot, cv2.COLORMAP_VIRIDIS) / 255.

        cv2.imwrite(mod_save_path, mod_map_plot * 255.0)





def draw_qualitative_example(image, clicks_list, pred_mask, gt_mask,
    saturation_decay = 0.3, mask_color=[0.1, 0.1, 0.9],
    mask_opacity=0.3, pos_point_color=[0.,1.,0.], neg_point_color=[1.,0.,0.],
    point_radius=4,ring_thickness=2, dataset_name=None, sample_id=None,
    visualization_path=None
    ):

    # Numpy conversions
    mask_color = np.array(mask_color)
    pos_point_color = np.array(pos_point_color)
    neg_point_color = np.array(neg_point_color)

    # 1. Decrease saturation for better visibility
    image_gray = image.mean(axis=2, keepdims=True)
    image = saturation_decay*image_gray + (1.-saturation_decay)*image

    # 2. Plot predicted mask to the image
    image_pred = plot_mask(image, pred_mask, mask_color, mask_opacity)

    # 3. Draw the points to the image
    for cl in clicks_list:
        color = pos_point_color if cl.is_positive else neg_point_color
        # First draw a slightly larger whiter circle to serve as a boundary
        # ring for better visualization
        image_pred = draw_point_autosize(
            img=image_pred, x=cl.coords[1], y=cl.coords[0],
            color=np.array([1.,1.,1.]), factor=0.02
        )
        image_pred = draw_point_autosize(
            img=image_pred, x=cl.coords[1], y=cl.coords[0],
            color=color, factor=0.017
        )

    # 4. Draw the ground truth mask
    image_gt = plot_mask(image, gt_mask, mask_color, mask_opacity)


    ############################
    #fig, ax = plt.subplots(2, 1)
    #ax[0].imshow(image_pred)
    #ax[1].imshow(image_gt)
    #plt.show()
    folder = Path(visualization_path) / dataset_name
    folder.mkdir(parents=True, exist_ok=True)

    gt_name = str(folder / "{:05d}_gt_plot.png".format(sample_id))
    pred_name = str(folder / "{:05d}_pred_plot.png".format(sample_id))

    cv2.imwrite(gt_name, image_gt[:, :, ::-1] * 255.0)
    cv2.imwrite(pred_name, image_pred[:, :, ::-1] * 255.0)



def draw_point_autosize(img, x, y, color, factor=0.02):
    height = img.shape[0]
    x, y = int(np.floor(x)), int(np.floor(y))
    radius = int(np.floor(factor * height))

    drr, dcc = disk((y, x), radius)
    crr, ccc = circle_perimeter(y, x, radius)

    img = np.copy(img)

    # Prune the drawings
    drr_new, dcc_new = [], []
    for dr, dc in zip(drr, dcc):
        if dr < img.shape[0] and dc < img.shape[1]:
            drr_new.append(dr)
            dcc_new.append(dc)
    drr, dcc = np.array(drr_new), np.array(dcc_new)

    crr_new, ccc_new = [], []
    for cr, cc in zip(crr, ccc):
        if cr < img.shape[0] and cc < img.shape[1]:
            crr_new.append(cr)
            ccc_new.append(cc)
    crr, ccc = np.array(crr_new), np.array(ccc_new)

    img[drr, dcc] = color
    img[crr, ccc] = np.array([1., 1., 1.])

    return img

def plot_mask(img, mask, color, mask_opacity=0.5):
    img_plot = np.where(
        mask[..., np.newaxis] == 1,
        img * mask_opacity + (1. - mask_opacity) * color,
        img
    )
    return img_plot

def plot_multi_mask(img, mask, palette, cidx2objid, mask_opacity=0.5):
    img_plot = deepcopy(img)
    for cidx, objid in cidx2objid.items():
        current_color = palette[cidx2objid[cidx]]
        img_plot = np.where(
            mask[..., np.newaxis] == cidx,
            img_plot * mask_opacity + (1. - mask_opacity) * current_color,
            img_plot
        )

    return img_plot