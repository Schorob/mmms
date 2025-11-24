from isegm.data.datasets import CocoLvisDataset, SHSeg
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path


DATASET_PATH = "/data/raid_ssd/schoerob/cocolvis"
SAMPLE_DIR = "/data/raid_ssd/schoerob/plotted_gt_samples/cocolvis"
COLOR = np.array([0., 0., 1.])
mask_opacity = 0.3

my_dataset = CocoLvisDataset(DATASET_PATH)

os.makedirs(SAMPLE_DIR, exist_ok=True)

for i in range(2000):
    my_sample = my_dataset.get_sample(i)
    sample_img = my_sample.image / 255.
    rand_obj_id = np.random.choice(my_sample.objects_ids)
    rand_obj_mask = my_sample.gt_mask(rand_obj_id)

    img_plot = np.where(
        rand_obj_mask[..., np.newaxis] == 1,
        sample_img * mask_opacity + (1. - mask_opacity) * COLOR,
        sample_img
    )
    img_pil = Image.fromarray(
        (img_plot * 255.).astype(np.uint8)
    )
    img_plot_path = Path(SAMPLE_DIR) / "{:05d}.png".format(i)
    img_pil.save(img_plot_path)
    print(i)