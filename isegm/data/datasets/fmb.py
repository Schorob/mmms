import cv2
import json
import random
import numpy as np
from pathlib import Path
from isegm.data.base import ISDataset
from isegm.data.sample import DSample
from PIL import Image

class FMB(ISDataset):
    def __init__(self, dataset_path, split='train',
                 modalities = ["infrared"], **kwargs):
        super(FMB, self).__init__(**kwargs)

        assert split in ["train", "test", "trainval", "val"]
        if split == "test":
            split_folder = "test"
        else: # Split is "train", "val", "trainval"
            split_folder = "train"

        self.split = split
        self.dataset_path = Path(dataset_path)
        self.modalities = modalities

        split_path = self.dataset_path / split_folder
        img_path = split_path / "Visible"
        img_list = sorted(list(img_path.glob("*.png")))
        infrared_path = split_path / "Infrared"
        infrared_list = sorted(list(infrared_path.glob("*.png")))
        semantic_path = split_path / "Label"
        semantic_list = sorted(list(semantic_path.glob("*.png")))

        self.lists = {
            "img": img_list,
            "infrared": infrared_list,
            "semantic" : semantic_list
        }

        self.dataset_samples = np.arange(len(self.lists["img"])) # We only have indices and load later

        if split == "train":
            removed_samples = self.dataset_samples[::10]
            self.dataset_samples = np.setdiff1d(self.dataset_samples, removed_samples)
        elif split == "val":
            self.dataset_samples = self.dataset_samples[::10]
        # No changes if split == "trainval" or "test"

    def get_sample(self, index) -> DSample:
        img = np.array(Image.open(str(self.lists["img"][index])))
        semantic = np.array(Image.open(str(self.lists["semantic"][index]))).astype(np.int32)

        other_modalities = dict()
        if "infrared" in self.modalities:
            infrared = np.array(Image.open(str(self.lists["infrared"][index])))
            infrared = infrared[:, :, 0].astype(np.float32) / 255.0
            other_modalities["infrared"] = infrared


        # Now 0 is the background class
        fg_classes = []
        for class_id in np.unique(semantic):
            if class_id != 0:
                fg_classes.append(class_id)

        return DSample(img, semantic, objects_ids=fg_classes, sample_id=index, other_modalities=other_modalities)