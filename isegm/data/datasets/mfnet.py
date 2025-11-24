import cv2
import json
import random
import numpy as np
from pathlib import Path
from isegm.data.base import ISDataset
from isegm.data.sample import DSample
from PIL import Image

class MFNet(ISDataset):
    def __init__(self, dataset_path, split='train', reduction_factor=1,
                 modalities = ["thermal"], **kwargs):
        super(MFNet, self).__init__(**kwargs)

        assert split in ["train", "val", "test"]
        self.split = split
        self.dataset_path = Path(dataset_path)
        self.modalities = modalities
        self.reduction_factor = reduction_factor
        split_file = open(self.dataset_path / (split + ".txt"), "r")
        split_list = [entry.strip() for entry in split_file.readlines()]
        split_list = [entry for entry in split_list if entry[-5:] != "_flip"]

        black_list_file = open(self.dataset_path / "black_list.txt", "r")
        black_list = [entry.strip() for entry in black_list_file.readlines()]

        split_list = [entry for entry in split_list if entry not in black_list]

        self.lists = {
            "img_and_thermal": [str(self.dataset_path / "images" / (entry + ".png")) for entry in split_list],
            "semantic" : [str(self.dataset_path / "labels" / (entry + ".png")) for entry in split_list]
        }

        self.dataset_samples = np.arange(len(self.lists["img_and_thermal"]), step=reduction_factor) # We only have indices and load later

    def get_sample(self, index) -> DSample:
        img_and_thermal_path = self.lists["img_and_thermal"][index]
        img_and_thermal = np.array(Image.open(str(img_and_thermal_path)))
        img, thermal = img_and_thermal[:, :, :3], img_and_thermal[:, :, 3]

        semantic_path = self.lists["semantic"][index]
        semantic = cv2.imread(str(semantic_path), cv2.IMREAD_UNCHANGED).astype(np.int32)

        # Now 0 is the background class
        fg_classes = []
        for class_id in np.unique(semantic):
            if class_id != 0:
                fg_classes.append(class_id)

        other_modalities = dict()
        if "thermal" in self.modalities:
            thermal = thermal.astype(np.float32) / 255.0
            other_modalities["thermal"] = thermal

        return DSample(img, semantic, objects_ids=fg_classes, sample_id=index, other_modalities=other_modalities)