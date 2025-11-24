import cv2
import json
import random
import numpy as np
from pathlib import Path
from isegm.data.base import ISDataset
from isegm.data.sample import DSample
from PIL import Image

class DELIVER(ISDataset):
    def __init__(self, dataset_path, split='train', reduction_factor=1,
                 modalities = ["depth", "lidar", "event", "hha", "pseudo_depth_dav2"], **kwargs):
        super(DELIVER, self).__init__(**kwargs)

        assert split in ["train", "val", "test"]
        self.split = split
        self.dataset_path = Path(dataset_path)
        self.modalities = modalities
        self.reduction_factor = reduction_factor

        self.lists = {
            "img" : list(sorted(self.dataset_path.glob("img/*/"+split+"/*/*.png"))),
            "semantic" : list(sorted(self.dataset_path.glob("semantic/*/"+split+"/*/*.png"))),
            "depth" : list(sorted(self.dataset_path.glob("depth/*/"+split+"/*/*.png"))),
            "lidar" : list(sorted(self.dataset_path.glob("lidar/*/"+split+"/*/*front.png"))),
            "event" : list(sorted(self.dataset_path.glob("event/*/"+split+"/*/*.png"))),
            "hha" : list(sorted(self.dataset_path.glob("hha/*/"+split+"/*/*.png"))),
            "pseudo_depth_dav2" : list(sorted(self.dataset_path.glob("pseudo_depth_dav2/*/"+split+"/*/*.png"))),
        }

        self.dataset_samples = np.arange(len(self.lists["img"]), step=reduction_factor) # We only have indices and load later

    def get_sample(self, index) -> DSample:
        img_path = self.lists["img"][index]
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        semantic_path = self.lists["semantic"][index]
        semantic = cv2.imread(str(semantic_path), cv2.IMREAD_UNCHANGED).astype(np.int32)
        semantic = semantic[:, :, 2]
        semantic[semantic == 255] = 0

        # Now 0 is the background class
        fg_classes = []
        for class_id in np.unique(semantic):
            if class_id != 0:
                fg_classes.append(class_id)

        other_modalities = dict()
        if "depth" in self.modalities:
            depth_path = self.lists["depth"][index]
            depth_map = np.array(Image.open(depth_path)) / 255.0
            depth_map = depth_map.astype(np.float32)
            depth_map = np.stack((depth_map, depth_map, depth_map), axis=2)
            other_modalities["depth"] = depth_map

        if "lidar" in self.modalities:
            lidar_path = self.lists["lidar"][index]
            lidar_map = np.array(Image.open(lidar_path)) / 255.0
            lidar_map = lidar_map.astype(np.float32)
            lidar_map = np.stack((lidar_map, lidar_map, lidar_map), axis=2)
            other_modalities["lidar"] = lidar_map

        if "event" in self.modalities:
            event_path = self.lists["event"][index]
            event_img = Image.open(event_path)

            # In DELIVER, some event images have been downscaled as a form of perturbation. 
            if event_img.height != img.shape[0] or event_img.width != img.shape[1]:
                event_img = event_img.resize((img.shape[1], img.shape[0]))
            event_map = np.array(event_img) / 255.0
            event_map = event_map.astype(np.float32)
            other_modalities["event"] = event_map

        if "pseudo_depth_dav2" in self.modalities:
            pseudo_depth_path = self.lists["pseudo_depth_dav2"][index]
            pseudo_depth_map = np.array(Image.open(pseudo_depth_path)) / 255.0
            pseudo_depth_map = pseudo_depth_map.astype(np.float32)
            pseudo_depth_map = np.stack((pseudo_depth_map, pseudo_depth_map, pseudo_depth_map), axis=2)
            other_modalities["pseudo_depth_dav2"] = pseudo_depth_map

        return DSample(img, semantic, objects_ids=fg_classes, sample_id=index, other_modalities=other_modalities)