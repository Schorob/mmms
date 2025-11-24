from scipy.io import loadmat
import numpy as np
import h5py
from isegm.data.base import ISDataset
from isegm.data.sample import DSample
from pathlib import  Path

class NYUv2FromMat(ISDataset):
    def __init__(self, dataset_path, split = "train", modalities=["depth"],  **kwargs):
        super(NYUv2FromMat, self).__init__(**kwargs)
        assert split in ["train", "trainval", "val", "test"]
        self.dataset_path = Path(dataset_path)
        self.split = split
        if split == "test":
            splitkey = "testNdxs"
        else: # split == "train", "trainval" or "val
            splitkey = "trainNdxs"
        self.modalities = modalities

        self.mat_path = self.dataset_path / "nyu_depth_v2_labeled.mat"
        self.mat = h5py.File(str(self.mat_path), "r")

        self.split_idxs = loadmat(str(self.dataset_path / "splits.mat"))[splitkey][:, 0]

        if split == "trainval":
            self.dataset_samples = self.split_idxs
        elif split == "test":
            self.dataset_samples = self.split_idxs
        elif split == "train":
            removed_samples = self.split_idxs[::10]
            self.dataset_samples = np.setdiff1d(self.split_idxs, removed_samples)
        else: # split == "val"
            self.dataset_samples = self.split_idxs[::10]


    def get_sample(self, index):
        filtered_idx = self.dataset_samples[index] - 1
        image = self.mat["images"][filtered_idx]
        image = np.transpose(image, (2, 1, 0))

        semantic = self.mat["labels"][filtered_idx].astype(np.int32)
        semantic = np.transpose(semantic, (1, 0))

        # Now 0 is the background class
        fg_classes = []
        for class_id in np.unique(semantic):
            if class_id != 0:
                fg_classes.append(class_id)

        other_modalities = dict()
        if "depth" in self.modalities:
            depth = self.mat["depths"][filtered_idx].astype(np.float32) / 255.0
            depth = np.transpose(depth, (1, 0))
            other_modalities["depth"] = depth

        return DSample(image, semantic, objects_ids=fg_classes, sample_id=index, other_modalities=other_modalities)

