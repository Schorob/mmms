import cv2
import json
import random
import numpy as np
from pathlib import Path
from isegm.data.base import ISDataset
from isegm.data.sample import DSample
from PIL import Image


class MCubeS(ISDataset):
    def __init__(self, dataset_path, split='train',
                 modalities = ['aolp', 'dolp', 'nir'], **kwargs):
        super(MCubeS, self).__init__(**kwargs)

        assert split in ["train", "val", "test"]
        self.split = split
        self.dataset_path = Path(dataset_path)
        self.modalities = modalities
        self._left_offset = 192
        split_file = open(self.dataset_path / ("list_folder/" + split + ".txt"), "r")
        split_list = [entry.strip() for entry in split_file.readlines()]
        split_file.close()

        self.dataset_samples = split_list # We only have indices and load later

    def get_sample(self, index) -> DSample:
        item_name = self.dataset_samples[index]
        ##############################################################
        rgb_path = self.dataset_path / ('polL_color/'+ item_name + '.png')
        aolp_sin_path = self.dataset_path / ('polL_aolp_sin/' + item_name + '.npy')
        aolp_cos_path = self.dataset_path / ('polL_aolp_cos/' + item_name + '.npy')
        dolp_path = self.dataset_path / ('polL_dolp/' + item_name + '.npy')
        nir_path = self.dataset_path / ('NIR_warped/' + item_name + '.png')
        target_path = self.dataset_path / ('GT/' + item_name + '.png')
        _img = cv2.imread(rgb_path,-1)[:,:,::-1]
        _img = _img.astype(np.float32)/65535 if _img.dtype==np.uint16 else _img.astype(np.float32)/255
        _target = cv2.imread(target_path,-1)
        _img, _target = _img[:,self._left_offset:], _target[:,self._left_offset:]

        other_modalities = dict()

        if "aolp" in self.modalities:
            _aolp_sin = np.load(aolp_sin_path)
            _aolp_cos = np.load(aolp_cos_path)
            _aolp = np.stack([_aolp_sin, _aolp_cos, _aolp_sin], axis=2)  # H x W x 3
            _aolp = _aolp[:, self._left_offset:]
            other_modalities['aolp'] = _aolp

        if "dolp" in self.modalities:
            dolp = np.load(dolp_path)
            _dolp = np.stack([dolp, dolp, dolp], axis=2) # H x W x 3
            _dolp = _dolp[:, self._left_offset:]
            other_modalities['dolp'] = _dolp

        if "nir" in self.modalities:
            nir = cv2.imread(nir_path, -1)
            nir = nir.astype(np.float32) / 65535 if nir.dtype == np.uint16 else nir.astype(np.float32) / 255
            _nir = np.stack([nir, nir, nir], axis=2)  # H x W x 3
            _nir = _nir[:,self._left_offset:]
            other_modalities['nir'] = _nir


        # Now 0 is the background class
        fg_classes = []
        for class_id in np.unique(_target):
            if class_id != 0:
                fg_classes.append(class_id)


        return DSample(_img, _target, objects_ids=fg_classes, sample_id=index, other_modalities=other_modalities)