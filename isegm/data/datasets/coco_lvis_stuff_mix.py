import cv2
import json
import random
import numpy as np
from pathlib import Path
from isegm.data.base import ISDataset
from isegm.data.sample import DSample
import pickle
from copy import deepcopy

class CocoLvisStuffMix(ISDataset):
    def __init__(self, cocolvis_path, cocostuff_path, split='train', stuff_prob=0.0,
                 allow_list_name=None, anno_file='hannotation.pickle', cocolvis_prob=0.5,
                 unbalanced_mix = False, **kwargs):
        super(CocoLvisStuffMix, self).__init__(**kwargs)

        self.cocolvis_sub = CocoLvisDataset_Subset(
            dataset_path=cocolvis_path, split=split, stuff_prob=stuff_prob, allow_list_name=allow_list_name,
            anno_file=anno_file
        )
        self.cocostuff_sub = CocoStuff_Subset(dataset_path=cocostuff_path, split = split)
        self.cocolvis_prob = cocolvis_prob
        self.unbalanced_mix = unbalanced_mix

        self.dataset_samples = [
            0 for _ in self.cocolvis_sub.dataset_samples
        ] + [
            1 for _ in self.cocostuff_sub.dataset_samples
        ]

    def get_sample(self, index) -> DSample :
        if self.unbalanced_mix:
            dataset_idx = self.dataset_samples[index]
            if dataset_idx == 0:
                sample = self.cocolvis_sub.get_sample(index)
            else: # dataset_idx == 1
                sample = self.cocostuff_sub.get_sample(index)

        else: # We balance with cocolvis_prob
            if np.random.random() < self.cocolvis_prob:
                r_idx = np.random.randint(len(self.cocolvis_sub.dataset_samples))
                sample = self.cocolvis_sub.get_sample(r_idx)
            else:
                r_idx = np.random.randint(len(self.cocostuff_sub.dataset_samples))
                sample = self.cocostuff_sub.get_sample(r_idx)

        return sample


class CocoStuff_Subset:
    def __init__(self, dataset_path, split='train'):

        assert split in ["train", "val"]
        self.split = split
        self.dataset_path = Path(dataset_path)

        if split == "train":
            image_folder = self.dataset_path / "train2017"
            stuff_mask_folder = self.dataset_path / "cocostuff" / "train2017"
        elif split == "val":
            image_folder = self.dataset_path / "val2017"
            stuff_mask_folder = self.dataset_path / "cocostuff" / "val2017"
        else:
            raise NotImplementedError


        image_path_list = list(sorted(image_folder.glob("*.jpg")))
        stuff_path_list = list(sorted(stuff_mask_folder.glob("*.png")))

        self.dataset_samples = list(zip(image_path_list, stuff_path_list))
        # TODO: Shortened dataset
        #self.dataset_samples = self.dataset_samples[:50]

    def get_sample(self, index) -> DSample:
        img_path, mask_path = self.dataset_samples[index]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED).astype(np.int32)

        #fg_classes = np.unique(mask)
        #if 255 in fg_classes:
        #    fg_classes = fg_classes[:-1]
        #chosen_class = np.random.choice(fg_classes, size=1)
        #mask = np.where(mask == chosen_class, 1, 0)

        mask = np.where(mask != 255, mask+1, 0)
        # Now 0 is the background class
        fg_classes = []
        for class_id in np.unique(mask):
            if class_id != 0:
                fg_classes.append(class_id)

        # All here is stuff ->> seg_intents = 1
        return DSample(image, mask, objects_ids=fg_classes, sample_id=index, seg_intents=1)



class CocoLvisDataset_Subset:
    def __init__(self, dataset_path, split='train', stuff_prob=0.0,
                 allow_list_name=None, anno_file='hannotation.pickle'):
        dataset_path = Path(dataset_path)
        self._split_path = dataset_path / split
        self.split = split
        self._images_path = self._split_path / 'images'
        self._masks_path = self._split_path / 'masks'
        self.stuff_prob = stuff_prob

        with open(self._split_path / anno_file, 'rb') as f:
            self.dataset_samples = sorted(pickle.load(f).items())

        if allow_list_name is not None:
            allow_list_path = self._split_path / allow_list_name
            with open(allow_list_path, 'r') as f:
                allow_images_ids = json.load(f)
            allow_images_ids = set(allow_images_ids)

            self.dataset_samples = [sample for sample in self.dataset_samples
                                    if sample[0] in allow_images_ids]

    def get_sample(self, index) -> DSample:
        image_id, sample = self.dataset_samples[index]
        image_path = self._images_path / f'{image_id}.jpg'

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        packed_masks_path = self._masks_path / f'{image_id}.pickle'
        with open(packed_masks_path, 'rb') as f:
            encoded_layers, objs_mapping = pickle.load(f)
        layers = [cv2.imdecode(x, cv2.IMREAD_UNCHANGED) for x in encoded_layers]
        layers = np.stack(layers, axis=2)

        instances_info = deepcopy(sample['hierarchy'])
        seg_intents = []
        for inst_id, inst_info in list(instances_info.items()):
            if inst_info is None:
                inst_info = {'children': [], 'parent': None, 'node_level': 0}
                instances_info[inst_id] = inst_info
            inst_info['mapping'] = objs_mapping[inst_id]
            seg_intents.append(0) # Instance ->> seg_intent is 0

        if self.stuff_prob > 0 and random.random() < self.stuff_prob:
            for inst_id in range(sample['num_instance_masks'], len(objs_mapping)):
                instances_info[inst_id] = {
                    'mapping': objs_mapping[inst_id],
                    'parent': None,
                    'children': []
                }
                seg_intents.append(1) # Stuff ->> seg_intent = 1
        else:
            for inst_id in range(sample['num_instance_masks'], len(objs_mapping)):
                layer_indx, mask_id = objs_mapping[inst_id]
                layers[:, :, layer_indx][layers[:, :, layer_indx] == mask_id] = 0


        return DSample(image, layers, objects=instances_info, seg_intents=seg_intents)


if __name__ == "__main__":
    my_subset = CocoLvisDataset_Subset("/data/raid_ssd/schoerob/cocolvis", stuff_prob=1.0)
    for i in range(len(my_subset.dataset_samples)):
        print(my_subset.get_sample(i))
