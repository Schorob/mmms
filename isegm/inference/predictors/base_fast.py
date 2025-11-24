import torch
import torch.nn.functional as F
from torchvision import transforms
from isegm.inference.transforms import AddHorizontalFlip, SigmoidForPred, LimitLongestSide
from copy import deepcopy
import random
random.seed(12345)


class FastBasePredictor(object):
    def __init__(self, model, device,
                 net_clicks_limit=None,
                 with_flip=False,
                 zoom_in=None,
                 max_size=None,
                 **kwargs):
        self.with_flip = with_flip
        self.net_clicks_limit = net_clicks_limit
        self.original_image = None
        self.device = device
        self.zoom_in = zoom_in
        self.prev_prediction = None
        self.model_indx = 0
        self.click_models = None
        self.net_state_dict = None

        if isinstance(model, tuple):
            self.net, self.click_models = model
        else:
            self.net = model

        self.to_tensor = transforms.ToTensor()

        self.transforms = [zoom_in] if zoom_in is not None else []
        if max_size is not None:
            self.transforms.append(LimitLongestSide(max_size=max_size))
        self.transforms.append(SigmoidForPred())
        if with_flip:
            self.transforms.append(AddHorizontalFlip())

    def set_input_image(self, image, other_modalities=dict()):
        image_nd = self.to_tensor(image)
        for transform in self.transforms:
            transform.reset()
        self.original_image = image_nd.to(self.device)
        if len(self.original_image.shape) == 3:
            self.original_image = self.original_image.unsqueeze(0)

        self.original_other_modalities = dict()
        for mod_name, mod_map in other_modalities.items():
            self.original_other_modalities[mod_name] = self.to_tensor(mod_map).to(self.device)
            if len(self.original_other_modalities[mod_name].shape) <= 3:
                self.original_other_modalities[mod_name] = self.original_other_modalities[mod_name].unsqueeze(0)

        self.prev_prediction = torch.zeros_like(self.original_image[:, :1, :, :])

        input_image = self.original_image

        # We assume this to work, since the channel dimension (dim=1) is not touched by any
        # of the transforms. Also, all of the transforms seem to be geometric in nature.
        mod_channels = []
        if len(self.original_other_modalities) > 0:
            mod_map_list = [mod_map for mod_name, mod_map in self.original_other_modalities.items()]
            mod_channels = [mod_map.shape[1] for mod_map in mod_map_list]
            input_image = torch.cat([input_image] + mod_map_list, dim=1)

        image_nd, clicks_lists, is_image_changed = self.apply_transforms(
            input_image, clicks_lists=[[]]
        ) # We have no clicks during image setting time

        transformed_other_modalities = dict()
        if len(self.original_other_modalities) > 0:
            cumulative_channels = self.original_image.shape[1]
            for i, mod_name in enumerate(self.original_other_modalities.keys()):
                transformed_other_modalities[mod_name] = image_nd[
                    :, cumulative_channels:cumulative_channels + mod_channels[i]
                ]
                cumulative_channels += mod_channels[i]
            image_nd = image_nd[:, :self.original_image.shape[1]]

        self.net.set_image(image_nd, other_modalities=transformed_other_modalities)


    def get_prediction(self, clicker, prev_mask=None, seg_intent=None,
                       other_clickers = None, shared_clicks=0, pred_thr=0.49):
        if other_clickers is None or shared_clicks <= 0:
            clicks_list = clicker.get_clicks()
        else:
            prev_mask_discrete = prev_mask > pred_thr
            clicks_list = self.gather_other_clicks(clicker, other_clickers, shared_clicks, prev_mask_discrete)

        if self.click_models is not None:
            model_indx = min(clicker.click_indx_offset + len(clicks_list), len(self.click_models)) - 1
            if model_indx != self.model_indx:
                self.model_indx = model_indx
                self.net = self.click_models[model_indx]

        input_image = self.original_image
        if prev_mask is None:
            prev_mask = self.prev_prediction


        prev_mask, clicks_lists, is_image_changed = self.apply_transforms(
            prev_mask.float(), [clicks_list]
        )
        pred_logits = self._get_prediction_fast(prev_mask, clicks_lists, seg_intent)

        prediction = F.interpolate(pred_logits, mode='bilinear', align_corners=True,
                                   size=prev_mask.size()[2:])

        for t in reversed(self.transforms):
            prediction = t.inv_transform(prediction)

        if self.zoom_in is not None and self.zoom_in.check_possible_recalculation():
            return self.get_prediction(clicker)

        self.prev_prediction = prediction
        return prediction.cpu().numpy()[0, 0]

    def _get_prediction_fast(self, prev_mask, clicks_lists, seg_intent):
        points_nd = self.get_points_nd(clicks_lists)
        return self.net.apply_click(points_nd, seg_intent, prev_mask)['instances']

    def _get_transform_states(self):
        return [x.get_state() for x in self.transforms]

    def _set_transform_states(self, states):
        assert len(states) == len(self.transforms)
        for state, transform in zip(states, self.transforms):
            transform.set_state(state)

    def apply_transforms(self, image_nd, clicks_lists):
        is_image_changed = False
        for t in self.transforms:
            image_nd, clicks_lists = t.transform(image_nd, clicks_lists)
            is_image_changed |= t.image_changed

        return image_nd, clicks_lists, is_image_changed

    def get_points_nd(self, clicks_lists):
        total_clicks = []
        num_pos_clicks = [sum(x.is_positive for x in clicks_list) for clicks_list in clicks_lists]
        num_neg_clicks = [len(clicks_list) - num_pos for clicks_list, num_pos in zip(clicks_lists, num_pos_clicks)]
        num_max_points = max(num_pos_clicks + num_neg_clicks)
        if self.net_clicks_limit is not None:
            num_max_points = min(self.net_clicks_limit, num_max_points)
        num_max_points = max(1, num_max_points)

        for clicks_list in clicks_lists:
            clicks_list = clicks_list[:self.net_clicks_limit]
            pos_clicks = [click.coords_and_indx for click in clicks_list if click.is_positive]
            pos_clicks = pos_clicks + (num_max_points - len(pos_clicks)) * [(-1, -1, -1)]

            neg_clicks = [click.coords_and_indx for click in clicks_list if not click.is_positive]
            neg_clicks = neg_clicks + (num_max_points - len(neg_clicks)) * [(-1, -1, -1)]
            total_clicks.append(pos_clicks + neg_clicks)

        return torch.tensor(total_clicks, device=self.device)

    def get_states(self):
        return {
            'transform_states': self._get_transform_states(),
            'prev_prediction': self.prev_prediction.clone()
        }

    def set_states(self, states):
        self._set_transform_states(states['transform_states'])
        self.prev_prediction = states['prev_prediction']

    def gather_other_clicks(self, clicker, other_clickers, shared_clicks, prev_mask_discrete):
        STRATEGY = "prev_wrong" # Either "prev_wrong" or "random"
        clicks_list = clicker.get_clicks()
        click_idx = max([c.indx for c in clicks_list]) + 1

        all_other_clicks = []
        for other_clicker in other_clickers:
            for other_click in other_clicker.get_clicks():
                if other_click.is_positive:
                    # Positive clicks on other surfaces can be seen as negative clicks
                    new_click = deepcopy(other_click)
                    new_click.is_positive = False
                    all_other_clicks.append(new_click)

        if STRATEGY == "random":
            if len(all_other_clicks) > 0:
                k_sample = min(len(all_other_clicks), shared_clicks)
                added_clicks = random.sample(all_other_clicks, k=k_sample)
                for click in added_clicks:
                    click.indx = click_idx
                    click_idx += 1
                    clicks_list.append(click)
        elif STRATEGY == "prev_wrong":
            num_added_clicks = 0
            random.shuffle(all_other_clicks)
            for click in all_other_clicks:
                if num_added_clicks >= shared_clicks:
                    break
                if prev_mask_discrete[0, 0, click.coords[0], click.coords[1]]:
                    # Has been predicted to belong to the current area, but was already annotated
                    # as another area
                    print("Has been introduced")
                    click.indx = click_idx
                    click_idx += 1
                    clicks_list.append(click)
                    num_added_clicks += 1
        else:
            raise NotImplementedError


        return clicks_list
