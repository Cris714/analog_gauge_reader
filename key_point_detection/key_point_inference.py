from PIL import Image
import torch

from key_point_detection.key_point_extraction import full_key_point_extraction
from key_point_detection.model import load_model
from key_point_detection.key_point_dataset import custom_transforms

_KEYPOINT_INFERENCERS = {}


def _resolve_torch_device(device=None):
    if device is None or str(device).lower() == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


class KeyPointInference:
    def __init__(self, model_path, device=None):
        self.device = _resolve_torch_device(device)
        self.model = load_model(model_path, device=self.device)

    def predict_heatmaps(self, image):
        img = Image.fromarray(image)
        image_t = custom_transforms(train=False, image=img)
        image_t = image_t.unsqueeze(0).to(self.device, non_blocking=True)

        with torch.inference_mode():
            heatmaps = self.model(image_t)

        heatmaps = heatmaps.detach().squeeze(0).cpu().numpy()
        return heatmaps


def get_key_point_inferencer(model_path, device=None):
    resolved = _resolve_torch_device(device)
    cache_key = (model_path, str(resolved))
    if cache_key not in _KEYPOINT_INFERENCERS:
        _KEYPOINT_INFERENCERS[cache_key] = KeyPointInference(model_path, device=resolved)
    return _KEYPOINT_INFERENCERS[cache_key]


def detect_key_points(heatmaps):
    key_point_list = full_key_point_extraction(heatmaps, 0.6)

    return key_point_list
