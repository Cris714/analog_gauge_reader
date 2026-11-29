import torch
from ultralytics import YOLO

_DETECTION_MODELS = {}


def _resolve_device_str(device=None):
    if device is None or str(device).lower() == 'auto':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    return str(device)


def get_detection_model(model_path='best.pt', device=None):
    device_str = _resolve_device_str(device)
    cache_key = (model_path, device_str)
    if cache_key not in _DETECTION_MODELS:
        model = YOLO(model_path)
        model.to(device_str)
        _DETECTION_MODELS[cache_key] = model
    return _DETECTION_MODELS[cache_key]


def detection_gauge_face(img, model_path='best.pt', device=None):
    '''
    uses yolo v8 to get bounding box of gauge face
    :param img: numpy image
    :param model_path: path to yolov8 detection model
    :param device: torch device string (e.g. 'cuda:0', 'cpu', or 'auto')
    :return: highest confidence box for further processing and list of all boxes for visualization
    '''
    device_str = _resolve_device_str(device)
    model = get_detection_model(model_path, device=device_str)

    results = model(img, device=device_str, verbose=False)  # run inference, detects gauge face and needle

    # get list of detected boxes, already sorted by confidence
    boxes = results[0].boxes

    if len(boxes) == 0:
        raise Exception("No gauge detected in image")

    # get highest confidence box which is of a gauge face
    gauge_face_box = boxes[0]

    box_list = []
    for box in boxes:
        box_list.append(box.xyxy[0].cpu().int())

    return gauge_face_box.xyxy[0].cpu().int(), box_list
