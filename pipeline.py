import argparse
import os
import logging
import time
import json

import cv2
import numpy as np
from PIL import Image
import torch

from plots import RUN_PATH, Plotter
from gauge_detection.detection_inference import detection_gauge_face, get_detection_model
from ocr.ocr_inference import ocr, ocr_rotations, ocr_single_rotation, ocr_warp, get_mmocr_inferencer
from ocr.rapidocr_inference import get_rapidocr_engine, get_rapidocr_device, get_rapidocr_meta
from key_point_detection.key_point_inference import KeyPointInference, get_key_point_inferencer, detect_key_points
from geometry.ellipse import fit_ellipse, cart_to_pol, get_line_ellipse_point, \
    get_point_from_angle, get_polar_angle, get_theta_middle, get_ellipse_error
from angle_reading_fit.angle_converter import AngleConverter
from angle_reading_fit.line_fit import line_fit, line_fit_ransac
from segmentation.segmenation_inference import get_start_end_line, segment_gauge_needle, \
    get_segmentation_model, get_fitted_line, cut_off_line
# pylint: disable=no-name-in-module
# pylint: disable=no-member
from evaluation import constants

OCR_THRESHOLD = 0.7
RESOLUTION = (
    448, 448
)  # make sure both dimensions are multiples of 14 for keypoint detection

# Several flags to set or unset for pipeline
WRAP_AROUND_FIX = True
RANSAC = True

WARP_OCR = True

# if random_rotations true then random rotations.
RANDOM_ROTATIONS = False
ZERO_POINT_ROTATION = True

OCR_ROTATION = RANDOM_ROTATIONS or ZERO_POINT_ROTATION


def crop_image(img, box, flag=False, two_dimensional=False):
    """
    crop image
    :param img: orignal image
    :param box: in the xyxy format
    :return: cropped image
    """
    img = np.copy(img)
    if two_dimensional:
        cropped_img = img[box[1]:box[3],
                          box[0]:box[2]]  # image has format [y, x]
    else:
        cropped_img = img[box[1]:box[3],
                          box[0]:box[2], :]  # image has format [y, x, rgb]

    height = int(box[3] - box[1])
    width = int(box[2] - box[0])

    # want to preserve aspect ratio but make image square, so do padding
    if height > width:
        delta = height - width
        left, right = delta // 2, delta - (delta // 2)
        top = bottom = 0
    else:
        delta = width - height
        top, bottom = delta // 2, delta - (delta // 2)
        left = right = 0

    pad_color = [0, 0, 0]
    new_img = cv2.copyMakeBorder(cropped_img,
                                 top,
                                 bottom,
                                 left,
                                 right,
                                 cv2.BORDER_CONSTANT,
                                 value=pad_color)

    if flag:
        return new_img, (top, bottom, left, right)
    return new_img


def move_point_resize(point, original_resolution, resized_resolution):
    new_point_x = point[0] * resized_resolution[0] / original_resolution[0]
    new_point_y = point[1] * resized_resolution[1] / original_resolution[1]
    return new_point_x, new_point_y


# here assume that both resolutions are squared
def rescale_ellipse_resize(ellipse_params, original_resolution,
                           resized_resolution):
    x0, y0, ap, bp, phi = ellipse_params

    # move ellipse center
    x0_new, y0_new = move_point_resize((x0, y0), original_resolution,
                                       resized_resolution)

    # rescale axis
    scaling_factor = resized_resolution[0] / original_resolution[0]
    ap_x_new = scaling_factor * ap
    bp_x_new = scaling_factor * bp

    return x0_new, y0_new, ap_x_new, bp_x_new, phi


def resolve_device(device='auto'):
    if device is None or str(device).lower() == 'auto':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device_str = str(device)
    if device_str.startswith('cuda') and not torch.cuda.is_available():
        logging.warning("CUDA solicitado (%s) pero no disponible; usando CPU.", device_str)
        return 'cpu'
    return device_str


class GaugeReaderPipeline:
    """Pipeline persistente que precarga todos los modelos en GPU y queda listo para inferencia."""

    def __init__(self,
                 detection_model_path,
                 key_point_model_path,
                 segmentation_model_path,
                 ocr_model='rapidocr',
                 ocr_threshold=None,
                 ocr_text_score=None,
                 ocr_box_thresh=None,
                 ocr_allowlist=None,
                 device='auto',
                 warmup=True):
        self.detection_model_path = detection_model_path
        self.key_point_model_path = key_point_model_path
        self.segmentation_model_path = segmentation_model_path
        self.ocr_model = ocr_model
        self.ocr_threshold = ocr_threshold
        self.ocr_text_score = ocr_text_score
        self.ocr_box_thresh = ocr_box_thresh
        self.ocr_allowlist = ocr_allowlist
        self.device = resolve_device(device)

        t0 = time.time()
        self.detection_model = get_detection_model(self.detection_model_path, device=self.device)
        self.key_point_inferencer = get_key_point_inferencer(self.key_point_model_path, device=self.device)
        self.segmentation_model = get_segmentation_model(self.segmentation_model_path, device=self.device)

        ocr_lower = str(self.ocr_model).lower()
        ocr_dev = "cpu"
        ocr_extra = ""
        if ocr_lower in ['rapidocr', 'rapid_ocr', 'rapid']:
            use_cuda_ocr = self.device.startswith('cuda')
            self.ocr_engine = get_rapidocr_engine(
                use_cuda=use_cuda_ocr,
                text_score=self.ocr_text_score,
                box_thresh=self.ocr_box_thresh,
                allowlist=self.ocr_allowlist,
            )
            ocr_dev = get_rapidocr_device()
            meta = get_rapidocr_meta()
            extras = []
            if meta.get("text_score") is not None:
                extras.append(f"text_score={meta['text_score']}")
            if meta.get("box_thresh") is not None:
                extras.append(f"box_thresh={meta['box_thresh']}")
            if meta.get("allowlist"):
                extras.append(f"allowlist={meta['allowlist']}")
            if extras:
                ocr_extra = ", " + ", ".join(extras)
        elif ocr_lower in ['mmocr']:
            self.ocr_engine = get_mmocr_inferencer()
            ocr_dev = self.device
        else:
            self.ocr_engine = None

        self.load_time_sec = time.time() - t0
        self.device_info = {
            "detection": self.device,
            "keypoints": str(self.key_point_inferencer.device),
            "segmentation": self.device,
            "ocr": f"{self.ocr_model} ({ocr_dev}{ocr_extra})",
        }

        self.warmup_time_sec = 0.0
        if warmup:
            self._warmup()

    def _warmup(self):
        t0 = time.time()
        dummy = np.zeros((RESOLUTION[1], RESOLUTION[0], 3), dtype=np.uint8)
        try:
            self.detection_model(dummy, device=self.device, verbose=False)
        except Exception as e:
            logging.warning("Warmup detection warning: %s", e)
        try:
            self.key_point_inferencer.predict_heatmaps(dummy)
        except Exception as e:
            logging.warning("Warmup keypoints warning: %s", e)
        try:
            self.segmentation_model.predict(dummy, device=self.device, verbose=False)
        except Exception as e:
            logging.warning("Warmup segmentation warning: %s", e)
        try:
            ocr(dummy, visualize=False, ocr_model=self.ocr_model)
        except Exception as e:
            logging.warning("Warmup OCR warning: %s", e)
        if self.device.startswith('cuda') and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.warmup_time_sec = time.time() - t0

    def predict(self,
                image,
                image_is_raw=True,
                debug=False,
                eval_mode=False,
                run_path=None,
                step_callback=None):
        return process_image(
            image=image,
            detection_model_path=self.detection_model_path,
            key_point_model_path=self.key_point_model_path,
            segmentation_model_path=self.segmentation_model_path,
            run_path=run_path,
            debug=debug,
            eval_mode=eval_mode,
            image_is_raw=image_is_raw,
            ocr_model=self.ocr_model,
            ocr_threshold=self.ocr_threshold,
            step_callback=step_callback,
            device=self.device,
        )


def process_image(image, detection_model_path, key_point_model_path,
                  segmentation_model_path, run_path, debug, eval_mode,
                  image_is_raw=False, ocr_model='mmocr', ocr_threshold=None,
                  step_callback=None, device='auto'):

    resolved_device = resolve_device(device)
    should_write_disk = bool(run_path is not None and (debug or eval_mode))

    t_pipeline_start = time.perf_counter()
    timings_ms = {}

    result = []
    errors = {}
    result_full = {}

    if not image_is_raw:
        logging.info("Start processing image at path %s", image)
        image = Image.open(image).convert("RGB")
        image = np.asarray(image)
    else:
        logging.info("Start processing image")

    plotter = Plotter(run_path, image) if should_write_disk else None

    if eval_mode:
        result_full[constants.IMG_SIZE_KEY] = {
            'width': image.shape[1],
            'height': image.shape[0]
        }

    if debug and plotter is not None:
        plotter.save_img()

    # ------------------Gauge detection-------------------------
    if debug:
        print("-------------------")
        print("Gauge Detection")

    logging.info("Start Gauge Detection")

    t0 = time.perf_counter()
    box, all_boxes = detection_gauge_face(image, detection_model_path, device=resolved_device)

    if debug and plotter is not None:
        plotter.plot_bounding_box_img(all_boxes)

    # crop image to only gauge face
    cropped_img = crop_image(image, box)

    # resize
    cropped_resized_img = cv2.resize(cropped_img,
                                     dsize=RESOLUTION,
                                     interpolation=cv2.INTER_CUBIC)
    timings_ms["det"] = (time.perf_counter() - t0) * 1000.0

    if eval_mode:
        result_full[constants.GAUGE_DET_KEY] = {
            'x': box[0].item(),
            'y': box[1].item(),
            'width': box[2].item() - box[0].item(),
            'height': box[3].item() - box[1].item(),
        }

    if debug and plotter is not None:
        plotter.set_image(cropped_resized_img)
        plotter.plot_image('cropped')

    if step_callback is not None:
        step_callback("detection", {
            "cropped_resized_img": cropped_resized_img,
            "box": box,
        })

    logging.info("Finish Gauge Detection")

    # ------------------Key Point Detection-------------------------

    if debug:
        print("-------------------")
        print("Key Point Detection")

    logging.info("Start key point detection")

    t0 = time.perf_counter()
    key_point_inferencer = get_key_point_inferencer(key_point_model_path, device=resolved_device)
    heatmaps = key_point_inferencer.predict_heatmaps(cropped_resized_img)
    timings_ms["kp_nn"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    key_point_list = detect_key_points(heatmaps)
    timings_ms["kp_post"] = (time.perf_counter() - t0) * 1000.0

    key_points = key_point_list[1]
    start_point = key_point_list[0]
    end_point = key_point_list[2]

    if eval_mode:
        if start_point.shape == (1, 2):
            result_full[constants.KEYPOINT_START_KEY] = {
                'x': start_point[0][0],
                'y': start_point[0][1]
            }
        else:
            result_full[constants.KEYPOINT_START_KEY] = constants.FAILED
        if end_point.shape == (1, 2):
            result_full[constants.KEYPOINT_END_KEY] = {
                'x': end_point[0][0],
                'y': end_point[0][1]
            }
        else:
            result_full[constants.KEYPOINT_END_KEY] = constants.FAILED
        result_full[constants.KEYPOINT_NOTCH_KEY] = []
        for point in key_points:
            result_full[constants.KEYPOINT_NOTCH_KEY].append({
                'x': point[0],
                'y': point[1]
            })

    if debug and plotter is not None:
        plotter.plot_heatmaps(heatmaps)
        plotter.plot_key_points(key_point_list)

    if step_callback is not None:
        step_callback("keypoints", {
            "cropped_resized_img": cropped_resized_img,
            "start_point": start_point,
            "key_points": key_points,
            "end_point": end_point,
        })

    logging.info("Finish key point detection")

    # ------------------Ellipse Fitting-------------------------

    if debug:
        print("-------------------")
        print("Ellipse Fitting")

    logging.info("Start ellipse fitting")

    t0 = time.perf_counter()
    coeffs = fit_ellipse(key_points[:, 0], key_points[:, 1])
    try:
        ellipse_params = cart_to_pol(coeffs)
    except ValueError:
        logging.error("Ellipse parameters not an ellipse.")
        errors[constants.NOT_AN_ELLIPSE_ERROR_KEY] = True
        result.append({constants.READING_KEY: constants.FAILED})
        result_full[constants.OCR_NUM_KEY] = constants.FAILED
        result_full[constants.NEEDLE_MASK_KEY] = constants.FAILED
        if should_write_disk:
            write_files(result, result_full, errors, run_path, eval_mode)
        raise Exception("Ellipse parameters not an ellipse")

    ellipse_error = get_ellipse_error(key_points, ellipse_params)
    errors["Ellipse fit error"] = ellipse_error

    if debug and plotter is not None:
        plotter.plot_ellipse(key_points, ellipse_params, 'key_points')

    logging.info("Finish ellipse fitting")

    # calculate zero point

    # Find bottom point to set there the zero for wrap around
    if WRAP_AROUND_FIX and start_point.shape == (1, 2) \
        and end_point.shape == (1, 2):
        theta_start = get_polar_angle(start_point.flatten(), ellipse_params)
        theta_end = get_polar_angle(end_point.flatten(), ellipse_params)
        theta_zero = get_theta_middle(theta_start, theta_end)
    else:
        bottom_middle = np.array((RESOLUTION[0] / 2, RESOLUTION[1]))
        theta_zero = get_polar_angle(bottom_middle, ellipse_params)

    zero_point = get_point_from_angle(theta_zero, ellipse_params)
    timings_ms["ellipse"] = (time.perf_counter() - t0) * 1000.0
    if debug and plotter is not None:
        plotter.plot_zero_point_ellipse(np.array(zero_point),
                                        np.vstack((start_point, end_point)),
                                        ellipse_params)

    if step_callback is not None:
        step_callback("ellipse", {
            "ellipse_params": ellipse_params,
            "ellipse_error": ellipse_error,
            "zero_point": zero_point,
            "start_point": start_point,
            "end_point": end_point,
            "key_points": key_points,
        })

    # ------------------OCR-------------------------

    # Important detail here: we do the ocr on the cropped non resized image,
    # to not limit the ocr resolution

    if debug:
        print("-------------------")
        print("OCR")

    logging.info("Start OCR")

    t0 = time.perf_counter()
    MAX_OCR_DIM = 1024
    h_crop, w_crop = cropped_img.shape[:2]
    max_crop_dim = max(h_crop, w_crop)
    if max_crop_dim > MAX_OCR_DIM:
        scale_ocr = MAX_OCR_DIM / max_crop_dim
        ocr_input_img = cv2.resize(cropped_img, (int(w_crop * scale_ocr), int(h_crop * scale_ocr)),
                                   interpolation=cv2.INTER_AREA)
    else:
        ocr_input_img = cropped_img

    ocr_img_resolution = (ocr_input_img.shape[1], ocr_input_img.shape[0])

    if RANDOM_ROTATIONS:
        ocr_readings, ocr_visualization, degree = ocr_rotations(
            ocr_input_img, plotter, debug, ocr_model=ocr_model)
        logging.info("Rotate image by %s degrees", degree)
        if eval_mode:
            result_full[constants.OCR_ROTATION_KEY] = degree
    elif WARP_OCR:
        # resize the zero point and ellipse center to original resolution
        res_zero_point = list(
            move_point_resize(zero_point, RESOLUTION, ocr_img_resolution))
        res_ellipse_params = rescale_ellipse_resize(ellipse_params, RESOLUTION,
                                                    ocr_img_resolution)
        # Here we use zero-point rotation
        if OCR_ROTATION:
            ocr_readings, ocr_visualization, degree = ocr_warp(
                ocr_input_img, res_zero_point, res_ellipse_params, plotter,
                debug, RANDOM_ROTATIONS, ZERO_POINT_ROTATION, ocr_model=ocr_model)
            logging.info("Rotate image by %s degrees", degree)
            if eval_mode:
                result_full[constants.OCR_ROTATION_KEY] = degree
        else:
            # pylint: disable-next=unbalanced-tuple-unpacking
            ocr_readings, ocr_visualization = ocr_warp(
                ocr_input_img, res_zero_point, res_ellipse_params, plotter,
                debug, RANDOM_ROTATIONS, ZERO_POINT_ROTATION, ocr_model=ocr_model)
    elif ZERO_POINT_ROTATION:
        # resize the zero point and ellipse center to original resolution
        ellipse_x = ellipse_params[0] * ocr_input_img.shape[1] / RESOLUTION[1]
        ellipse_y = ellipse_params[1] * ocr_input_img.shape[0] / RESOLUTION[0]
        zero_point_x = zero_point[0] * ocr_input_img.shape[1] / RESOLUTION[1]
        zero_point_y = zero_point[1] * ocr_input_img.shape[0] / RESOLUTION[0]

        ocr_readings, ocr_visualization, degree = ocr_single_rotation(
            ocr_input_img, (zero_point_x, zero_point_y), (ellipse_x, ellipse_y),
            plotter, debug, ocr_model=ocr_model)
        logging.info("Rotate image by %s degrees", degree)
        if eval_mode:
            result_full[constants.OCR_ROTATION_KEY] = degree
    else:
        if debug:
            ocr_readings, ocr_visualization = ocr(ocr_input_img, debug, ocr_model=ocr_model)
        else:
            ocr_readings = ocr(ocr_input_img, debug, ocr_model=ocr_model)

    # resize detected ocr to our resized image.
    for reading in ocr_readings:
        polygon = reading.polygon
        polygon[:, 0] = polygon[:, 0] * RESOLUTION[1] / ocr_input_img.shape[1]
        polygon[:, 1] = polygon[:, 1] * RESOLUTION[0] / ocr_input_img.shape[0]
        reading.set_polygon(polygon)

    if debug and plotter is not None:
        plotter.plot_ocr_visualization(ocr_visualization)
        plotter.plot_ocr(ocr_readings, title='full')

    # find unit from the detected readings.
    unit_readings = []
    for reading in ocr_readings:
        if reading.is_unit():
            unit_readings.append(reading)

    if len(unit_readings) == 0:
        unit = None
        result_full[constants.OCR_UNIT_KEY] = constants.NOT_FOUND
    elif len(unit_readings) == 1:
        unit = unit_readings[0].reading
        box = unit_readings[0].get_bounding_box()
        result_full[constants.OCR_UNIT_KEY] = {
            'x': box[0],
            'y': box[1],
            'width': box[2] - box[0],
            'height': box[3] - box[1],
            'text': unit_readings[0].reading,
            'confidence': float(unit_readings[0].confidence),
        }
    # if multiple detections add a list of these readings.
    elif len(unit_readings) > 1:
        unit = None
        result_full[constants.OCR_UNIT_KEY] = [
            {
                'x': u.get_bounding_box()[0],
                'y': u.get_bounding_box()[1],
                'width': u.get_bounding_box()[2] - u.get_bounding_box()[0],
                'height': u.get_bounding_box()[3] - u.get_bounding_box()[1],
                'text': u.reading,
                'confidence': float(u.confidence),
            } for u in unit_readings
        ]
    else:
        unit = None
        result_full[constants.OCR_UNIT_KEY] = constants.NOT_FOUND

    # get list of ocr readings that are the numbers
    effective_ocr_threshold = ocr_threshold if ocr_threshold is not None else (
        0.3 if str(ocr_model).lower() in ['easyocr', 'easy_ocr', 'rapidocr', 'rapid_ocr', 'rapid'] else OCR_THRESHOLD
    )
    number_labels = []
    for reading in ocr_readings:
        if reading.is_number() and reading.confidence > effective_ocr_threshold:
            # Add heuristics to filter out serial numbers
            if not (abs(reading.number) > 10000 or
                    (abs(reading.number) > 100 and reading.number % 10 != 0)):
                number_labels.append(reading)

    # calculate confidence value for confidence score in final reading
    mean_number_ocr_conf = 0
    for number_label in number_labels:
        mean_number_ocr_conf += number_label.confidence / len(number_labels)
    errors["OCR numbers mean lack of confidence"] = 1 - mean_number_ocr_conf

    # save the ocr results for the full evaluation
    if eval_mode:
        ocr_bbox_list = []
        for number_label in number_labels:
            box = number_label.get_bounding_box()
            ocr_bbox_list.append({
                'x': box[0],
                'y': box[1],
                'width': box[2] - box[0],
                'height': box[3] - box[1],
                'text': number_label.reading,
                'number': number_label.number,
                'confidence': float(number_label.confidence),
            })
        result_full[constants.OCR_NUM_KEY] = ocr_bbox_list

    if debug and plotter is not None:
        plotter.plot_ocr(number_labels, title='numbers')
        plotter.plot_ocr(unit_readings, title='unit')

    timings_ms["ocr"] = (time.perf_counter() - t0) * 1000.0

    if step_callback is not None:
        step_callback("ocr", {
            "ocr_readings": ocr_readings,
            "number_labels": number_labels,
            "unit_readings": unit_readings,
            "unit": unit,
        })

    logging.info("Finish OCR")

    # ------------------Segmentation-------------------------

    if debug:
        print("-------------------")
        print("Segmentation")

    logging.info("Start segmentation")

    t0 = time.perf_counter()
    try:
        needle_mask_x, needle_mask_y = segment_gauge_needle(
            cropped_resized_img, segmentation_model_path, device=resolved_device)
    except AttributeError:
        logging.error("Segmentation failed, no needle found")
        errors[constants.SEGMENTATION_FAILED_KEY] = True
        result.append({constants.READING_KEY: constants.FAILED})
        result_full[constants.NEEDLE_MASK_KEY] = constants.FAILED
        if should_write_disk:
            write_files(result, result_full, errors, run_path, eval_mode)
        raise Exception("Segmentation failed, no needle found")

    if eval_mode:
        result_full[constants.NEEDLE_MASK_KEY] = {
            'x': needle_mask_x.tolist(),
            'y': needle_mask_y.tolist()
        }

    needle_line_coeffs, needle_error = get_fitted_line(needle_mask_x,
                                                       needle_mask_y)
    needle_line_start_x, needle_line_end_x = get_start_end_line(needle_mask_x)
    needle_line_start_y, needle_line_end_y = get_start_end_line(needle_mask_y)

    needle_line_start_x, needle_line_end_x = cut_off_line(
        [needle_line_start_x, needle_line_end_x], needle_line_start_y,
        needle_line_end_y, needle_line_coeffs)

    errors["Needle line residual variance"] = needle_error
    timings_ms["seg"] = (time.perf_counter() - t0) * 1000.0

    if debug and plotter is not None:
        plotter.plot_segmented_line(needle_mask_x, needle_mask_y,
                                    (needle_line_start_x, needle_line_end_x),
                                    needle_line_coeffs)

    if step_callback is not None:
        step_callback("segmentation", {
            "needle_mask_x": needle_mask_x,
            "needle_mask_y": needle_mask_y,
            "needle_line_coeffs": needle_line_coeffs,
            "needle_line_start_x": needle_line_start_x,
            "needle_line_end_x": needle_line_end_x,
            "needle_error": needle_error,
        })

    logging.info("Finish segmentation")

    # ------------------Project OCR Numbers to ellipse-------------------------

    if debug:
        print("-------------------")
        print("Projection")

    logging.info("Do projection on ellipse")

    t0 = time.perf_counter()
    if len(number_labels) == 0:
        print("Didn't find any numbers with ocr")
        logging.error("Didn't find any numbers with ocr")
        errors[constants.OCR_NONE_DETECTED_KEY] = True
        result.append({constants.READING_KEY: constants.FAILED})
        if should_write_disk:
            write_files(result, result_full, errors, run_path, eval_mode)
        raise Exception("OCR failed, no numbers found")
    if len(number_labels) == 1:
        logging.warning("Only found 1 number with ocr")
        errors[constants.OCR_ONLY_ONE_DETECTED_KEY] = True
        result.append({constants.READING_KEY: constants.FAILED})
        if should_write_disk:
            write_files(result, result_full, errors, run_path, eval_mode)
        raise Exception("OCR failed, only 1 number found")

    for number in number_labels:
        theta = get_polar_angle(number.center, ellipse_params)
        number.set_theta(theta)

    if debug and plotter is not None:
        plotter.plot_project_points_ellipse(number_labels, ellipse_params)

    # ------------------Project Needle to ellipse-------------------------

    point_needle_ellipse = get_line_ellipse_point(
        needle_line_coeffs, (needle_line_start_x, needle_line_end_x),
        ellipse_params)

    if point_needle_ellipse.shape[0] == 0:
        logging.error("Needle line and ellipse do not intersect!")
        errors[constants.OCR_NONE_DETECTED_KEY] = True
        result.append({constants.READING_KEY: constants.FAILED})
        if should_write_disk:
            write_files(result, result_full, errors, run_path, eval_mode)
        raise Exception("Needle line and ellipse do not intersect")

    if debug and plotter is not None:
        plotter.plot_ellipse(point_needle_ellipse.reshape(1, 2),
                             ellipse_params, 'needle_point')

    # ------------------Fit line to angles and get reading of needle-------------------------

    # Find angle of needle ellipse point
    needle_angle = get_polar_angle(point_needle_ellipse, ellipse_params)

    angle_converter = AngleConverter(theta_zero)

    angle_number_list = []
    for number in number_labels:
        angle_number_list.append(
            (angle_converter.convert_angle(number.theta), number.number))

    angle_number_arr = np.array(angle_number_list)

    if RANSAC:
        reading_line_coeff, inlier_mask, outlier_mask = line_fit_ransac(
            angle_number_arr[:, 0], angle_number_arr[:, 1])
    else:
        reading_line_coeff = line_fit(angle_number_arr[:, 0],
                                      angle_number_arr[:, 1])

    reading_line = np.poly1d(reading_line_coeff)
    reading_line_res = np.sum(
        abs(
            np.polyval(reading_line_coeff, angle_number_arr[:, 0]) -
            angle_number_arr[:, 0]))
    reading_line_mean_err = reading_line_res / len(angle_number_arr)
    errors["Mean residual on fitted angle line"] = reading_line_mean_err

    needle_angle_conv = angle_converter.convert_angle(needle_angle)

    reading = reading_line(needle_angle_conv)
    timings_ms["fit"] = (time.perf_counter() - t0) * 1000.0
    timings_ms["total"] = (time.perf_counter() - t_pipeline_start) * 1000.0

    result.append({
        constants.READING_KEY: reading,
        constants.MEASURE_UNIT_KEY: unit
    })

    if debug and plotter is not None:
        if RANSAC:
            plotter.plot_linear_fit_ransac(angle_number_arr,
                                           (needle_angle_conv, reading),
                                           reading_line, inlier_mask,
                                           outlier_mask)
        else:
            plotter.plot_linear_fit(angle_number_arr,
                                    (needle_angle_conv, reading), reading_line)

        print(f"Final reading is: {reading} {unit}")
        plotter.plot_final_reading_ellipse([], point_needle_ellipse,
                                           round(reading, 1), ellipse_params)

    if step_callback is not None:
        step_callback("final", {
            "reading": reading,
            "unit": unit,
            "point_needle_ellipse": point_needle_ellipse,
            "needle_angle": needle_angle,
            "number_labels": number_labels,
            "ellipse_params": ellipse_params,
            "inlier_mask": inlier_mask if RANSAC else None,
            "outlier_mask": outlier_mask if RANSAC else None,
        })

    # ------------------Write result to file-------------------------
    if should_write_disk:
        write_files(result, result_full, errors, run_path, eval_mode)

    if debug and plotter is not None:
        import matplotlib.pyplot as plt
        plt.close('all')

    return {"value": reading, "unit": unit, "timings_ms": timings_ms}


def write_files(result, result_full, errors, run_path, eval_mode):
    result_path = os.path.join(run_path, constants.RESULT_FILE_NAME)
    write_json_file(result_path, result)

    error_path = os.path.join(run_path, constants.ERROR_FILE_NAME)
    write_json_file(error_path, errors)

    if eval_mode:
        result_full_path = os.path.join(run_path,
                                        constants.RESULT_FULL_FILE_NAME)
        write_json_file(result_full_path, result_full)


def _json_default_converter(o):
    if isinstance(o, (np.floating, np.float32, np.float64)):
        return float(o)
    if isinstance(o, (np.integer, np.int32, np.int64)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json_file(filename, dictionary):
    file_json = json.dumps(dictionary, indent=4, default=_json_default_converter)
    with open(filename, "w") as outfile:
        outfile.write(file_json)


def main():
    args = read_args()

    input_path = args.input
    detection_model = args.detection_model
    key_point_model = args.key_point_model
    segmentation_model = args.segmentation_model
    base_path = args.base_path

    time_str = time.strftime("%Y%m%d%H%M%S")
    base_path = os.path.join(base_path, RUN_PATH + '_' + time_str)
    os.makedirs(base_path)

    args_dict = vars(args)
    file_path = os.path.join(base_path, "arguments.json")
    write_json_file(file_path, args_dict)

    log_path = os.path.join(base_path, "run.log")

    logging.basicConfig(filename=log_path,
                        filemode='w',
                        format='%(name)s - %(levelname)s - %(message)s',
                        level=logging.INFO)

    ocr_model = args.ocr_model
    ocr_threshold = args.ocr_threshold

    if os.path.isfile(input_path):
        image_name = os.path.basename(input_path)
        run_path = os.path.join(base_path, image_name)
        process_image(input_path,
                      detection_model,
                      key_point_model,
                      segmentation_model,
                      run_path,
                      debug=args.debug,
                      eval_mode=args.eval,
                      ocr_model=ocr_model,
                      ocr_threshold=ocr_threshold)
    elif os.path.isdir(input_path):
        for image_name in os.listdir(input_path):
            img_path = os.path.join(input_path, image_name)
            run_path = os.path.join(base_path, image_name)
            try:
                process_image(img_path,
                              detection_model,
                              key_point_model,
                              segmentation_model,
                              run_path,
                              debug=args.debug,
                              eval_mode=args.eval,
                              ocr_model=ocr_model,
                              ocr_threshold=ocr_threshold)

            # pylint: disable=broad-except
            # For now want to catch general exceptions and still continue with the other images.
            except Exception as err:
                err_msg = f"Unexpected {err=}, {type(err)=}"
                print(err_msg)
                logging.error(err_msg)

    else:
        print("Error: input file or directory does not exist.")
        logging.error("input file or directory does not exist.")


def read_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help=
        "Path to input image. If a directory then it will pass all images of directory"
    )
    parser.add_argument('--detection_model',
                        type=str,
                        required=False,
                        default="models/gauge_detection_model.pt",
                        help="Path to detection model")
    parser.add_argument('--key_point_model',
                        type=str,
                        required=False,
                        default="models/key_point_model.pt",
                        help="Path to key point model")
    parser.add_argument('--segmentation_model',
                        type=str,
                        required=False,
                        default="models/segmentation_model.pt",
                        help="Path to segmentation model")
    parser.add_argument('--base_path',
                        type=str,
                        required=True,
                        help="Path where run folder is stored")
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument(
        '--ocr_model',
        type=str,
        required=False,
        default='mmocr',
        choices=['mmocr', 'easyocr', 'EasyOCR', 'MMOCR', 'rapidocr', 'RapidOCR'],
        help="OCR model to use: 'mmocr', 'easyocr', or 'rapidocr' (default: 'mmocr')"
    )
    parser.add_argument(
        '--ocr_threshold',
        type=float,
        required=False,
        default=None,
        help="Confidence threshold for OCR numbers filtering"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
