import math
import os
import sys

import numpy as np
import cv2

# Append path of parent directory to system to import all modules correctly
parent_dir = os.path.abspath(os.path.join(__file__, os.pardir, os.pardir))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# pylint: disable=wrong-import-position
from ocr.ocr_reading import OCRReading
try:
    from ocr.easyocr_inference import ocr_easyocr
except (ImportError, ModuleNotFoundError):
    ocr_easyocr = None
from ocr.rapidocr_inference import ocr_rapidocr
from geometry.warp_ellipse import warp_ellipse_to_circle, map_point_original_image,\
      map_point_transformed_image

_MMOCR_MODEL = None


def get_mmocr_inferencer():
    """
    Returns a cached MMOCRInferencer instance.
    """
    global _MMOCR_MODEL
    if _MMOCR_MODEL is None:
        from mmocr.apis import MMOCRInferencer
        _MMOCR_MODEL = MMOCRInferencer(det='DB_r18', rec='ABINet')
    return _MMOCR_MODEL


def ocr(img, visualize=True, ocr_model='mmocr'):
    """
    Detect and recognize characters in the image.
    Supports MMOCR, EasyOCR, or RapidOCR.

    :param img: numpy img to do ocr on
    :param visualize: bool if to return image with visualization in results dict
    :param ocr_model: str, 'mmocr', 'easyocr', or 'rapidocr'
    :return: (readings, visualization) if visualize else readings
    """
    ocr_model_lower = str(ocr_model).lower()
    if ocr_model_lower in ['rapidocr', 'rapid_ocr', 'rapid']:
        return ocr_rapidocr(img, visualize=visualize)
    if ocr_model_lower in ['easyocr', 'easy_ocr']:
        return ocr_easyocr(img, visualize=visualize)

    # Default to MMOCR
    inferencer = get_mmocr_inferencer()
    readings = []
    visualization = img.copy() if visualize else None

    # MMOCR seems to throw error if no text detected
    try:
        results = inferencer(img, return_vis=visualize)

        if visualize and 'visualization' in results and len(results['visualization']) > 0:
            visualization = results['visualization'][0]

        polygons = results['predictions'][0]['det_polygons']

        shapes = []
        for coord_list in polygons:
            shape_array = np.array(coord_list)
            shape_array = shape_array.reshape(-1, 2)
            shapes.append(shape_array)

        scores = results['predictions'][0]['rec_scores']
        texts = results['predictions'][0]['rec_texts']

        assert len(scores) == len(texts) and len(scores) == len(shapes)

        for index, score in enumerate(scores):
            reading = OCRReading(shapes[index], texts[index], score)
            readings.append(reading)

    except (IndexError, KeyError, Exception) as e:
        print(f"MMOCR detection notice: {e}")

    if visualize:
        return readings, visualization

    return readings


def ocr_warp(image, zero_point, ellipse_params, plotter, debug, multiple_rot,
             zero_point_rot, ocr_model='mmocr'):

    x0, y0, ap, bp, phi = ellipse_params

    ellipse_center = [x0, y0]

    # warp the image
    warp_image, transformation_matrix = warp_ellipse_to_circle(
        image, ellipse_center, [ap, bp], phi)

    if debug and plotter is not None:
        plotter.plot_any_image(warp_image, "warped")

    # move ellipse center and zero point to warped image
    warped_ellipse_center = map_point_transformed_image(
        ellipse_center, transformation_matrix)
    warped_zero_point = map_point_transformed_image(zero_point,
                                                    transformation_matrix)

    # run through ocr detection with rotation
    if multiple_rot:
        ocr_readings, ocr_visualization, rot_angle = ocr_rotations(
            warp_image, plotter, debug, ocr_model=ocr_model)
    elif zero_point_rot:
        ocr_readings, ocr_visualization, rot_angle = ocr_single_rotation(
            warp_image, warped_zero_point, warped_ellipse_center, plotter,
            debug, ocr_model=ocr_model)
        # Fallback to unrotated warped image if rotation yielded fewer than 2 numbers
        nums_detected = sum(1 for r in ocr_readings if r.is_number())
        if nums_detected < 2:
            if debug:
                unrot_readings, unrot_visualization = ocr(warp_image, visualize=True, ocr_model=ocr_model)
            else:
                unrot_readings = ocr(warp_image, visualize=False, ocr_model=ocr_model)
                unrot_visualization = None
            unrot_nums = sum(1 for r in unrot_readings if r.is_number())
            if unrot_nums > nums_detected:
                ocr_readings = unrot_readings
                ocr_visualization = unrot_visualization
                rot_angle = 0
    else:
        if debug:
            ocr_readings, ocr_visualization = ocr(warp_image, visualize=True, ocr_model=ocr_model)
        else:
            ocr_readings = ocr(warp_image, visualize=False, ocr_model=ocr_model)
            ocr_visualization = None

    # remap the ocr readings from warped image to original image
    for ocr_reading in ocr_readings:
        polygon = ocr_reading.polygon
        new_polygon = []
        for idx in range(len(polygon)):
            warped_point = polygon[idx, :]
            original_point = map_point_original_image(warped_point,
                                                      transformation_matrix)
            new_polygon.append(original_point.tolist())
        ocr_reading.set_polygon(np.array(new_polygon))

    if zero_point_rot or multiple_rot:
        return ocr_readings, ocr_visualization, rot_angle
    return ocr_readings, ocr_visualization


def ocr_rotations(img, plotter, debug, ocr_model='mmocr'):
    degree_list = [0, 45, 90, 135, 180, 225, 270, 315]

    max_conf = -1
    max_num_of_numericals = -1
    max_unit_detected = False
    best_ocr_readings = []
    best_ocr_visualization = img.copy()
    best_degree = 0
    best_rot_img = img

    # try different rotations.
    for degree in degree_list:
        rot_img = rotate(img, degree)
        ocr_readings, ocr_visualization = ocr(rot_img, visualize=True, ocr_model=ocr_model)
        if debug:
            plotter.plot_ocr_visualization(ocr_visualization, degree)

        number_of_numericals = 0
        cumulative_confidence = 0
        unit_detected = False
        for ocr_reading in ocr_readings:
            # only consider readings with high confidence
            if ocr_reading.confidence > 0.5:
                cumulative_confidence += ocr_reading.confidence
                if ocr_reading.is_number():
                    number_of_numericals += 1
            if ocr_reading.is_unit():
                unit_detected = True

        # pick the rotation with the most numericals recognized.
        # In the case of a tie and pick the one that recognizes the unit.
        # If neither or both do, pick the one with most overall confidence.
        # pylint: disable-next = too-many-boolean-expressions
        if (number_of_numericals > max_num_of_numericals
                or (number_of_numericals == max_num_of_numericals
                    and unit_detected and not max_unit_detected)
                or (number_of_numericals == max_num_of_numericals
                    and max_unit_detected == unit_detected
                    and cumulative_confidence > max_conf)):

            max_unit_detected = unit_detected
            max_num_of_numericals = number_of_numericals
            max_conf = cumulative_confidence
            best_ocr_readings = ocr_readings
            best_ocr_visualization = ocr_visualization
            best_degree = degree
            best_rot_img = rot_img

    # rotate the ocr reading polygons back to the unrotated image. Rotate each point individually
    height, width = best_rot_img.shape[:2]
    for ocr_reading in best_ocr_readings:
        polygon = ocr_reading.polygon
        new_polygon = []
        for idx in range(len(polygon)):
            point = polygon[idx, :]
            x_rot, y_rot = rotate_point(point[0], point[1], width, height,
                                        best_degree)
            new_polygon.append([x_rot, y_rot])
        ocr_reading.set_polygon(np.array(new_polygon))

    return best_ocr_readings, best_ocr_visualization, best_degree


def ocr_single_rotation(img, zero_point, ellipse_center, plotter, debug, ocr_model='mmocr'):
    # rotation
    desired_angle = 90

    zero_x = zero_point[0]
    zero_y = zero_point[1]
    center_x = ellipse_center[0]
    center_y = ellipse_center[1]

    if debug and plotter is not None:
        plotter.plot_point_img(
            img, np.array([[zero_x, zero_y], [center_x, center_y]]),
            "non_rotated_zero_point")

    angle_deg = math.degrees(math.atan2(zero_y - center_y, zero_x - center_x))

    rot_angle = angle_deg - desired_angle
    rot_img = rotate_around_point(img, rot_angle, center_x, center_y)

    rot_zero_x, rot_zero_y = rotate_point_around_center(
        zero_x, zero_y, center_x, center_y, -rot_angle)

    if debug and plotter is not None:
        plotter.plot_point_img(
            rot_img, np.array([[rot_zero_x, rot_zero_y],
                               [center_x, center_y]]), "rotated_zero_point")

    if debug:
        ocr_readings, ocr_visualization = ocr(rot_img, visualize=True, ocr_model=ocr_model)
    else:
        ocr_readings = ocr(rot_img, visualize=False, ocr_model=ocr_model)
        ocr_visualization = None

    # rotate the ocr reading polygons back to the unrotated image. Rotate each point individually
    for ocr_reading in ocr_readings:
        polygon = ocr_reading.polygon
        new_polygon = []
        for idx in range(len(polygon)):
            point = polygon[idx, :]
            x_rot, y_rot = rotate_point_around_center(point[0], point[1],
                                                      center_x, center_y,
                                                      rot_angle)
            new_polygon.append([x_rot, y_rot])
        ocr_reading.set_polygon(np.array(new_polygon))

    return ocr_readings, ocr_visualization, rot_angle


def rotate(image, angle):
    height, width = image.shape[:2]
    return rotate_around_point(image, angle, width / 2, height / 2)


def rotate_around_point(image, angle, x, y):
    img_width = image.shape[1]
    img_height = image.shape[0]
    rotation_matrix = cv2.getRotationMatrix2D((x, y), angle, 1)
    rotated_image = cv2.warpAffine(image, rotation_matrix,
                                   (img_width, img_height))
    return rotated_image


def rotate_point_around_center(x, y, center_x, center_y, rotation_angle):
    # Translate the point
    translated_x = x - center_x
    translated_y = y - center_y

    # Rotate the point
    theta = math.radians(rotation_angle)
    rotated_x = translated_x * math.cos(theta) - translated_y * math.sin(theta)
    rotated_y = translated_x * math.sin(theta) + translated_y * math.cos(theta)

    # Translate the point back
    x_rotated = rotated_x + center_x
    y_rotated = rotated_y + center_y

    return x_rotated, y_rotated


def rotate_point(x, y, image_width, image_height, rotation_angle):
    return rotate_point_around_center(x, y, image_width / 2, image_height / 2,
                                      rotation_angle)
