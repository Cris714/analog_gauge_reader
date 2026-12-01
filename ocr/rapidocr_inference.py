import os
import sys
import numpy as np
import cv2

# Append path of parent directory to system to import all modules correctly
parent_dir = os.path.abspath(os.path.join(__file__, os.pardir, os.pardir))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from ocr.ocr_reading import OCRReading, UNIT_LIST

_RAPIDOCR_ENGINE = None
_RAPIDOCR_DEVICE = "cpu"
_RAPIDOCR_META = {}


class _AllowlistCTCDecoderWrapper:
    """Enmascara logits/probabilidades CTC de RapidOCR para emitir solo simbolos permitidos."""

    def __init__(self, orig_postprocess, allowlist):
        self._orig = orig_postprocess
        self.allowlist = str(allowlist)
        character = getattr(orig_postprocess, "character", None)
        self._keep_mask = None
        self.kept_count = 0
        self.vocab_size = 0

        if character is not None and len(character) > 1:
            allowed_set = set(self.allowlist)
            mask = np.zeros(len(character), dtype=bool)
            mask[0] = True  # Indice 0 es siempre el token 'blank' de CTC
            for idx in range(1, len(character)):
                if character[idx] in allowed_set:
                    mask[idx] = True
            self._keep_mask = mask
            self.kept_count = int(mask.sum()) - 1  # sin contar blank
            self.vocab_size = len(character)

    def __getattr__(self, name):
        return getattr(self._orig, name)

    def __call__(self, preds, *args, **kwargs):
        if (self._keep_mask is not None
                and isinstance(preds, np.ndarray)
                and preds.ndim == 3
                and preds.shape[-1] == self.vocab_size):
            masked = preds.copy()
            fill_val = 0.0 if float(np.min(preds)) >= 0.0 else -1e9
            masked[..., ~self._keep_mask] = fill_val
            return self._orig(masked, *args, **kwargs)
        return self._orig(preds, *args, **kwargs)


def _apply_allowlist(engine, allowlist):
    """Instala el wrapper de allowlist sobre engine.text_rec.postprocess_op."""
    if not allowlist:
        return None
    text_rec = getattr(engine, "text_rec", None)
    post_op = getattr(text_rec, "postprocess_op", None) if text_rec is not None else None
    if post_op is None:
        return None
    orig = getattr(post_op, "_orig", post_op)
    wrapper = _AllowlistCTCDecoderWrapper(orig, allowlist)
    if wrapper._keep_mask is None:
        return None
    text_rec.postprocess_op = wrapper
    return f"{wrapper.kept_count}/{wrapper.vocab_size}"


def _ort_has_cuda():
    try:
        import onnxruntime as ort
        return 'CUDAExecutionProvider' in ort.get_available_providers()
    except Exception:
        return False


def _create_rapidocr_instance(use_cuda, text_score=None, box_thresh=None):
    from rapidocr_onnxruntime import RapidOCR

    kwargs = {}
    if use_cuda:
        kwargs["det_use_cuda"] = True
        kwargs["cls_use_cuda"] = True
        kwargs["rec_use_cuda"] = True
    if text_score is not None:
        kwargs["text_score"] = float(text_score)
    if box_thresh is not None:
        kwargs["box_thresh"] = float(box_thresh)

    try:
        engine = RapidOCR(**kwargs)
    except TypeError:
        base_kwargs = {k: v for k, v in kwargs.items() if k.endswith("_use_cuda")}
        engine = RapidOCR(**base_kwargs)

    # Forzar los atributos directamente en la instancia por si **kwargs los ignoro
    if text_score is not None and hasattr(engine, "text_score"):
        engine.text_score = float(text_score)
    if box_thresh is not None:
        det_post = getattr(getattr(engine, "text_det", None), "postprocess_op", None)
        if det_post is not None and hasattr(det_post, "box_thresh"):
            det_post.box_thresh = float(box_thresh)
    return engine


def _read_effective_thresholds(engine):
    eff_text_score = getattr(engine, "text_score", None)
    det_post = getattr(getattr(engine, "text_det", None), "postprocess_op", None)
    eff_box_thresh = getattr(det_post, "box_thresh", None) if det_post is not None else None
    return eff_text_score, eff_box_thresh


def get_rapidocr_engine(use_cuda=None,
                        text_score=None,
                        box_thresh=None,
                        allowlist=None,
                        force_reload=False):
    """
    Returns a cached RapidOCR singleton instance.
    If use_cuda is True or None (auto), uses CUDAExecutionProvider when available,
    falling back cleanly to CPU otherwise.
    Supports lowering text_score / box_thresh and applying a virtual CTC allowlist.
    """
    global _RAPIDOCR_ENGINE, _RAPIDOCR_DEVICE, _RAPIDOCR_META
    if _RAPIDOCR_ENGINE is None or force_reload:
        want_cuda = _ort_has_cuda() if use_cuda is None else (bool(use_cuda) and _ort_has_cuda())
        engine = None
        device = "cpu"
        if want_cuda:
            try:
                engine = _create_rapidocr_instance(True, text_score=text_score, box_thresh=box_thresh)
                device = "cuda"
            except Exception as e:
                print(f"RapidOCR CUDA init failed ({e}), falling back to CPU.")
        if engine is None:
            engine = _create_rapidocr_instance(False, text_score=text_score, box_thresh=box_thresh)
            device = "cpu"

        allowlist_info = _apply_allowlist(engine, allowlist)
        eff_text_score, eff_box_thresh = _read_effective_thresholds(engine)
        _RAPIDOCR_ENGINE = engine
        _RAPIDOCR_DEVICE = device
        _RAPIDOCR_META = {
            "device": device,
            "text_score": eff_text_score if eff_text_score is not None else text_score,
            "box_thresh": eff_box_thresh if eff_box_thresh is not None else box_thresh,
            "allowlist": allowlist_info,
        }
    return _RAPIDOCR_ENGINE


def get_rapidocr_device():
    return _RAPIDOCR_DEVICE


def get_rapidocr_meta():
    return dict(_RAPIDOCR_META)


def ocr_rapidocr(img,
                 visualize=True,
                 engine=None,
                 use_cls=True):
    """
    Detect and recognize characters in the image using RapidOCR (PP-OCRv4 ONNX).
    Fast, lightweight, and handles rotated dials using the angle classifier.

    :param img: numpy image (RGB or BGR)
    :param visualize: bool, if True returns (readings, visualization)
    :param engine: optional pre-instantiated RapidOCR engine
    :param use_cls: bool, whether to run angle classification (0/90/180/270 deg)
    :return: readings list or (readings, visualization)
    """
    if engine is None:
        engine = get_rapidocr_engine()

    readings = []
    vis_img = img.copy() if visualize else None

    try:
        call_kwargs = {"use_cls": use_cls}
        if _RAPIDOCR_META.get("text_score") is not None:
            call_kwargs["text_score"] = float(_RAPIDOCR_META["text_score"])
        if _RAPIDOCR_META.get("box_thresh") is not None:
            call_kwargs["box_thresh"] = float(_RAPIDOCR_META["box_thresh"])
        try:
            results, _ = engine(img, **call_kwargs)
        except TypeError:
            results, _ = engine(img, use_cls=use_cls)
    except Exception as e:
        print(f"RapidOCR inference error: {e}")
        results = None

    if not results:
        if visualize:
            return readings, vis_img
        return readings

    for item in results:
        # RapidOCR format: [box, text, score]
        box = item[0]
        text = str(item[1]).strip()
        score = float(item[2])

        polygon = np.array(box, dtype=np.float32)

        reading = OCRReading(polygon, text, score)
        readings.append(reading)

    if visualize:
        for r in readings:
            pts = np.int32(r.polygon).reshape((-1, 1, 2))
            if r.is_unit():
                color = (255, 0, 255)  # Magenta for units
                label = f"Unit: {r.reading} ({r.confidence:.2f})"
            elif r.is_number():
                color = (0, 255, 0)    # Green for numbers
                label = f"{r.number:g} ({r.confidence:.2f})"
            else:
                color = (255, 255, 0)  # Yellow for other text
                label = f"{r.reading} ({r.confidence:.2f})"

            cv2.polylines(vis_img, [pts], isClosed=True, color=color, thickness=2)
            pt_text = (int(r.center[0]), int(r.center[1]))
            cv2.putText(vis_img, label, pt_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(vis_img, label, pt_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        color, 1, cv2.LINE_AA)

        return readings, vis_img

    return readings
