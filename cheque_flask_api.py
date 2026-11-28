#!/usr/bin/env python3
"""
CHEQUE SIGNATURE REST API  (Flask, 3 POST endpoints, JSON in / JSON out)

    POST /extract-signature   find and crop the signature on a cheque page
    POST /verify-signature    compare a cropped signature with 1-3 reference signatures
    POST /extract-verify      both in one call (cheque page in, decision + coordinates out)
    GET  /health              service and model status

The pipeline script (cheque_signature_pipeline_offline.py) is imported, not changed.
Paths come from config.json (same folder): "gemma_model_path" and "dino_checkpoint_path".

PAGES  (the caller sends page_no = the image / TIFF frame number, see below)

REQUEST (all endpoints)  Content-Type: application/json, images as base64 strings
    /extract-signature : {"image_name", "image_base64", "page_no", "ref_image_base64" (optional),
                          "coordinates" (optional)}
    /verify-signature  : {"image_name", "image_base64" (cropped), "ref_images_base64": [1-3 items]}
    /extract-verify    : {"image_name", "image_base64", "page_no", "ref_images_base64": [1-3 items],
                          "coordinates" (optional)}

CUSTOM SEARCH AREA  ("coordinates", optional, /extract-signature and /extract-verify only)
    {"left": 0.55, "top": 0.45, "right": 1.0, "bottom": 0.90}
    Fractions of the page (0 = left/top edge, 1 = right/bottom edge). All four keys are required,
    numeric (no booleans, NaN or infinity), 0 <= value <= 1, left < right and top < bottom.
    Given   -> only this area is searched and the fixed-area fallback crop is switched off.
    Omitted -> the pipeline's PROFILE_PLAIN / PROFILE_REFERENCE is used exactly as before.
    The global profiles are never modified: a deep copy is made per request.

PAGE NUMBER = IMAGE / TIFF FRAME NUMBER  ("page_no", 1-based, any whole number >= 1)
    page_no n reads frame n of a multipage TIFF. Nothing is skipped: every page_no is processed,
    and no page is assumed to be front/back/colour/greyscale. There is no separate frame field.
    Single image (PNG, JPEG, BMP, single-page TIFF): the image is used whatever page_no is, as before.
    Multipage TIFF: page_no must be 1..number_of_frames, otherwise 400 PAGE_OUT_OF_RANGE.
Reference images and the cropped image of /verify-signature keep the old behaviour (first frame).

RESPONSE  (JSON, only these fields)
    /extract-signature : {"image_name", "signatures": [ {"coordinates": {"x1","y1","x2","y2"},
                          "coordinates_normalized_yxyx_0_1000": [y1,x1,y2,x2],
                          "image_base64": "<cropped signature as a BMP file, base64>"} ]}
    /verify-signature  : {"image_name", "matching", "confidence_percent"}
    /extract-verify    : {"image_name", "matching", "confidence_percent", "coordinates"}

    matching = true (GENUINE) | false (FORGED) | null (nothing to verify: back page or no signature)
    confidence_percent is a distance margin from the threshold stored in best.pt. It is NOT a probability.
    "signatures": [] means no signature was found (or page 2).
    A real failure is never hidden in a normal answer. It is an error with an HTTP status:
        {"error": {"code": "...", "message": "..."}}    e.g. EXTRACTION_FAILED, VERIFICATION_FAILED
    Crops are always BMP.

RUN   python cheque_flask_api.py      (uses waitress if installed, else Flask's own server)
      Keep ONE worker process: the models are loaded once and are not shared between processes.
"""

import base64
import builtins
import copy
import hmac
import importlib
import io
import json
import logging
import math
import re
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from flask import Flask, g, jsonify, request
from PIL import Image, ImageOps, ImageSequence


def _import_core():
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    for name in ("cheque_signature_pipeline_offline", "cheque_signature_pipeline"):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
    raise RuntimeError("The pipeline script was not found next to cheque_flask_api.py.")


core = _import_core()
log = logging.getLogger("cheque_api")

NO_JSON_NOTE = "verifier gave no JSON"
CROP_FORMAT = "bmp"             # cropped signatures are always returned as BMP
COORD_KEYS = ("left", "top", "right", "bottom")
_WIDE_GREY_MODES = ("I;16", "I;16L", "I;16B", "I;16N", "I")

API_DEFAULTS = {
    "host": "0.0.0.0",
    "port": 8000,
    "api_key": "",                 # empty = no authentication
    "preload_models": True,
    "dino_device": "same",         # same | cpu
    "max_request_mb": 40,          # whole JSON body
    "max_pending_requests": 10,    # running + waiting, then HTTP 429
}


# ============================================================
# SETTINGS + MODELS
# ============================================================

def load_settings():
    path = Path(core.APP_CONFIG_PATH)
    data = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Cannot read {path}: {exc}")
        if not isinstance(data, dict):
            raise RuntimeError(f"{path} must contain one JSON object.")

    api = dict(API_DEFAULTS)
    user_api = data.get("api") or {}
    if not isinstance(user_api, dict):
        raise RuntimeError("config.json: 'api' must be an object.")
    api.update({k: v for k, v in user_api.items() if k in API_DEFAULTS})

    if api["dino_device"] not in ("same", "cpu"):
        raise RuntimeError("config.json -> api: dino_device must be 'same' or 'cpu'.")
    if not (1 <= int(api["port"]) <= 65535):
        raise RuntimeError("config.json -> api: port must be 1-65535.")

    return api


class ModelError(Exception):
    """A model cannot be loaded or used (HTTP 503)."""


@contextmanager
def no_prompts():
    original = builtins.input

    def _blocked(*_a, **_k):
        raise ModelError("The pipeline script asked a keyboard question "
                         "(for example the backbone is missing in best.pt).")

    builtins.input = _blocked
    try:
        yield
    finally:
        builtins.input = original


class ModelStore:
    def __init__(self, api):
        self.api = api
        self.device = None
        self.processor = None
        self.gemma = None
        self.verifier = None
        self._load_lock = threading.RLock()

    def _device(self):
        if self.device is None:
            try:
                self.device = core.detect_device()
            except (SystemExit, Exception) as exc:
                raise ModelError(f"Device setup failed: {exc}")
        return self.device

    def get_gemma(self):
        with self._load_lock:
            if self.gemma is None:
                device = self._device()
                value = core.GEMMA_MODEL_PATH
                if not value:
                    raise ModelError("config.json: 'gemma_model_path' is not set.")
                path = core.clean_path(str(value))
                if not path.is_absolute():
                    path = Path(core.SCRIPT_DIR) / path
                if not path.is_dir():
                    raise ModelError(f"Gemma model folder not found: {path}")
                try:
                    with no_prompts():
                        self.processor, self.gemma = core.load_gemma(path, device)
                except ModelError:
                    raise
                except (SystemExit, Exception) as exc:
                    raise ModelError(f"Gemma could not be loaded: {exc}")
                log.info("Gemma loaded.")
            return self.processor, self.gemma

    def get_verifier(self):
        with self._load_lock:
            if self.verifier is None:
                device = self._device()
                ckpt = core.DINO_CHECKPOINT_PATH
                if ckpt is None:
                    raise ModelError("config.json: 'dino_checkpoint_path' is not set.")
                if not Path(ckpt).is_file():
                    raise ModelError(f"DINOv3 checkpoint not found: {ckpt}")
                dino_device = core.torch.device("cpu") if self.api["dino_device"] == "cpu" else device
                try:
                    with no_prompts():
                        token = (core.hf_login()
                                 if core.DINOV3_CONFIG_SOURCE == "huggingface" else None)
                        self.verifier = core.Verifier(str(ckpt), dino_device, token)
                except ModelError:
                    raise
                except (SystemExit, Exception) as exc:
                    raise ModelError(f"DINOv3 could not be loaded: {exc}")
                log.info("DINOv3 loaded.")
            return self.verifier


# ============================================================
# REQUEST HELPERS
# ============================================================

class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _frame_to_rgb(im):
    """One image / one TIFF frame -> EXIF orientation applied -> 8-bit RGB."""
    im = ImageOps.exif_transpose(im)
    if im.mode in _WIDE_GREY_MODES:
        # 16-bit greyscale: Pillow's convert("RGB") would clip everything above 255 to white.
        arr = np.asarray(im).astype(np.float32)
        if arr.size and arr.max() > 255:
            arr = arr / 256.0
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    return im.convert("RGB")


def b64_to_image(value, field, frame=None):
    """
    base64 string (a data:image/...;base64, prefix is allowed) -> ONE RGB PIL image.

    frame : 1-based frame of a multipage TIFF (the request's page_no), or None = first frame.
            Single images (PNG, JPEG, BMP, single-page TIFF) ignore it. A frame beyond the end of
            a multipage TIFF is rejected (PAGE_OUT_OF_RANGE), never replaced by another frame.
    References and the cropped image of /verify-signature pass no frame (first frame, as before).
    """
    if not isinstance(value, str) or not value.strip():
        raise ApiError(400, "MISSING_IMAGE", f"'{field}' must be a non-empty base64 string.")

    text = value.strip()
    if text.startswith("data:"):
        text = text.split(",", 1)[-1]
    text = re.sub(r"\s+", "", text)

    try:
        raw = base64.b64decode(text, validate=True)
    except Exception:
        raise ApiError(400, "BAD_BASE64", f"'{field}' is not valid base64.")

    try:
        with Image.open(io.BytesIO(raw)) as im:
            n_frames = int(getattr(im, "n_frames", 1) or 1) if im.format == "TIFF" else 1

            index = 0
            if frame is not None and n_frames > 1:
                if frame > n_frames:
                    raise ApiError(
                        400, "PAGE_OUT_OF_RANGE",
                        f"'page_no' is {frame} but the TIFF in '{field}' has {n_frames} "
                        f"frame{'s' if n_frames != 1 else ''} (valid: 1-{n_frames}).")
                index = frame - 1

            page_im = ImageSequence.Iterator(im)[index] if n_frames > 1 else im
            return _frame_to_rgb(page_im)
    except ApiError:
        raise
    except Exception:
        raise ApiError(400, "BAD_IMAGE", f"'{field}' is not a readable image.")


def image_to_b64(im, fmt):
    buf = io.BytesIO()
    im.save(buf, format=fmt.upper())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def get_json():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ApiError(400, "BAD_JSON", "The body must be a JSON object "
                                        "(Content-Type: application/json).")
    return body


def get_name(body):
    name = body.get("image_name")
    if not isinstance(name, str) or not name.strip():
        raise ApiError(400, "MISSING_NAME", "'image_name' is required (text).")
    return name.strip()


def get_page(body):
    """page_no = image / TIFF frame number, a whole number >= 1."""
    page = body.get("page_no")
    if isinstance(page, str) and page.strip().isdigit():
        page = int(page.strip())
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ApiError(400, "BAD_PAGE", "'page_no' must be a whole number >= 1 "
                                        "(the image / TIFF frame number, 1 = first).")
    return page


def get_coordinates(body):
    """
    Optional custom search area -> (left, top, right, bottom) as floats, or None when not sent.
    Strict: all four keys, real numbers only (no bool / NaN / inf), 0..1, left<right, top<bottom.
    """
    coords = body.get("coordinates")
    if coords is None:
        return None

    if not isinstance(coords, dict):
        raise ApiError(400, "BAD_COORDINATES",
                       "'coordinates' must be an object with left, top, right and bottom.")

    missing = [k for k in COORD_KEYS if k not in coords]
    if missing:
        raise ApiError(400, "BAD_COORDINATES",
                       f"'coordinates' is missing: {', '.join(missing)}. "
                       "All of left, top, right and bottom are required.")

    values = {}
    for key in COORD_KEYS:
        v = coords[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ApiError(400, "BAD_COORDINATES",
                           f"coordinates.{key} must be a number between 0 and 1.")
        try:
            v = float(v)
        except OverflowError:
            raise ApiError(400, "BAD_COORDINATES", f"coordinates.{key} is out of range.")
        if not math.isfinite(v):
            raise ApiError(400, "BAD_COORDINATES",
                           f"coordinates.{key} must be a finite number (NaN and infinity are not allowed).")
        if not 0.0 <= v <= 1.0:
            raise ApiError(400, "BAD_COORDINATES",
                           f"coordinates.{key} is {v}; it must be between 0 and 1.")
        values[key] = v

    if values["left"] >= values["right"]:
        raise ApiError(400, "BAD_COORDINATES",
                       f"coordinates.left ({values['left']}) must be smaller than "
                       f"coordinates.right ({values['right']}).")
    if values["top"] >= values["bottom"]:
        raise ApiError(400, "BAD_COORDINATES",
                       f"coordinates.top ({values['top']}) must be smaller than "
                       f"coordinates.bottom ({values['bottom']}).")

    return tuple(values[k] for k in COORD_KEYS)


def get_refs(body, field="ref_images_base64", minimum=1, maximum=3):
    refs = body.get(field)
    if refs is None:
        refs = []
    if not isinstance(refs, list):
        raise ApiError(400, "BAD_REFERENCES", f"'{field}' must be a list of base64 strings.")
    if len(refs) < minimum:
        raise ApiError(400, "NO_REFERENCE", f"'{field}' needs at least {minimum} image.")
    if len(refs) > maximum:
        raise ApiError(400, "TOO_MANY_REFERENCES", f"'{field}' allows at most {maximum} images.")
    return [b64_to_image(r, f"{field}[{i}]") for i, r in enumerate(refs)]


# ============================================================
# EXTRACTION AND VERIFICATION
# ============================================================

def build_profile(with_ref, coordinates=None):
    """
    Profile handed to core.extract_signatures().
    No coordinates -> the pipeline's own profile, exactly as before.
    Coordinates    -> a DEEP COPY with areas = [the custom area] and fallback_crop = False.
                      Every other setting is kept and the global dictionaries are never touched.
    """
    base = core.PROFILE_REFERENCE if with_ref else core.PROFILE_PLAIN
    if coordinates is None:
        return base

    prof = copy.deepcopy(base)
    prof["areas"] = [tuple(coordinates)]          # (left, top, right, bottom), fractions
    prof["fallback_crop"] = False
    return prof


def run_extraction(models, original, ref_image, with_crops=True, coordinates=None):
    """
    Returns (signatures, crops, reason, failed).
    signatures: list of {"coordinates", "coordinates_normalized_yxyx_0_1000" and, if with_crops,
    "image_base64" (BMP)}. crops: PIL crops (valid detections only).
    coordinates: optional (left, top, right, bottom) fractions = custom search area.
    """
    processor, model = models.get_gemma()
    with_ref = ref_image is not None
    prof = build_profile(with_ref, coordinates)
    oom = getattr(core.torch.cuda, "OutOfMemoryError", MemoryError)

    try:
        final, info = core.extract_signatures(processor, model, original,
                                              ref_image if with_ref else None, prof)
    except oom:
        core.cleanup()
        return [], [], "CUDA out of memory", True
    except Exception as exc:
        core.cleanup()
        return [], [], f"{type(exc).__name__}: {exc}", True

    failed = bool(info.get("error"))
    valid = [s for s in final if not s.get("fallback")]
    signatures, crops = [], []

    for s in valid:
        x1, y1, x2, y2 = [int(v) for v in s["box_px"]]
        crop = original.crop((x1, y1, x2, y2))
        crops.append(crop)

        entry = {
            "coordinates": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "coordinates_normalized_yxyx_0_1000": [float(v) for v in s["box_norm"]],
        }
        if with_crops:
            entry["image_base64"] = image_to_b64(crop, CROP_FORMAT)
        signatures.append(entry)

    reason = "" if valid else (info.get("reason") or info.get("error")
                               or ("detection failed" if failed else "no signature found"))
    return signatures, crops, reason, failed and not valid


def run_verification(ver, crops, refs):
    """The closest crop to the references decides (same rule as the pipeline script)."""
    thr = float(ver.threshold)
    out = {"matching": None, "decision": "", "distance": None, "threshold": round(thr, 5),
           "confidence_percent": None, "confidence_level": "n/a", "needs_review": False,
           "best_signature_index": None, "refs_used": 0}

    if not crops:
        out["decision"] = "NO_SIGNATURE"
        return out

    refs = refs[:core.N_REF]
    try:
        emb = ver.embed([r.convert("L") for r in refs] + [c.convert("L") for c in crops])
        emb = emb.detach().cpu().numpy().astype(np.float32)
    except Exception as exc:
        core.cleanup()
        out["decision"] = "VERIFICATION_ERROR"
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out

    ref_emb, q_emb = emb[:len(refs)], emb[len(refs):]
    best = None
    for qi, q in enumerate(q_emb):
        d_all = np.sqrt(((q[None, :] - ref_emb) ** 2).sum(axis=1))
        d = float(d_all.mean() if core.REF_AGG == "mean" else d_all.min())
        if best is None or d < best[0]:
            best = (d, qi)

    d, qi = best
    pct, level = core.confidence_of(d, thr)
    genuine = d <= thr
    out.update(matching=genuine, decision="GENUINE" if genuine else "FORGED",
               distance=round(d, 5), confidence_percent=pct, confidence_level=level,
               needs_review=(level == "Low"), best_signature_index=qi + 1,
               refs_used=len(refs))
    return out


# ============================================================
# APP
# ============================================================

app = Flask(__name__)
API = dict(API_DEFAULTS)
MODELS = None
WORK_LOCK = threading.Lock()          # one model job at a time (GPU safety)
PENDING = 0
PENDING_LOCK = threading.Lock()


@app.before_request
def before():
    g.request_id = uuid.uuid4().hex[:12]
    g.api = API

    if request.endpoint in ("health", "index"):
        return None

    key = API["api_key"]
    if key:
        supplied = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(supplied.encode("utf-8"), key.encode("utf-8")):
            raise ApiError(401, "UNAUTHORIZED", "Invalid or missing API key (header X-API-Key).")
    return None


@app.after_request
def after(response):
    response.headers["X-Request-ID"] = getattr(g, "request_id", "-")
    return response


@app.errorhandler(ApiError)
def handle_api_error(exc):
    return jsonify({"error": {"code": exc.code, "message": exc.message}}), exc.status


@app.errorhandler(ModelError)
def handle_model_error(exc):
    return jsonify({"error": {"code": "MODEL_ERROR", "message": str(exc)}}), 503


@app.errorhandler(413)
def handle_too_large(_exc):
    return jsonify({"error": {"code": "PAYLOAD_TOO_LARGE",
                              "message": f"The request is larger than {API['max_request_mb']} MB."}}), 413


@app.errorhandler(404)
def handle_404(_exc):
    return jsonify({"error": {"code": "NOT_FOUND", "message": "Unknown endpoint."}}), 404


@app.errorhandler(405)
def handle_405(_exc):
    return jsonify({"error": {"code": "METHOD_NOT_ALLOWED", "message": "Use POST."}}), 405


@app.errorhandler(Exception)
def handle_unexpected(exc):
    log.error("Unexpected error (request %s):\n%s", getattr(g, "request_id", "-"),
              traceback.format_exc())
    return jsonify({"error": {"code": "INTERNAL_ERROR",
                              "message": "Internal error (see the server log)."}}), 500


@contextmanager
def model_slot():
    """Queue the request: one model job at a time, and a limit on how many may wait."""
    global PENDING
    with PENDING_LOCK:
        if PENDING >= API["max_pending_requests"]:
            raise ApiError(429, "BUSY", "The service is busy. Try again later.")
        PENDING += 1
    try:
        with WORK_LOCK:
            yield
    finally:
        with PENDING_LOCK:
            PENDING = max(0, PENDING - 1)


def shrink_ref(image):
    return core.shrink(image, core.REFERENCE_MAX_DIM)


# ---------------------------- endpoints ----------------------------

@app.get("/")
def index():
    return jsonify({
        "service": "Cheque Signature API",
        "status": "running",
        "health": "GET /health",
        "endpoints": {
            "POST /extract-signature": "find and crop the signature on a cheque page",
            "POST /verify-signature": "compare a cropped signature with 1-3 references",
            "POST /extract-verify": "extract and verify in one call",
        },
        "note": "The POST endpoints cannot be opened in a browser. Use Postman, curl or code.",
    })


@app.get("/health")
def health():
    m = MODELS
    return jsonify({
        "status": "ok",
        "device": str(m.device) if m and m.device is not None else None,
        "gemma_loaded": bool(m and m.gemma is not None),
        "dino_loaded": bool(m and m.verifier is not None),
        "threshold": round(float(m.verifier.threshold), 5) if m and m.verifier is not None else None,
        "pending_requests": PENDING,
    })


@app.post("/extract-signature")
def extract_signature():
    body = get_json()
    name, page = get_name(body), get_page(body)
    coordinates = get_coordinates(body)
    original = b64_to_image(body.get("image_base64"), "image_base64",
                            frame=page)


    ref_image = None
    if body.get("ref_image_base64"):
        ref_image = shrink_ref(b64_to_image(body["ref_image_base64"], "ref_image_base64"))

    with model_slot():
        signatures, _crops, reason, failed = run_extraction(
            MODELS, original, ref_image, coordinates=coordinates)
    core.cleanup()

    if failed:
        raise ApiError(500, "EXTRACTION_FAILED", reason)

    return jsonify({"image_name": name, "signatures": signatures})


@app.post("/verify-signature")
def verify_signature():
    body = get_json()
    name = get_name(body)
    crop = b64_to_image(body.get("image_base64"), "image_base64")
    refs = get_refs(body)

    with model_slot():
        ver = MODELS.get_verifier()
        out = run_verification(ver, [crop], refs)
    core.cleanup()

    if out["matching"] is None:
        raise ApiError(500, "VERIFICATION_FAILED",
                       out.get("error") or "The signature could not be verified.")

    return jsonify({"image_name": name, "matching": out["matching"],
                    "confidence_percent": out["confidence_percent"]})


@app.post("/extract-verify")
def extract_verify():
    body = get_json()
    name, page = get_name(body), get_page(body)
    coordinates = get_coordinates(body)
    original = b64_to_image(body.get("image_base64"), "image_base64",
                            frame=page)
    refs = get_refs(body)

    nothing = {"image_name": name, "matching": None, "confidence_percent": None,
               "coordinates": None}


    gemma_ref = shrink_ref(refs[0]) if body.get("gemma_reference") is True else None

    with model_slot():
        ver = MODELS.get_verifier()
        signatures, crops, reason, failed = run_extraction(
            MODELS, original, gemma_ref, with_crops=False, coordinates=coordinates)
        out = run_verification(ver, crops, refs) if crops else None
    core.cleanup()

    if out is None:
        if failed:
            raise ApiError(500, "EXTRACTION_FAILED", reason)
        return jsonify(nothing)                 # no signature found: nothing to verify

    if out["matching"] is None:
        raise ApiError(500, "VERIFICATION_FAILED",
                       out.get("error") or "The signature could not be verified.")

    best = signatures[out["best_signature_index"] - 1]
    return jsonify({"image_name": name, "matching": out["matching"],
                    "confidence_percent": out["confidence_percent"],
                    "coordinates": best["coordinates"]})


# ============================================================
# START
# ============================================================

def setup():
    global API, MODELS
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    API = load_settings()
    try:
        core.load_app_config()
    except SystemExit as exc:
        raise RuntimeError(str(exc))

    app.config["MAX_CONTENT_LENGTH"] = int(API["max_request_mb"] * 1024 * 1024)
    MODELS = ModelStore(API)

    if API["preload_models"]:
        MODELS.get_gemma()
        MODELS.get_verifier()
        log.info("Models are loaded. The service is ready.")


def main():
    try:
        setup()
    except (RuntimeError, ModelError) as exc:
        print(f"[ERROR] {exc}")
        return 2

    if API["host"] not in ("127.0.0.1", "localhost") and not API["api_key"]:
        log.warning("No api_key is set and the service listens on %s.", API["host"])

    try:
        from waitress import serve
        log.info("Serving with waitress on %s:%s", API["host"], API["port"])
        serve(app, host=API["host"], port=API["port"], threads=8)
    except ImportError:
        log.warning("waitress is not installed: using Flask's built-in server "
                    "(pip install waitress for production).")
        app.run(host=API["host"], port=API["port"], threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
