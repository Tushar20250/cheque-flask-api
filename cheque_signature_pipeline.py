#!/usr/bin/env python3
"""
CHEQUE SIGNATURE PIPELINE  (Gemma 4 12B-it + DINOv3)

Run:  python cheque_signature_pipeline.py

MENU
  1. Extraction                  Gemma 4 finds the signature on the cheque and crops it (BMP).
  2. Verification                DINOv3 (best.pt) says GENUINE or FORGED.
  3. Extraction + Verification   Crop with Gemma, then verify the crops with DINOv3.

EXTRACTION INPUT
  - Image or Folder.
  - "Cheque images only"                  -> no reference is used.
  - "Cheque images with one reference"    -> Gemma also compares every crop with the reference.
        Crops are always saved as *_match_true_N.bmp or *_match_false_N.bmp.

FOLDER MODE (general file names, no prefix is needed)
  - If the folder has one sub-folder per user, each sub-folder is one user.
  - If the images are loose in the folder, the script asks:
        "How many cheque images per user?"   and   "How many reference images per user?"
    Images are sorted in natural order and cut into groups of that size.
    Cheque group 1 is paired with reference group 1, group 2 with group 2, and so on.
    The script prints the first and last pair and asks you to confirm before it starts.
  - Cheques and references are kept in two different folders.

VERIFICATION
  - The threshold is ALWAYS the one saved in best.pt (there is no option to change it).
  - Image mode : 1 query image + up to 3 reference images.
  - Folder mode (two options):
        1. Labelled data: <writer>/genuine, <writer>/forged and an optional <writer>/ref
           (or numbered folders: 12, 12_forg, 12_ref). Without a ref folder the first 3
           genuine images are used as references.
        2. Unlabelled data: a reference folder + a query folder (one sub-folder per writer).

TIME
  - All three modes (Extraction, Verification, Extraction + Verification) measure time.
  - Each stage (model loading, extraction, verification) is timed, and the total compute
    time and the wall-clock time are printed and saved to timing_<mode>.json in the
    output folder. Time spent waiting for typed answers is not counted as compute time.

RESULTS
  - Every verification result has a confidence value (percent and High / Medium / Low).
    It shows how far the distance is from the threshold. It is NOT a probability.
  - Labelled datasets also produce FAR and FRR case images (query signature and nearest
    reference side by side, 200 DPI, at most 200 images of each type).

The Gemma prompts are not changed.
Hugging Face token: paste it into HF_TOKEN below or set the HF_TOKEN environment variable.
It is only needed to download the DINOv3 architecture config.
"""

import contextlib
import csv
import gc
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps


# ============================================================
# CONFIG
# ============================================================

HF_TOKEN = ""                 # paste your Hugging Face token here (or use env HF_TOKEN)

GEMMA_MODEL_PATH = None       # None = ask when the script runs

DEVICE_MODE = "auto"          # auto | cpu | cuda
CPU_THREADS = 4
USE_4BIT = False              # True = Gemma in 4-bit (about 7 GB instead of 27 GB)
CPU_DTYPE = torch.bfloat16

RESUME = True                 # extraction: skip cheques that are already done
SAVE_DEBUG = True

# ---------- Gemma scan: two parameter profiles ----------
# plain = "cheque images only", reference = "cheque images with one reference"
PROFILE_PLAIN = dict(
    areas=[(0.55, 0.45, 1.00, 0.90)],   # (left, top, right, bottom) as a fraction of the cheque
    area_max_dim=1280,
    upscale=False,
    crop_pad=0.03,
    final_pad=6,
    fallback_crop=False,                # nothing found -> the cheque counts as "undetected"
    verify_with_reference=False,
)
PROFILE_REFERENCE = dict(
    areas=[(0.70, 0.50, 1.00, 0.86)],
    area_max_dim=1024,
    upscale=True,
    crop_pad=0.02,
    final_pad=4,
    fallback_crop=True,                 # nothing found -> fixed area crop saved as match_false
    verify_with_reference=True,
)

REFERENCE_MAX_DIM = 512
MAX_NEW_TOKENS = 512
MAX_REGIONS = 3
MIN_INK_PIXELS = 60

CROP_FOLDER_NAME = "bmp"
DEBUG_FOLDER_NAME = "debug"

# ---------- DINOv3 verification ----------
HF_IDS = {
    "dinov3_s": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_b": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3_l": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}

# ---------- External application config ----------
# config.json is stored beside this Python script (the application config only).
# Paths inside it may be absolute or relative to the folder containing this script.
# No DINOv3 config.json is used: the DINOv3 architecture is rebuilt from the
# weights stored in best.pt (default), or from the Hugging Face hub (optional).
SCRIPT_DIR = Path(__file__).resolve().parent
APP_CONFIG_PATH = SCRIPT_DIR / "config.json"
DINO_CHECKPOINT_PATH = None          # best.pt path (config.json: dino_checkpoint_path)
DINOV3_CONFIG_SOURCE = "checkpoint"  # checkpoint | huggingface  (config.json: dinov3_config_source)


def _abs_path(value):
    p = Path(str(value).strip().strip('"').strip("'")).expanduser()
    return p if p.is_absolute() else SCRIPT_DIR / p


def load_app_config():
    """Load the application settings (config.json). A missing file uses the defaults."""
    global HF_TOKEN, GEMMA_MODEL_PATH, DEVICE_MODE, CPU_THREADS, USE_4BIT
    global DINO_CHECKPOINT_PATH, DINOV3_CONFIG_SOURCE

    if not APP_CONFIG_PATH.is_file():
        print(f"[INFO] No application config found at {APP_CONFIG_PATH}; using defaults.")
        return

    try:
        settings = json.loads(APP_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"[ERROR] Cannot read {APP_CONFIG_PATH}: {exc}")

    if not isinstance(settings, dict):
        raise SystemExit("[ERROR] config.json must contain a JSON object.")

    HF_TOKEN = str(settings.get("hf_token", HF_TOKEN) or "").strip()
    DEVICE_MODE = str(settings.get("device_mode", DEVICE_MODE)).lower()
    CPU_THREADS = int(settings.get("cpu_threads", CPU_THREADS))
    USE_4BIT = bool(settings.get("use_4bit", USE_4BIT))
    DINOV3_CONFIG_SOURCE = str(settings.get("dinov3_config_source", DINOV3_CONFIG_SOURCE)).lower()

    gemma = str(settings.get("gemma_model_path", "") or "").strip()
    GEMMA_MODEL_PATH = str(_abs_path(gemma)) if gemma else GEMMA_MODEL_PATH

    ckpt = str(settings.get("dino_checkpoint_path", "") or "").strip()
    DINO_CHECKPOINT_PATH = _abs_path(ckpt) if ckpt else None

    if DEVICE_MODE not in {"auto", "cpu", "cuda"}:
        raise SystemExit("[ERROR] config.json: device_mode must be auto, cpu or cuda.")
    if CPU_THREADS < 1:
        raise SystemExit("[ERROR] config.json: cpu_threads must be at least 1.")
    if DINOV3_CONFIG_SOURCE not in {"checkpoint", "huggingface"}:
        raise SystemExit("[ERROR] config.json: dinov3_config_source must be "
                         "'checkpoint' or 'huggingface'.")

    print(f"[INFO] Application settings loaded: {APP_CONFIG_PATH}")


_HEADS_BY_HIDDEN = {384: 6, 768: 12, 1024: 16, 1280: 20, 1536: 24, 4096: 32}

# Official DINOv3 ViT sizes (built in, so no DINOv3 config.json is needed).
_DINO_TABLE = {
    "dinov3_s": dict(hidden_size=384, intermediate_size=1536, num_hidden_layers=12,
                     num_attention_heads=6),
    "dinov3_b": dict(hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
                     num_attention_heads=12),
    "dinov3_l": dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
                     num_attention_heads=16),
}


def _make_cfg(**kw):
    from transformers import DINOv3ViTConfig
    return DINOv3ViTConfig(**kw)


def _cfg_from_weights(state):
    """Best-effort architecture read from tensor shapes. Returns a config or None."""
    def shape(key):
        v = state.get(key)
        return tuple(v.shape) if v is not None else None

    cls = shape("backbone.embeddings.cls_token")
    if cls is None:
        return None

    hidden = int(cls[-1])
    reg = shape("backbone.embeddings.register_tokens")
    patch = shape("backbone.embeddings.patch_embeddings.weight")

    groups = {}
    for k in state:
        m = re.match(r"^(backbone\.[A-Za-z_][A-Za-z_.]*?)\.(\d+)\.", k)
        if m:
            groups.setdefault(m.group(1), set()).add(int(m.group(2)))
    if not groups:
        return None

    prefix = max(groups, key=lambda x: len(groups[x]))
    first = f"{prefix}.{min(groups[prefix])}."
    l0 = {k[len(first):]: v for k, v in state.items() if k.startswith(first)}

    inter = None
    for name, v in l0.items():
        if (("mlp" in name or "ffn" in name) and name.endswith("weight")
                and v.ndim == 2 and v.shape[1] == hidden and v.shape[0] > hidden):
            inter = int(v.shape[0])
            break
    if inter is None:
        return None

    def has(*ends):
        return any(n.endswith(e) for n in l0 for e in ends)

    return _make_cfg(
        hidden_size=hidden, intermediate_size=inter,
        num_hidden_layers=len(groups[prefix]),
        num_attention_heads=_HEADS_BY_HIDDEN.get(hidden, max(1, hidden // 64)),
        num_register_tokens=int(reg[1]) if reg else 4,
        patch_size=int(patch[-1]) if patch else 16,
        use_gated_mlp=has("gate_proj.weight"),
        query_bias=has("q_proj.bias"), key_bias=has("k_proj.bias"),
        value_bias=has("v_proj.bias"), proj_bias=has("o_proj.bias", "proj.bias"),
        mlp_bias=has("up_proj.bias", "fc1.bias"),
    )


def dinov3_candidate_configs(arch, state, token):
    """
    Architectures to try, in order. The first one whose shapes fit best.pt is used.
    source 'huggingface' -> the hub config (same logic as cheque_signature_pipeline.py)
    source 'checkpoint'  -> read from best.pt, then the built-in official sizes
    """
    out = []

    if DINOV3_CONFIG_SOURCE == "huggingface":
        from transformers import AutoConfig
        try:
            out.append(("huggingface hub",
                        AutoConfig.from_pretrained(HF_IDS[arch], token=token or None)))
        except Exception as exc:
            raise SystemExit(
                f"[ERROR] Could not load the config of {HF_IDS[arch]}:\n{exc}\n"
                "Set dinov3_config_source to 'checkpoint' in config.json to work offline.")
        return out

    try:
        cfg = _cfg_from_weights(state)
        if cfg is not None:
            out.append(("read from best.pt", cfg))
    except Exception as exc:
        print(f"[WARN] Could not read the DINOv3 sizes from best.pt: {exc}")

    base = _DINO_TABLE.get(arch)
    if base:
        for key_bias in (False, True):
            try:
                out.append((f"built-in {arch} (key_bias={key_bias})", _make_cfg(
                    **base, num_register_tokens=4, patch_size=16, use_gated_mlp=False,
                    query_bias=True, key_bias=key_bias, value_bias=True,
                    proj_bias=True, mlp_bias=True)))
            except Exception as exc:
                print(f"[WARN] built-in config failed: {exc}")

    return out


DEFAULT_IMG = (192, 384)      # used only if best.pt has no "config"
DEFAULT_EMBED = 256
INK_CROP = False              # must match the training setting
N_REF = 3                     # references used per writer
REF_AGG = "mean"              # mean | min
RANDOM_NEG_PER_WRITER = 5     # labelled folders: random impostors per writer
EMBED_BATCH = 64
SEED = 42

# ---------- confidence (distance margin, NOT a probability) ----------
CONF_HIGH = 0.25              # margin >= 25 % of the threshold  -> High
CONF_MEDIUM = 0.10            # margin >= 10 % of the threshold  -> Medium, below that -> Low

# ---------- FAR / FRR case images ----------
MAX_CASE_IMAGES = 200         # per type (FAR and FRR)
CASE_IMAGE_DPI = 200

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ============================================================
# PROMPTS  (unchanged)
# ============================================================

PROMPT_AREA = """Image 1 is a crop taken from the signature area of a bank cheque.
It may contain a hand-drawn pen signature and also printed text, lines, stamps or blank space.
Printed text includes the signer's printed name under the signature (for example "Mr. ..."), "Authorised Signatory", "Please sign above", company names and labels. None of it is part of the signature.

Find every hand-drawn pen signature and return one tight box around ONLY its pen strokes.
The box starts at the first ink stroke and ends at the last, so every loop and tail is inside.
Do not include any printed or typed word, line or stamp inside the box.
box_2d: [y1,x1,y2,x2], normalized 0-1000, relative to THIS crop, top-left origin.
If there is no pen-drawn signature (blank area or only printed text), return an empty list.

Return one JSON object only, no markdown, no explanation.
Found: {"signatures":[{"box_2d":[120,80,880,930]}]}
None: {"signatures":[],"reason":"no pen ink in area"}"""


PROMPT_COMPARE = """Image 1 = reference signature of a person.
Image 2 = a signature cropped from a cheque.
Is Image 2 written by the same person as Image 1?
Compare stroke path, letter shapes, slant, loops, hooks and flourishes.
Ignore size, rotation and ink colour.
Return one JSON object only, no markdown, no explanation.
{"same_person":true,"confidence":"high","reason":"same loop and slant"}"""


# ============================================================
# SMALL HELPERS
# ============================================================

def clean_path(value):
    return Path(value.strip().strip('"').strip("'")).expanduser()


def natural_key(text):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(text))
    ]


def ask_dir(prompt, must_exist=True):
    while True:
        path = clean_path(input(prompt))
        if not must_exist or path.is_dir():
            return path
        print(f"[ERROR] Folder does not exist: {path}")


def ask_file(prompt):
    while True:
        path = clean_path(input(prompt))
        if path.is_file():
            return path
        print(f"[ERROR] File does not exist: {path}")


def ask_choice(title, options):
    print()
    print(title)
    for k, label in enumerate(options, start=1):
        print(f"  {k}. {label}")
    while True:
        value = input("Choice: ").strip()
        if value.isdigit() and 1 <= int(value) <= len(options):
            return int(value)
        print("[ERROR] Enter one of the numbers above.")


def ask_yes(prompt, default=True):
    suffix = "[Y/n]" if default else "[y/N]"
    value = input(f"{prompt} {suffix}: ").strip().lower()
    if not value:
        return default
    return value.startswith("y")


def ask_int(prompt, minimum=1):
    while True:
        value = input(prompt).strip()
        if value.isdigit() and int(value) >= minimum:
            return int(value)
        print(f"[ERROR] Enter a whole number (minimum {minimum}).")


def list_images(folder):
    if folder is None or not Path(folder).is_dir():
        return []
    return sorted(
        (p for p in Path(folder).iterdir()
         if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: natural_key(p.name),
    )


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "item"


def load_rgb(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


def shrink(image, max_dim):
    width, height = image.size
    largest = max(width, height)
    if largest <= max_dim:
        return image
    scale = max_dim / largest
    return image.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.Resampling.LANCZOS,
    )


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_rows(path, columns, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ============================================================
# TIMING (used by all three modes)
# ============================================================

def fmt_duration(seconds):
    """Seconds -> '1h 02m 03.4s' / '2m 03.4s' / '3.4s'."""
    seconds = float(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h >= 1:
        return f"{int(h)}h {int(m):02d}m {s:04.1f}s"
    if m >= 1:
        return f"{int(m)}m {s:04.1f}s"
    return f"{s:.1f}s"


class RunTimer:
    """
    Times the stages of one run.
      compute time    = sum of the timed stages (typing prompts is NOT counted)
      wall-clock time = from the start of the run to the end (prompts included)
    """

    def __init__(self, mode_name):
        self.mode = mode_name
        self.started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self.t0 = time.time()
        self.stages = {}
        self.counts = {}

    @contextlib.contextmanager
    def stage(self, name, count=None):
        t = time.time()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + (time.time() - t)
            if count is not None:
                self.counts[name] = count

    def report(self, out_dir, file_stem):
        compute = sum(self.stages.values())
        wall = time.time() - self.t0

        data = {
            "mode": self.mode,
            "started_at": self.started_at,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stages_seconds": {k: round(v, 2) for k, v in self.stages.items()},
            "stages_readable": {k: fmt_duration(v) for k, v in self.stages.items()},
            "compute_seconds": round(compute, 2),
            "compute_readable": fmt_duration(compute),
            "wall_clock_seconds": round(wall, 2),
            "wall_clock_readable": fmt_duration(wall),
        }

        per_item = {}
        for name, n in self.counts.items():
            if n and name in self.stages:
                per_item[name] = {"items": n,
                                  "seconds_per_item": round(self.stages[name] / n, 3)}
        if per_item:
            data["per_item"] = per_item

        path = out_dir / f"timing_{file_stem}.json"
        write_json(path, data)

        print()
        print("=" * 70)
        print(f"TIME  ({self.mode})")
        print("=" * 70)
        for name, secs in self.stages.items():
            line = f"{name:28s}: {fmt_duration(secs)}"
            if name in per_item:
                line += (f"   ({per_item[name]['items']} items, "
                         f"{per_item[name]['seconds_per_item']}s each)")
            print(line)
        print("-" * 70)
        print(f"{'Compute time':28s}: {fmt_duration(compute)}")
        print(f"{'Wall-clock time':28s}: {fmt_duration(wall)}  (includes typing prompts)")
        print(f"Saved                       : {path.resolve()}")
        print("=" * 70)

        return data


# ============================================================
# DEVICE + HUGGING FACE LOGIN
# ============================================================

def detect_device():
    mode = DEVICE_MODE.lower()
    cuda_ok = torch.cuda.is_available()

    if mode == "cpu":
        device = torch.device("cpu")
    elif mode == "cuda":
        if not cuda_ok:
            raise RuntimeError("DEVICE_MODE='cuda' but CUDA is unavailable.")
        device = torch.device("cuda")
    elif mode == "auto":
        device = torch.device("cuda" if cuda_ok else "cpu")
    else:
        raise ValueError("DEVICE_MODE must be auto, cpu or cuda.")

    print()
    print("=" * 70)
    print("DEVICE")
    print("=" * 70)
    print(f"Device: {device}")

    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM free: {free / 2**30:.2f} GB | total: {total / 2**30:.2f} GB")
    else:
        torch.set_num_threads(CPU_THREADS)
        print(f"CPU threads: {torch.get_num_threads()}")

    print("=" * 70)
    return device


def hf_login():
    """Log in to Hugging Face if a token is available. Returns the token or None."""
    token = (HF_TOKEN or "").strip() or os.environ.get("HF_TOKEN", "").strip()

    if not token:
        print("[WARN] No Hugging Face token supplied. Using the existing login or cache.")
        return None

    try:
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)
        print("[info] Hugging Face login OK.")
    except Exception as exc:
        print(f"[WARN] Hugging Face login failed: {exc}")

    return token


# ============================================================
# CONFIDENCE (distance margin)
# ============================================================

def confidence_of(distance, threshold):
    """
    How far the distance is from the threshold, relative to the threshold.
    Returns (percent, level). This is a decision margin, NOT a probability.
    """
    if distance is None or threshold is None or threshold <= 0:
        return None, "n/a"

    margin = abs(threshold - distance) / threshold
    percent = round(min(1.0, margin) * 100, 1)

    if margin >= CONF_HIGH:
        level = "High"
    elif margin >= CONF_MEDIUM:
        level = "Medium"
    else:
        level = "Low"

    return percent, level


# ============================================================
# GEMMA: LOAD MODEL
# ============================================================

def load_gemma(model_path, device):
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForMultimodalLM as AutoVLM
        class_name = "AutoModelForMultimodalLM"
    except ImportError:
        from transformers import AutoModelForImageTextToText as AutoVLM
        class_name = "AutoModelForImageTextToText"

    print()
    print("=" * 70)
    print("LOADING GEMMA")
    print("=" * 70)
    print(f"Model path : {model_path}")
    print(f"Model class: {class_name}")

    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)

    if device.type == "cuda" and USE_4BIT:
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoVLM.from_pretrained(
            str(model_path), quantization_config=bnb,
            device_map={"": 0}, local_files_only=True,
        )
    elif device.type == "cuda":
        model = AutoVLM.from_pretrained(
            str(model_path), dtype=torch.bfloat16,
            device_map={"": 0}, local_files_only=True,
        )
    else:
        model = AutoVLM.from_pretrained(
            str(model_path), dtype=CPU_DTYPE,
            low_cpu_mem_usage=True, local_files_only=True,
        )
        model = model.to(device)

    model.eval()
    p = next(model.parameters())
    print(f"[OK] device: {p.device} | dtype: {p.dtype}")
    print("=" * 70)
    return processor, model


# ============================================================
# GEMMA: IMAGE HELPERS
# ============================================================

def box_to_pixels(box, width, height, pad):
    """[y1,x1,y2,x2] (0-1000) -> [left, top, right, bottom] pixels."""
    y1, x1, y2, x2 = box
    y1, y2 = sorted((y1, y2))
    x1, x2 = sorted((x1, x2))

    left = (x1 / 1000) * width
    top = (y1 / 1000) * height
    right = (x2 / 1000) * width
    bottom = (y2 / 1000) * height

    pad_x = (right - left) * pad
    pad_y = (bottom - top) * pad

    return [
        int(round(max(0, left - pad_x))),
        int(round(max(0, top - pad_y))),
        int(round(min(width, right + pad_x))),
        int(round(min(height, bottom + pad_y))),
    ]


def valid_box(box):
    if not (isinstance(box, list) and len(box) == 4):
        return None
    try:
        box = [max(0.0, min(1000.0, float(v))) for v in box]
    except (TypeError, ValueError):
        return None
    if abs(box[2] - box[0]) < 5 or abs(box[3] - box[1]) < 5:
        return None
    return box


def tighten_to_ink(crop_rgb):
    """Tight box around the ink, long printed lines removed. None if the crop is blank."""
    gray = cv2.cvtColor(np.array(crop_rgb), cv2.COLOR_RGB2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape

    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 3), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 3)))

    lines = cv2.bitwise_or(
        cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk),
        cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk),
    )

    ink = cv2.bitwise_and(
        bw, cv2.bitwise_not(cv2.dilate(lines, np.ones((3, 3), np.uint8)))
    )

    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 15:
            keep[labels == i] = 255

    if int((keep > 0).sum()) < MIN_INK_PIXELS:
        return None

    ys, xs = np.where(keep > 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def make_entry(box, W, H, match_found, confidence, notes, fallback=False):
    return {
        "box_px": box,
        "box_norm": [
            round(box[1] / H * 1000, 1),
            round(box[0] / W * 1000, 1),
            round(box[3] / H * 1000, 1),
            round(box[2] / W * 1000, 1),
        ],
        "match_found": match_found,
        "confidence": confidence,
        "notes": notes,
        "fallback": fallback,
    }


# ============================================================
# GEMMA: RUN + JSON
# ============================================================

@torch.inference_mode()
def run_gemma(processor, model, images, prompt):
    content = [{"type": "image", "image": im} for im in images]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    )

    converted = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            if value.is_floating_point():
                converted[key] = value.to(model.device, dtype=model.dtype)
            else:
                converted[key] = value.to(model.device)
        else:
            converted[key] = value
    inputs = converted

    input_len = inputs["input_ids"].shape[-1]

    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
    )

    generated_ids = output_ids[0, input_len:]

    try:
        raw = processor.decode(generated_ids, skip_special_tokens=False)
    except Exception:
        raw = str(generated_ids.tolist())

    try:
        clean = processor.decode(generated_ids, skip_special_tokens=True)
    except Exception:
        clean = raw

    print(f"      [model] {clean!r}")

    del inputs, output_ids, generated_ids
    return {"generated_raw": raw, "generated_clean": clean}


JSON_KEYS = ("signatures", "same_person")


def extract_json(raw):
    if not raw:
        return None

    text = re.sub(r"```(?:json)?", "", str(raw), flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    found = None
    position = 0

    while True:
        position = text.find("{", position)
        if position < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, position)
            if isinstance(obj, dict) and any(k in obj for k in JSON_KEYS):
                found = obj
            position = end
        except json.JSONDecodeError:
            position += 1

    return found


def run_json(processor, model, images, prompt):
    result = run_gemma(processor, model, images, prompt)
    for text in (result["generated_clean"], result["generated_raw"]):
        data = extract_json(text)
        if data is not None:
            return data, result
    return None, result


# ============================================================
# GEMMA: AREA SCAN + EXTRACTION
# ============================================================

def scan_area(processor, model, original, reference_image, area, tag, info,
              prof, debug_dir=None, debug_name=""):
    """Look for signatures in one area. Returns a list of entries."""
    W, H = original.size
    l, t, r, b = area

    if r <= l or b <= t:
        return []

    region = original.crop((l, t, r, b))
    rw, rh = region.size

    if SAVE_DEBUG and debug_dir is not None:
        region.save(debug_dir / f"{debug_name}_{tag}.jpg", quality=90)

    scale = prof["area_max_dim"] / max(rw, rh)
    if not prof["upscale"]:
        scale = min(1.0, scale)

    if scale != 1.0:
        region_in = region.resize(
            (max(1, int(rw * scale)), max(1, int(rh * scale))),
            Image.Resampling.LANCZOS,
        )
    else:
        region_in = region

    print(f"      [{tag}] looking for signature...")

    data, raw = run_json(processor, model, [region_in], PROMPT_AREA)

    if data is None:
        info["error"] = "No JSON in model output."
        info["raw"] = raw["generated_raw"][:5000]
        return []

    info.pop("error", None)

    boxes = []
    for s in data.get("signatures", []) or []:
        if isinstance(s, dict):
            bx = valid_box(s.get("box_2d"))
            if bx:
                boxes.append(bx)

    if not boxes:
        info["reason"] = str(data.get("reason", "")).strip() or "no pen ink in area"
        return []

    out = []
    pad = prof["final_pad"]

    for bx in boxes[:MAX_REGIONS]:
        sl, st, sr, sb = box_to_pixels(bx, rw, rh, pad=prof["crop_pad"])
        if sr <= sl or sb <= st:
            continue

        sub = region.crop((sl, st, sr, sb))
        tight = tighten_to_ink(sub)

        if tight is None:
            info["rejected"].append({"why": f"{tag}: blank crop (no ink)"})
            info["reason"] = "blank signature area"
            continue

        tl, tt, tr, tb = tight

        abs_box = [
            max(0, l + sl + tl - pad),
            max(0, t + st + tt - pad),
            min(W, l + sl + tr + pad),
            min(H, t + st + tb + pad),
        ]

        if abs_box[2] <= abs_box[0] or abs_box[3] <= abs_box[1]:
            continue

        crop = original.crop(tuple(abs_box))

        # Gemma gives a confidence only when it compares with a reference.
        confidence = "n/a"
        notes = ""
        match_found = True

        # compare with the reference (never rejects, only flags)
        if prof["verify_with_reference"] and reference_image is not None:
            print(f"      [{tag}] comparing with the reference...")
            confidence = "medium"

            data3, _ = run_json(
                processor, model,
                [reference_image, shrink(crop, REFERENCE_MAX_DIM)],
                PROMPT_COMPARE,
            )

            if data3 is not None:
                if not data3.get("same_person"):
                    match_found = False
                    confidence = "low"
                    notes = str(data3.get("reason", ""))
                    info["rejected"].append({
                        "why": "different person",
                        "detail": notes,
                        "box_px": abs_box,
                    })
                    info["reason"] = "signature differs from reference"
                else:
                    confidence = str(data3.get("confidence", "medium"))
                    notes = str(data3.get("reason", ""))
            else:
                notes = "verifier gave no JSON"

            if confidence not in ("high", "medium", "low"):
                confidence = "unknown"

        out.append(make_entry(abs_box, W, H, match_found, confidence, notes))

    return out


def fallback_signatures(original, prof):
    """Gemma gave nothing: save the fixed area anyway (ink-tight if possible)."""
    W, H = original.size
    out = []

    for fl, ft, fr, fb in prof["areas"]:
        l, t, r, b = int(fl * W), int(ft * H), int(fr * W), int(fb * H)
        if r <= l or b <= t:
            continue

        tight = tighten_to_ink(original.crop((l, t, r, b)))
        pad = prof["final_pad"]

        if tight:
            tl, tt, tr, tb = tight
            box = [
                max(0, l + tl - pad), max(0, t + tt - pad),
                min(W, l + tr + pad), min(H, t + tb + pad),
            ]
            note = "fallback: ink-tight crop of the fixed area"
        else:
            box = [l, t, r, b]
            note = "fallback: whole fixed area (no ink found)"

        out.append(make_entry(box, W, H, False, "low", note, fallback=True))

    return out


def extract_signatures(processor, model, original, reference_image, prof,
                       debug_dir=None, debug_name=""):
    W, H = original.size
    info = {"rejected": [], "reason": "", "areas_px": []}
    final = []

    for n, (fl, ft, fr, fb) in enumerate(prof["areas"], start=1):
        area = [int(fl * W), int(ft * H), int(fr * W), int(fb * H)]
        info["areas_px"].append(area)

        final += scan_area(
            processor, model, original, reference_image,
            area, f"area_{n}", info, prof, debug_dir, debug_name,
        )

    if not final and prof["fallback_crop"]:
        final = fallback_signatures(original, prof)

    return final, info


def save_debug_image(original, info, final, path):
    """blue = search area, green = match true, red = match false."""
    im = original.copy()
    d = ImageDraw.Draw(im)
    W, _ = im.size
    width = max(3, W // 400)

    for box in info.get("areas_px", []):
        d.rectangle(box, outline="blue", width=width)

    for s in final:
        d.rectangle(
            s["box_px"],
            outline="green" if s["match_found"] else "red",
            width=width,
        )

    im.thumbnail((1600, 1600))
    im.save(path, quality=90)


def save_signature_crops(original, final, stem, crop_folder, record, with_ref):
    """
    Save every crop as BMP from the ORIGINAL cheque.
      reference mode: <stem>_match_true_N.bmp / <stem>_match_false_N.bmp
      plain mode    : <stem>_sign_N.bmp
    """
    true_n = false_n = plain_n = 0

    for s in final:
        if with_ref:
            if s["match_found"]:
                true_n += 1
                name = f"{stem}_match_true_{true_n}.bmp"
            else:
                false_n += 1
                name = f"{stem}_match_false_{false_n}.bmp"
        else:
            plain_n += 1
            name = f"{stem}_sign_{plain_n}.bmp"

        original.crop(tuple(s["box_px"])).save(crop_folder / name, "BMP")

        record["signatures"].append({
            "match_found": s["match_found"],
            "fallback": s["fallback"],
            "coordinates_normalized_yxyx_0_1000": s["box_norm"],
            "coordinates_pixel_xyxy_original": s["box_px"],
            "confidence": s["confidence"],
            "notes": s["notes"],
            "crop_file": f"{CROP_FOLDER_NAME}/{name}",
        })

    record["detected"] = any(not s["fallback"] for s in final)
    record["match_found"] = any(s["match_found"] for s in final)
    return len(final)


def process_cheque(processor, model, item, prof, reference_image, ref_name,
                   crop_folder, debug_folder):
    path = item["cheque"]
    stem = item["crop_stem"]
    with_ref = prof["verify_with_reference"]

    record = {
        "key": item["key"],
        "filename": path.name,
        "person_id": item["person"],
        "reference_file": ref_name or "",
        "reference_files": [str(Path(r).resolve()) for r in item["refs"]],
        "detected": False,
        "match_found": False,
        "signatures": [],
        "reason": "",
    }

    start = time.time()
    original = None

    try:
        original = load_rgb(path)
        print(f"      size: {original.size[0]}x{original.size[1]}")

        final, info = extract_signatures(
            processor, model, original, reference_image, prof,
            debug_dir=debug_folder, debug_name=stem,
        )

        if debug_folder is not None:
            save_debug_image(original, info, final, debug_folder / f"{stem}.jpg")

        if info.get("error"):
            record["error"] = info["error"]
            record["model_output"] = info.get("raw", "")
            print(f"      [ERROR] {info['error']}")

        save_signature_crops(original, final, stem, crop_folder, record, with_ref)

        ok = record["match_found"] if with_ref else record["detected"]
        record["reason"] = "" if ok else (info.get("reason") or info.get("error", ""))

        if info["rejected"]:
            record["rejected"] = info["rejected"]

        t_n = sum(1 for s in record["signatures"] if s["match_found"])
        f_n = len(record["signatures"]) - t_n

        if with_ref:
            print(f"      [{'MATCH' if ok else 'NO MATCH'}] crops: {t_n} true, {f_n} false"
                  + (f" | reason: {record['reason']}" if record["reason"] else ""))
        elif ok:
            print(f"      [DETECTED] {len(record['signatures'])} signature(s)")
        else:
            print(f"      [NOT DETECTED] reason: {record['reason'] or '-'}")

    except torch.cuda.OutOfMemoryError:
        record["error"] = "CUDA out of memory"
        print("      [ERROR] CUDA out of memory")

    except Exception as exc:
        record["error"] = str(exc)
        print(f"      [ERROR] {exc}")

    # An error happened and no crop was saved -> save the fixed area crop
    if original is not None and not record["signatures"] and prof["fallback_crop"]:
        try:
            save_signature_crops(
                original, fallback_signatures(original, prof),
                stem, crop_folder, record, with_ref,
            )
            print("      [fallback] fixed area crop saved")
        except Exception as exc:
            print(f"      [WARN] fallback crop failed: {exc}")

    record["time_seconds"] = round(time.time() - start, 1)
    return record


# ============================================================
# INPUT: USERS, COUNTS AND PAIRING (general file names)
# ============================================================

def split_into_users(folder, count_prompt):
    """
    Split the images of a folder into users.
      - sub-folders that hold images -> one user per sub-folder
      - loose images                 -> every N images (natural order) = one user
    Returns (groups, by_subfolder). groups = [(user_name, [image paths])].
    """
    folder = Path(folder)

    subs = []
    for d in sorted((p for p in folder.iterdir() if p.is_dir()),
                    key=lambda p: natural_key(p.name)):
        imgs = list_images(d)
        if imgs:
            subs.append((d.name, imgs))

    if subs:
        print(f"[info] {len(subs)} sub-folders found -> one user per sub-folder.")
        return subs, True

    images = list_images(folder)

    if not images:
        sys.exit(f"[ERROR] No images found in: {folder}")

    per_user = ask_int(count_prompt)

    if len(images) % per_user:
        sys.exit(
            f"[ERROR] {len(images)} images cannot be split into groups of {per_user}.\n"
            "        Check the number, or look for a missing or extra image."
        )

    users = len(images) // per_user
    width = max(3, len(str(users)))

    groups = [
        (f"user_{i // per_user + 1:0{width}d}", images[i:i + per_user])
        for i in range(0, len(images), per_user)
    ]

    print(f"[info] {len(images)} images -> {users} users x {per_user} images.")
    return groups, False


def pair_users(cheque_groups, cheque_sub, ref_groups, ref_sub):
    """Pair every cheque group with a reference group. Returns [(user, cheques, refs)]."""
    if cheque_sub and ref_sub:
        ref_map = {name.casefold(): imgs for name, imgs in ref_groups}
        pairs, missing = [], []

        for name, imgs in cheque_groups:
            refs = ref_map.get(name.casefold())
            if refs is None:
                missing.append(name)
            else:
                pairs.append((name, imgs, refs))

        if missing:
            print(f"[WARN] No reference sub-folder for: {', '.join(missing[:10])}"
                  + (" ..." if len(missing) > 10 else "") + " (skipped)")

        if not pairs:
            sys.exit("[ERROR] No cheque sub-folder matches a reference sub-folder by name.")

        return pairs

    if len(ref_groups) == 1 and len(cheque_groups) > 1:
        print("[info] Only one reference group was found.")
        if not ask_yes("Use this reference group for all users?", True):
            sys.exit("[STOPPED] Check the reference folder and run again.")
        return [(name, imgs, ref_groups[0][1]) for name, imgs in cheque_groups]

    if len(cheque_groups) != len(ref_groups):
        sys.exit(
            f"[ERROR] Cheque folder has {len(cheque_groups)} users, "
            f"reference folder has {len(ref_groups)} users. They must be equal."
        )

    return [(name, imgs, refs)
            for (name, imgs), (_, refs) in zip(cheque_groups, ref_groups)]


def show_pairing(pairs):
    print()
    print("Pairing preview (first and last user):")

    shown = sorted({0, len(pairs) - 1})
    for idx in shown:
        name, cheques, refs = pairs[idx]
        print(f"  {name}")
        print(f"     cheques    ({len(cheques)}): {cheques[0].name} ... {cheques[-1].name}")
        print(f"     references ({len(refs)}): {refs[0].name} ... {refs[-1].name}")

    if not ask_yes("Is this pairing correct?", True):
        sys.exit("[STOPPED] Fix the folders or the numbers and run again.")


def make_items(pairs):
    """pairs = [(user, cheque paths, reference paths)] -> list of item dicts."""
    items = []

    for user, cheques, refs in pairs:
        for p in cheques:
            items.append({
                "key": f"{user}/{p.name}",
                "person": user,
                "cheque": p,
                "refs": list(refs),
                "crop_stem": p.stem,
            })

    # keep the plain file name unless two cheques share the same name
    stems = [it["crop_stem"] for it in items]
    if len(set(stems)) != len(stems):
        for it in items:
            it["crop_stem"] = f"{safe_name(it['person'])}__{it['cheque'].stem}"

    return items


def ask_refs(max_refs=N_REF):
    """Ask for up to max_refs reference images (the first one is required)."""
    refs = [ask_file("Reference image 1: ")]

    for n in range(2, max_refs + 1):
        value = input(f"Reference image {n} (press Enter to stop): ").strip()
        if not value:
            break
        p = clean_path(value)
        if not p.is_file():
            print(f"[ERROR] File does not exist: {p}")
            break
        refs.append(p)

    return refs


def collect_items(dino_refs):
    """
    Ask for the cheque input.
      dino_refs False -> Mode 1 (references are needed only for the Gemma reference option)
      dino_refs True  -> Mode 3 (references are always needed for DINOv3)
    Returns (items, with_gemma_reference).
    """
    kind = ask_choice("Cheque input:", ["Image", "Folder"])

    with_ref = ask_choice(
        "Cheque images kind:",
        ["Cheque images only",
         "Cheque images with one reference"],
    ) == 2

    need_refs = with_ref or dino_refs

    # ---------- single image ----------
    if kind == 1:
        cheque = ask_file("FULL path of the cheque image: ")

        if not need_refs:
            refs = []
        elif dino_refs:
            print("Reference images for verification (Gemma uses the first one):")
            refs = ask_refs()
        else:
            refs = [ask_file("FULL path of the reference image: ")]

        item = {"key": cheque.name, "person": "single", "cheque": cheque,
                "refs": refs, "crop_stem": cheque.stem}
        return [item], with_ref

    # ---------- folder ----------
    cheque_folder = ask_dir("FULL path of the cheque images folder: ")
    cheque_groups, cheque_sub = split_into_users(
        cheque_folder, "How many cheque images per user? ")

    if not need_refs:
        pairs = [(name, imgs, []) for name, imgs in cheque_groups]
        return make_items(pairs), with_ref

    ref_folder = ask_dir("FULL path of the reference images folder: ")
    ref_groups, ref_sub = split_into_users(
        ref_folder, "How many reference images per user? ")

    pairs = pair_users(cheque_groups, cheque_sub, ref_groups, ref_sub)
    show_pairing(pairs)

    return make_items(pairs), with_ref


# ============================================================
# EXTRACTION: RESULTS FILES
# ============================================================

EXTRACT_COLUMNS = [
    "person_id", "cheque_file", "reference_file",
    "detected", "match_found", "signature_count",
    "signature_match_flags", "confidence", "notes", "reason",
    "box_normalized_yxyx_0_1000", "box_pixel_xyxy_original",
    "crop_files", "rejected", "error", "time_seconds",
    "dino_distance", "dino_threshold", "dino_decision",
    "dino_confidence_percent", "dino_confidence_level",
]


def extraction_rows(results):
    rows = []

    for rec in sorted(results["cheques"].values(),
                      key=lambda r: natural_key(r.get("key", r.get("filename", "")))):
        sigs = rec.get("signatures", [])
        ver = rec.get("verification", {})

        rows.append({
            "person_id": rec.get("person_id", ""),
            "cheque_file": rec.get("filename", ""),
            "reference_file": rec.get("reference_file", ""),
            "detected": rec.get("detected", False),
            "match_found": rec.get("match_found", False),
            "signature_count": len(sigs),
            "signature_match_flags": " | ".join(str(s.get("match_found", "")) for s in sigs),
            "confidence": " | ".join(str(s.get("confidence", "")) for s in sigs),
            "notes": " | ".join(str(s.get("notes", "")) for s in sigs),
            "reason": rec.get("reason", ""),
            "box_normalized_yxyx_0_1000": " | ".join(
                json.dumps(s.get("coordinates_normalized_yxyx_0_1000", [])) for s in sigs),
            "box_pixel_xyxy_original": " | ".join(
                json.dumps(s.get("coordinates_pixel_xyxy_original", [])) for s in sigs),
            "crop_files": " | ".join(str(s.get("crop_file", "")) for s in sigs),
            "rejected": json.dumps(rec["rejected"], ensure_ascii=False) if rec.get("rejected") else "",
            "error": rec.get("error", ""),
            "time_seconds": rec.get("time_seconds", ""),
            "dino_distance": ver.get("distance", ""),
            "dino_threshold": ver.get("threshold", ""),
            "dino_decision": ver.get("decision", ""),
            "dino_confidence_percent": ver.get("confidence_percent", ""),
            "dino_confidence_level": ver.get("confidence_level", ""),
        })

    return rows


def save_extraction(out_dir, results):
    write_json(out_dir / "all_results.json", results)
    write_rows(out_dir / "all_results.csv", EXTRACT_COLUMNS, extraction_rows(results))


def extraction_summary(results):
    total = detected = undetected = errors = sigs = match_true = 0
    undetected_files, error_files = [], []

    for rec in results["cheques"].values():
        total += 1
        name = rec.get("key", rec.get("filename", ""))

        if rec.get("error"):
            errors += 1
            error_files.append(name)
            continue

        if rec.get("detected"):
            detected += 1
            sigs += len([s for s in rec.get("signatures", []) if not s.get("fallback")])
        else:
            undetected += 1
            undetected_files.append(name)

        if rec.get("match_found"):
            match_true += 1

    valid = detected + undetected

    return {
        "total_cheques": total,
        "detected": detected,
        "undetected": undetected,
        "errors": errors,
        "signatures_cropped": sigs,
        "cheques_match_true": match_true,
        "detection_rate_percent": round(detected / valid * 100, 2) if valid else 0.0,
        "undetected_files": sorted(undetected_files, key=natural_key),
        "error_files": sorted(error_files, key=natural_key),
    }


def error_record(item, message):
    return {
        "key": item["key"],
        "filename": item["cheque"].name,
        "person_id": item["person"],
        "reference_files": [str(Path(r).resolve()) for r in item["refs"]],
        "detected": False, "match_found": False, "signatures": [],
        "reason": "", "error": message,
    }


# ============================================================
# EXTRACTION: RUN
# ============================================================

def run_extraction(processor, model, items, with_ref, out_dir, model_path, device):
    prof = PROFILE_REFERENCE if with_ref else PROFILE_PLAIN

    crop_folder = out_dir / CROP_FOLDER_NAME
    debug_folder = out_dir / DEBUG_FOLDER_NAME
    crop_folder.mkdir(parents=True, exist_ok=True)

    if SAVE_DEBUG:
        debug_folder.mkdir(parents=True, exist_ok=True)

    results = {"metadata": {}, "cheques": {}}
    json_path = out_dir / "all_results.json"

    if RESUME and json_path.exists():
        try:
            old = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(old.get("cheques"), dict):
                results["cheques"] = old["cheques"]
                print("[info] Old results loaded. Finished cheques will be skipped.")
        except Exception as exc:
            print(f"[WARN] Could not load old JSON: {exc}")

    results["metadata"] = {
        "model": str(model_path),
        "device": str(device),
        "profile": "reference" if with_ref else "plain",
        "signature_areas": prof["areas"],
        "pipeline": "fixed area crop -> Gemma ink box -> OpenCV cleanup -> BMP crop",
        "crop_format": "BMP",
    }

    ref_cache = {}
    processed = skipped = 0
    start = time.time()

    for index, item in enumerate(items, start=1):
        old = results["cheques"].get(item["key"])

        if RESUME and old and not old.get("error"):
            skipped += 1
            print(f"[{index}/{len(items)}] {item['key']} (SKIPPED)")
            continue

        print()
        print(f"[{index}/{len(items)}] {item['key']}")

        reference_image, ref_name = None, ""

        if with_ref:
            if not item["refs"]:
                print("      [ERROR] no reference for this cheque")
                results["cheques"][item["key"]] = error_record(item, "no reference for this cheque")
                save_extraction(out_dir, results)
                continue

            ref_path = item["refs"][0]          # Gemma compares with the first reference
            ref_name = ref_path.name
            cache_key = str(ref_path)

            if cache_key not in ref_cache:
                try:
                    ref_cache[cache_key] = shrink(load_rgb(ref_path), REFERENCE_MAX_DIM)
                except Exception as exc:
                    ref_cache[cache_key] = None
                    print(f"      [WARN] reference failed: {exc}")

            reference_image = ref_cache[cache_key]

            if reference_image is None:
                results["cheques"][item["key"]] = error_record(
                    item, "reference image could not be read")
                save_extraction(out_dir, results)
                continue

        record = process_cheque(
            processor, model, item, prof, reference_image, ref_name,
            crop_folder, debug_folder if SAVE_DEBUG else None,
        )

        results["cheques"][item["key"]] = record
        processed += 1
        print(f"      time: {record['time_seconds']}s")

        save_extraction(out_dir, results)
        cleanup()

    summary = extraction_summary(results)
    summary["processed_this_run"] = processed
    summary["skipped_resume"] = skipped
    summary["processing_minutes"] = round((time.time() - start) / 60, 2)
    results["summary"] = summary

    save_extraction(out_dir, results)

    lines = [f"UNDETECTED CHEQUES ({summary['undetected']})"]
    lines += summary["undetected_files"]
    lines += ["", f"ERROR CHEQUES ({summary['errors']})"]
    lines += summary["error_files"]
    (out_dir / "undetected_cheques.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    print("=" * 70)
    print("EXTRACTION SUMMARY")
    print("=" * 70)
    print(f"Total cheques         : {summary['total_cheques']}")
    print(f"Detected (signature)  : {summary['detected']}")
    print(f"Undetected            : {summary['undetected']}")
    print(f"Errors                : {summary['errors']}")
    print(f"Signatures cropped    : {summary['signatures_cropped']}")
    if with_ref:
        print(f"Cheques match true    : {summary['cheques_match_true']}")
    print(f"Detection rate        : {summary['detection_rate_percent']}%")
    print("-" * 70)
    print(f"Processed this run    : {processed} | skipped (resume): {skipped}")
    print(f"Time                  : {summary['processing_minutes']} minutes")
    print(f"JSON                  : {(out_dir / 'all_results.json').resolve()}")
    print(f"CSV                   : {(out_dir / 'all_results.csv').resolve()}")
    print(f"BMP folder            : {crop_folder.resolve()}")
    if SAVE_DEBUG:
        print(f"Debug folder          : {debug_folder.resolve()}")
    print("=" * 70)

    return results


# ============================================================
# DINOv3 VERIFIER (inference only, loads best.pt)
# ============================================================

class SiameseNet(nn.Module):
    """Same structure as the training script, so best.pt loads directly."""

    def __init__(self, arch, embed_dim, token, cfg=None):
        super().__init__()
        self.is_dino = arch.startswith("dinov3")
        self.n_reg = 0

        if self.is_dino:
            if arch not in HF_IDS:
                raise SystemExit(f"[ERROR] Unknown DINOv3 backbone: {arch}")

            from transformers import AutoModel

            if cfg is None:
                raise SystemExit("[ERROR] No DINOv3 architecture config was given.")

            net = AutoModel.from_config(cfg)
            self.n_reg = int(getattr(cfg, "num_register_tokens", 0) or 0)
            feat = 2 * int(cfg.hidden_size)

        elif arch == "resnet50":
            from torchvision import models
            net = models.resnet50(weights=None)
            net.fc = nn.Identity()
            feat = 2048

        else:
            raise SystemExit(
                f"[ERROR] Backbone '{arch}' is not supported here "
                f"(supported: {', '.join(HF_IDS)}, resnet50)."
            )

        self.backbone = net
        self.head = nn.Sequential(
            nn.Linear(feat, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embed_dim),
        )

    def embed(self, x):
        if self.is_dino:
            h = self.backbone(pixel_values=x).last_hidden_state
            cls = h[:, 0]
            patch = h[:, 1 + self.n_reg:].mean(1)
            f = torch.cat([cls, patch], dim=1)
        else:
            f = self.backbone(x)
        return F.normalize(self.head(f), dim=1)


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


class Verifier:

    def __init__(self, ckpt_path, device, token):
        print()
        print("=" * 70)
        print("LOADING DINOv3 CHECKPOINT")
        print("=" * 70)
        print(f"Checkpoint: {ckpt_path}")

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # The threshold is always taken from the checkpoint (no other option).
        if ck.get("threshold") is None:
            raise SystemExit(
                "[ERROR] This checkpoint has no saved threshold.\n"
                "        Use the best.pt file written by the training script."
            )

        cfg = ck.get("config", {}) or {}
        arch = cfg.get("backbone")

        if not arch:
            arch = input(f"Backbone is not stored in the checkpoint "
                         f"({'/'.join(HF_IDS)}/resnet50): ").strip()

        self.arch = arch
        self.img_h, self.img_w = tuple(cfg.get("img", DEFAULT_IMG))
        self.embed_dim = int(cfg.get("embed", DEFAULT_EMBED))
        self.threshold = float(ck["threshold"])
        self.device = device

        state = {}
        for k, v in ck["model"].items():
            while k.startswith(("module.", "_orig_mod.")):
                k = k.split(".", 1)[1]
            state[k] = v
        ck["model"] = state

        self.model = None
        errors = []

        if arch.startswith("dinov3"):
            candidates = dinov3_candidate_configs(arch, state, token)
        else:
            candidates = [("default", None)]

        for label, cfg in candidates:
            try:
                net = SiameseNet(arch, self.embed_dim, token, cfg=cfg)
                net.load_state_dict(state)
                self.model = net
                print(f"[OK] DINOv3 architecture: {label}")
                break
            except SystemExit:
                raise
            except Exception as exc:
                errors.append(f"  - {label}: {str(exc)[:400]}")

        if self.model is None:
            sample = [k for k in state if k.startswith("backbone.")][:25]
            raise SystemExit(
                f"[ERROR] The weights do not fit the '{arch}' model.\n"
                + "\n".join(errors) + "\n"
                "First backbone keys in best.pt: " + ", ".join(sample))

        self.model.to(device).eval()
        self.cache = {}

        print(f"[OK] backbone {arch} | input {self.img_h}x{self.img_w} | embed {self.embed_dim}")
        print(f"[OK] threshold (from checkpoint): {self.threshold:.4f}")
        print("=" * 70)

    def set_device(self, device):
        self.device = device
        self.model.to(device).eval()

    # ---- image preparation (same as training) ----
    def letterbox(self, im):
        if INK_CROP:
            a = np.asarray(im)
            bg = float(np.median(a))
            ys, xs = np.where(a < bg * 0.8)
            if len(xs) > 20:
                pad = 4
                im = im.crop((
                    max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0),
                    min(int(xs.max()) + pad + 1, a.shape[1]),
                    min(int(ys.max()) + pad + 1, a.shape[0]),
                ))

        w, h = im.size
        s = min(self.img_w / w, self.img_h / h)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)

        canvas = Image.new("L", (self.img_w, self.img_h), 255)
        canvas.paste(im, ((self.img_w - nw) // 2, (self.img_h - nh) // 2))
        return np.asarray(canvas, dtype=np.uint8)

    def to_tensor(self, im_gray):
        arr = self.letterbox(im_gray).astype(np.float32) / 255.0
        arr = np.repeat(arr[None], 3, axis=0)
        return torch.from_numpy((arr - MEAN) / STD)

    @torch.inference_mode()
    def embed(self, gray_images):
        out = []
        for i in range(0, len(gray_images), EMBED_BATCH):
            batch = torch.stack(
                [self.to_tensor(im) for im in gray_images[i:i + EMBED_BATCH]]
            ).to(self.device)

            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                e = self.model.embed(batch)

            out.append(e.float().cpu())

        return torch.cat(out) if out else torch.empty((0, self.embed_dim))

    def embed_paths(self, paths, chunk=64):
        """Embed images by path, with a cache. Unreadable images are skipped."""
        todo = [p for p in dict.fromkeys(str(p) for p in paths) if p not in self.cache]

        for i in range(0, len(todo), chunk):
            ok, imgs = [], []
            for p in todo[i:i + chunk]:
                try:
                    with Image.open(p) as im:
                        imgs.append(ImageOps.exif_transpose(im).convert("L"))
                    ok.append(p)
                except Exception as exc:
                    print(f"[WARN] unreadable image {p}: {exc}")

            if imgs:
                for p, v in zip(ok, self.embed(imgs)):
                    self.cache[p] = v

        return self.cache

    def score(self, query_path, ref_paths):
        """Distance of a query to its references. None if it cannot be computed."""
        q = self.cache.get(str(query_path))
        refs = [self.cache[str(r)] for r in ref_paths if str(r) in self.cache]

        if q is None or not refs:
            return None

        d = (q.unsqueeze(0) - torch.stack(refs)).pow(2).sum(1).sqrt()
        return float(d.mean() if REF_AGG == "mean" else d.min())

    def nearest_ref(self, query_path, ref_paths):
        """The reference closest to the query. Returns (path, distance) or None."""
        q = self.cache.get(str(query_path))
        best = None

        if q is None:
            return None

        for r in ref_paths:
            e = self.cache.get(str(r))
            if e is None:
                continue
            d = float((q - e).pow(2).sum().sqrt())
            if best is None or d < best[1]:
                best = (r, d)

        return best


# ============================================================
# VERIFICATION: METRICS
# ============================================================

def eer_threshold(scores, labels):
    """labels: 1 = genuine, 0 = forged. Returns (threshold, eer) or None."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)

    if not ((labels == 1).any() and (labels == 0).any()):
        return None

    g = np.sort(scores[labels == 1])
    f = np.sort(scores[labels == 0])
    cands = np.unique(scores)

    far = np.searchsorted(f, cands, side="right") / len(f)
    frr = 1 - np.searchsorted(g, cands, side="right") / len(g)

    k = int(np.argmin(np.abs(far - frr)))
    return float(cands[k]), float((far[k] + frr[k]) / 2)


def metrics_at(scores, labels, kinds, thr):
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    kinds = np.asarray(kinds)

    pred = scores <= thr
    g = labels == 1
    f = labels == 0

    far = float(np.mean(pred[f])) if f.any() else float("nan")
    frr = float(np.mean(~pred[g])) if g.any() else float("nan")

    out = {
        "threshold": float(thr),
        "accuracy": float(np.mean(pred == (labels == 1))),
        "FAR": far,
        "FRR": frr,
        "balanced_accuracy": float(1 - (far + frr) / 2),
        "n_genuine": int(g.sum()),
        "n_forged": int(f.sum()),
    }

    e = eer_threshold(scores, labels)
    out["EER"] = e[1] if e else float("nan")

    if (kinds == "forged").any():
        out["FAR_skilled"] = float(np.mean(pred[kinds == "forged"]))
    if (kinds == "random").any():
        out["FAR_random"] = float(np.mean(pred[kinds == "random"]))

    return out


# ============================================================
# VERIFICATION: FOLDER LAYOUTS
# ============================================================

REF_NAMES = {"ref", "refs", "reference", "references"}
FORGED_NAMES = {"forged", "forg", "forgery", "forgeries"}


def sub_dir(parent, names):
    for d in parent.iterdir():
        if d.is_dir() and d.name.lower() in names:
            return d
    return None


def make_writer(uid, refs, genuine, forged):
    """No ref folder -> the first N_REF genuine images become the references."""
    if refs:
        ref_list, gq = list(refs[:N_REF]), list(genuine)
    else:
        ref_list, gq = list(genuine[:N_REF]), list(genuine[N_REF:])

    return {"uid": uid, "refs": ref_list, "genuine": gq, "forged": list(forged)}


def scan_named_folders(root):
    """<writer>/genuine, <writer>/forged, optional <writer>/ref."""
    writers = []
    dirs = [root] + [p for p in root.rglob("*") if p.is_dir()]

    for gdir in sorted(
        (d for d in dirs if d.name.lower() == "genuine"),
        key=lambda p: natural_key(str(p)),
    ):
        user = gdir.parent
        genuine = list_images(gdir)
        forged = list_images(sub_dir(user, FORGED_NAMES))
        refs = list_images(sub_dir(user, REF_NAMES))

        if not genuine:
            continue

        uid = user.name if user == root else str(user.relative_to(root))
        writers.append(make_writer(uid, refs, genuine, forged))

    return writers


def scan_numbered_folders(root):
    """Numbered folders: 12 (genuine), 12_forg or 12_forged, 12_ref."""
    groups = {}

    for d in root.rglob("*"):
        if not d.is_dir():
            continue

        m = re.fullmatch(r"(\d+)(?:_(forg|forged|ref))?", d.name, re.IGNORECASE)
        if not m:
            continue

        role = {"forg": "forged", "forged": "forged", "ref": "refs"}.get(
            (m.group(2) or "").lower(), "genuine")

        imgs = list_images(d)
        if not imgs:
            continue

        g = groups.setdefault((str(d.parent), m.group(1)),
                              {"genuine": [], "forged": [], "refs": []})
        g[role] = imgs

    writers = []

    for (parent, wid), g in sorted(groups.items(), key=lambda kv: natural_key(kv[0])):
        if not (g["genuine"] or g["refs"]):
            continue

        name = wid if Path(parent) == root else f"{Path(parent).name}_{wid}"
        writers.append(make_writer(name, g["refs"], g["genuine"], g["forged"]))

    return writers


def scan_labelled(root):
    writers = scan_named_folders(root) + scan_numbered_folders(root)

    seen, out = set(), []
    for w in writers:
        if w["uid"] in seen or not w["refs"] or not (w["genuine"] or w["forged"]):
            continue
        seen.add(w["uid"])
        out.append(w)

    return out


def build_labelled_units(writers):
    rng = random.Random(SEED)

    all_gen = [(wi, p) for wi, w in enumerate(writers) for p in w["genuine"]]
    units = []

    for wi, w in enumerate(writers):
        items = [(p, "genuine") for p in w["genuine"]]
        items += [(p, "forged") for p in w["forged"]]

        pool = [x for x in all_gen if x[0] != wi]
        if pool:
            for _ in range(RANDOM_NEG_PER_WRITER):
                items.append((rng.choice(pool)[1], "random"))

        units.append({"uid": w["uid"], "refs": w["refs"], "items": items})

    return units


def load_writer_groups(folder):
    """
    Reference or query folder for the unlabelled layout.
    One sub-folder per writer. Loose images in the folder count as ONE writer.
    Returns {writer name (case-folded): [paths]}.
    """
    folder = Path(folder)
    groups = {}

    for d in sorted((p for p in folder.iterdir() if p.is_dir()),
                    key=lambda p: natural_key(p.name)):
        imgs = list_images(d)
        if imgs:
            groups[d.name.casefold()] = imgs

    loose = list_images(folder)
    if loose:
        groups["_all"] = loose

    return groups


def build_unlabelled_units(ref_dir, query_dir):
    ref_groups = load_writer_groups(ref_dir)
    query_groups = load_writer_groups(query_dir)

    if not ref_groups or not query_groups:
        sys.exit("[ERROR] The reference folder or the query folder has no images.")

    units = []

    for key, qimgs in query_groups.items():
        refs = ref_groups.get(key)

        if refs is None and len(ref_groups) == 1:
            refs = next(iter(ref_groups.values()))

        if not refs:
            print(f"[WARN] No references for '{key}' (skipped). "
                  "Use one sub-folder per writer with the same names in both folders.")
            continue

        units.append({
            "uid": key,
            "refs": sorted(refs, key=lambda p: natural_key(p.name))[:N_REF],
            "items": [(p, "unknown") for p in qimgs],
        })

    return units


# ============================================================
# VERIFICATION: SCORING + CASE IMAGES
# ============================================================

RESULT_COLUMNS = ["writer", "file", "kind", "refs_used", "distance", "threshold",
                  "decision", "confidence_percent", "confidence_level", "correct"]


def score_units(ver, units):
    paths = [p for u in units for p in u["refs"]] + \
            [p for u in units for p, _ in u["items"]]

    print(f"[info] embedding {len(set(map(str, paths)))} images...")
    ver.embed_paths(paths)

    rows = []

    for u in units:
        for path, kind in u["items"]:
            s = ver.score(path, u["refs"])
            if s is None:
                continue
            rows.append({
                "writer": u["uid"], "file": str(path), "kind": kind,
                "refs_used": len(u["refs"]), "distance": s,
                "_path": path, "_refs": u["refs"],
            })

    return rows


def apply_decisions(rows, thr, labelled):
    for r in rows:
        accepted = r["distance"] <= thr
        pct, level = confidence_of(r["distance"], thr)

        r["threshold"] = round(thr, 5)
        r["decision"] = "GENUINE" if accepted else "FORGED"
        r["confidence_percent"] = pct
        r["confidence_level"] = level
        r["distance"] = round(r["distance"], 5)

        if labelled:
            r["correct"] = accepted == (r["kind"] == "genuine")


def get_font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def fit_panel(path, width, height):
    """Put one signature image in a white panel (keeps the aspect ratio)."""
    panel = Image.new("RGB", (width, height), "white")

    try:
        im = load_rgb(path)
    except Exception:
        return panel

    scale = min((width - 20) / im.width, (height - 20) / im.height)
    nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)

    panel.paste(im, ((width - nw) // 2, (height - nh) // 2))
    ImageDraw.Draw(panel).rectangle([0, 0, width - 1, height - 1], outline="gray", width=2)
    return panel


def make_case_image(query_path, ref_path, title, title_color, line1, line2, out_path):
    """Two signatures in one frame (query on the left, nearest reference on the right)."""
    panel_w, panel_h = 700, 350
    margin, header, footer = 40, 190, 70

    width = 2 * panel_w + 3 * margin
    height = header + panel_h + footer

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    draw.text((margin, 20), title, fill=title_color, font=get_font(44))
    draw.text((margin, 85), line1, fill="black", font=get_font(30))
    draw.text((margin, 130), line2, fill="black", font=get_font(30))

    y = header
    canvas.paste(fit_panel(query_path, panel_w, panel_h), (margin, y))
    canvas.paste(fit_panel(ref_path, panel_w, panel_h), (2 * margin + panel_w, y))

    small = get_font(26)
    draw.text((margin, y + panel_h + 15), f"Query: {Path(query_path).name}"[:60],
              fill="black", font=small)
    draw.text((2 * margin + panel_w, y + panel_h + 15),
              f"Nearest reference: {Path(ref_path).name}"[:60], fill="black", font=small)

    canvas.save(out_path, dpi=(CASE_IMAGE_DPI, CASE_IMAGE_DPI))


def save_case_images(ver, cases, thr, folder, case_type):
    """
    case_type: "FAR" (forged accepted) or "FRR" (genuine rejected).
    The most confident mistakes come first. At most MAX_CASE_IMAGES are saved.
    """
    folder.mkdir(parents=True, exist_ok=True)

    if case_type == "FAR":
        title = "FAR CASE: forged signature accepted as GENUINE"
        color = (190, 30, 30)
        cases = sorted(cases, key=lambda r: r["distance"])
    else:
        title = "FRR CASE: genuine signature rejected as FORGED"
        color = (30, 70, 190)
        cases = sorted(cases, key=lambda r: -r["distance"])

    saved = 0

    for r in cases[:MAX_CASE_IMAGES]:
        near = ver.nearest_ref(r["_path"], r["_refs"])
        if near is None:
            continue

        ref_path, near_d = near

        line1 = (f"Writer: {r['writer']}   Type: {r['kind']}   "
                 f"Distance: {r['distance']:.4f}   Threshold: {r['threshold']:.4f}")
        line2 = (f"Confidence: {r['confidence_percent']}% ({r['confidence_level']})   "
                 f"Nearest reference distance: {near_d:.4f}")

        name = f"{saved + 1:03d}_{safe_name(r['writer'])}_{safe_name(Path(r['_path']).stem)}.png"

        try:
            make_case_image(r["_path"], ref_path, title, color, line1, line2, folder / name)
            saved += 1
        except Exception as exc:
            print(f"[WARN] could not save case image {name}: {exc}")

    return saved


# ============================================================
# VERIFICATION: MODES
# ============================================================

def run_verify_image(ver, out_dir, timer):
    query = ask_file("Query image path: ")
    print("Reference images (up to 3):")
    refs = ask_refs()

    with timer.stage("verification", count=1):
        ver.embed_paths([query] + refs)
        score = ver.score(query, refs)

    if score is None:
        sys.exit("[ERROR] Could not read the query image or the reference images.")

    thr = ver.threshold
    pct, level = confidence_of(score, thr)
    decision = "GENUINE" if score <= thr else "FORGED"
    near = ver.nearest_ref(query, refs)

    result = {
        "query": str(query),
        "references": [str(r) for r in refs],
        "distance": round(score, 5),
        "threshold": round(thr, 5),
        "threshold_source": "checkpoint",
        "decision": decision,
        "confidence_percent": pct,
        "confidence_level": level,
        "nearest_reference": str(near[0]) if near else "",
    }

    write_json(out_dir / "verification_single.json", result)

    print()
    print("=" * 70)
    print(f"Distance   : {score:.4f}")
    print(f"Threshold  : {thr:.4f} (checkpoint)")
    print(f"RESULT     : {decision}")
    print(f"Confidence : {pct}% ({level})")
    print(f"Saved      : {(out_dir / 'verification_single.json').resolve()}")
    print("=" * 70)


def verify_extracted(ver, results, crops_dir):
    """
    Verify the crops of an extraction run. Every cheque gets one result:
    the closest crop to the references decides.
    Decisions: GENUINE, FORGED, NO_SIGNATURE, NO_REFERENCE.
    """
    thr = ver.threshold
    records = list(results["cheques"].values())

    plan, todo = {}, []

    for rec in records:
        crops = []
        for s in rec.get("signatures", []):
            f = Path(crops_dir) / s.get("crop_file", "")
            if not s.get("fallback") and f.is_file():
                crops.append(f)

        refs = [Path(p) for p in rec.get("reference_files", []) if Path(p).is_file()]
        plan[rec.get("key", rec["filename"])] = (crops, refs)
        todo += crops + refs

    print(f"[info] embedding {len(set(map(str, todo)))} images...")
    ver.embed_paths(todo)

    counts = {"GENUINE": 0, "FORGED": 0, "NO_SIGNATURE": 0, "NO_REFERENCE": 0}
    rows = []

    for rec in records:
        key = rec.get("key", rec["filename"])
        crops, refs = plan[key]

        best_d, best_crop = None, None
        for c in crops:
            d = ver.score(c, refs) if refs else None
            if d is not None and (best_d is None or d < best_d):
                best_d, best_crop = d, c

        if not crops or (refs and best_d is None):
            decision = "NO_SIGNATURE"          # needs a manual check
        elif not refs:
            decision = "NO_REFERENCE"
        else:
            decision = "GENUINE" if best_d <= thr else "FORGED"

        pct, level = confidence_of(best_d, thr) if decision in ("GENUINE", "FORGED") else (None, "n/a")
        counts[decision] += 1

        rec["verification"] = {
            "distance": round(best_d, 5) if best_d is not None else "",
            "threshold": round(thr, 5),
            "threshold_source": "checkpoint",
            "refs_used": len(refs),
            "decision": decision,
            "confidence_percent": pct if pct is not None else "",
            "confidence_level": level,
            "best_crop": str(best_crop) if best_crop else "",
        }

        rows.append({
            "person": rec.get("person_id", ""),
            "cheque": rec.get("filename", ""),
            "crops": len(crops),
            "refs_used": len(refs),
            "distance": rec["verification"]["distance"],
            "threshold": round(thr, 5),
            "decision": decision,
            "confidence_percent": rec["verification"]["confidence_percent"],
            "confidence_level": level,
            "best_crop": rec["verification"]["best_crop"],
        })

    results["verification_summary"] = {
        "threshold": thr, "threshold_source": "checkpoint", **counts}

    print()
    print("=" * 70)
    print("VERIFICATION OF THE CROPS")
    print("=" * 70)
    print(f"Threshold      : {thr:.4f} (checkpoint)")
    for k, v in counts.items():
        print(f"{k:14s} : {v}")
    print("NO_SIGNATURE and NO_REFERENCE cheques need a manual check.")
    print("=" * 70)

    return rows


CHEQUE_COLUMNS = ["person", "cheque", "crops", "refs_used", "distance", "threshold",
                  "decision", "confidence_percent", "confidence_level", "best_crop"]


def run_verify_folder(ver, out_dir, timer):
    layout = ask_choice("Dataset type:", [
        "Labelled data   (writer folders with genuine / forged, optional ref)",
        "Unlabelled data (reference folder + query folder, one sub-folder per writer)",
    ])

    labelled = layout == 1

    if labelled:
        root = ask_dir("FULL path of the dataset folder: ")
        writers = scan_labelled(root)

        if not writers:
            sys.exit("[ERROR] No writer folders with genuine images were found.")

        print(f"[info] {len(writers)} writers | "
              f"genuine queries {sum(len(w['genuine']) for w in writers)} | "
              f"forged {sum(len(w['forged']) for w in writers)}")

        units = build_labelled_units(writers)
    else:
        ref_dir = ask_dir("FULL path of the reference folder: ")
        query_dir = ask_dir("FULL path of the query folder: ")
        units = build_unlabelled_units(ref_dir, query_dir)

    if not units:
        sys.exit("[ERROR] Nothing to verify.")

    with timer.stage("verification (scoring)", count=sum(len(u["items"]) for u in units)):
        rows = score_units(ver, units)

    if not rows:
        sys.exit("[ERROR] No image could be scored.")

    thr = ver.threshold
    apply_decisions(rows, thr, labelled)

    write_rows(out_dir / "verification_results.csv", RESULT_COLUMNS, rows)

    summary = {"layout": "labelled" if labelled else "unlabelled",
               "threshold": thr, "threshold_source": "checkpoint",
               "total_queries": len(rows)}

    print()
    print("=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    print(f"Queries    : {len(rows)}")
    print(f"Threshold  : {thr:.4f} (checkpoint)")

    if labelled:
        scores = np.array([r["distance"] for r in rows])
        kinds = np.array([r["kind"] for r in rows])
        labels = np.array([1 if k == "genuine" else 0 for k in kinds])

        m = metrics_at(scores, labels, kinds, thr)
        summary["metrics"] = m

        far_cases = [r for r in rows if r["kind"] != "genuine" and r["decision"] == "GENUINE"]
        frr_cases = [r for r in rows if r["kind"] == "genuine" and r["decision"] == "FORGED"]

        write_rows(out_dir / "far_cases.csv", RESULT_COLUMNS, far_cases)
        write_rows(out_dir / "frr_cases.csv", RESULT_COLUMNS, frr_cases)

        with timer.stage("FAR/FRR case images"):
            far_saved = save_case_images(ver, far_cases, thr, out_dir / "far_cases", "FAR")
            frr_saved = save_case_images(ver, frr_cases, thr, out_dir / "frr_cases", "FRR")

        print(f"Accuracy   : {m['accuracy'] * 100:.2f}%")
        print(f"FAR        : {m['FAR'] * 100:.2f}%   (forged accepted)")
        print(f"FRR        : {m['FRR'] * 100:.2f}%   (genuine rejected)")
        print(f"EER        : {m['EER'] * 100:.2f}%   (does not depend on the threshold)")
        if "FAR_skilled" in m:
            print(f"FAR skilled: {m['FAR_skilled'] * 100:.2f}%")
        if "FAR_random" in m:
            print(f"FAR random : {m['FAR_random'] * 100:.2f}%")
        print(f"FAR cases  : {len(far_cases)} | images saved: {far_saved} -> {(out_dir / 'far_cases').resolve()}")
        print(f"FRR cases  : {len(frr_cases)} | images saved: {frr_saved} -> {(out_dir / 'frr_cases').resolve()}")

        summary["far_cases"] = len(far_cases)
        summary["frr_cases"] = len(frr_cases)
    else:
        genuine = sum(1 for r in rows if r["decision"] == "GENUINE")
        summary["accepted_genuine"] = genuine
        summary["rejected_forged"] = len(rows) - genuine
        print(f"GENUINE    : {genuine} | FORGED: {len(rows) - genuine}")

    write_json(out_dir / "verification_summary.json", summary)

    print(f"CSV        : {(out_dir / 'verification_results.csv').resolve()}")
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def get_ckpt_path():
    if DINO_CHECKPOINT_PATH is not None:
        if not DINO_CHECKPOINT_PATH.is_file():
            sys.exit(f"[ERROR] dino_checkpoint_path in config.json does not exist: "
                     f"{DINO_CHECKPOINT_PATH}")
        print(f"[info] DINOv3 checkpoint (config.json): {DINO_CHECKPOINT_PATH}")
        return DINO_CHECKPOINT_PATH
    return ask_file("Path of best.pt (DINOv3 checkpoint): ")


def get_dino_token():
    return hf_login() if DINOV3_CONFIG_SOURCE == "huggingface" else None


def get_gemma_path():
    if GEMMA_MODEL_PATH:
        path = clean_path(GEMMA_MODEL_PATH)
    else:
        path = ask_dir("FULL path of the Gemma 4 12B model folder: ")

    if not path.is_dir():
        sys.exit(f"[ERROR] Model folder is missing: {path}")

    return path


def main():
    load_app_config()

    print()
    print("=" * 70)
    print("CHEQUE SIGNATURE PIPELINE")
    print("=" * 70)

    mode = ask_choice(
        "Select mode:",
        ["Extraction                 (Gemma 4: find and crop the signature)",
         "Verification               (DINOv3: genuine or forged)",
         "Extraction + Verification"],
    )

    default_out = Path.cwd() / "Result"
    value = input(f"\nOutput folder [default: {default_out}]: ").strip()
    out_dir = clean_path(value) if value else default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    device = detect_device()

    # ---------------- MODE 1: EXTRACTION ----------------
    if mode == 1:
        items, with_ref = collect_items(dino_refs=False)
        model_path = get_gemma_path()

        print(f"\n[info] cheques: {len(items)} | "
              f"profile: {'reference' if with_ref else 'plain'}")

        timer = RunTimer("Extraction")

        with timer.stage("Gemma loading"):
            processor, model = load_gemma(model_path, device)

        with timer.stage("extraction", count=len(items)):
            run_extraction(processor, model, items, with_ref, out_dir, model_path, device)

        timer.report(out_dir, "extraction")
        return

    # ---------------- MODE 2: VERIFICATION ----------------
    if mode == 2:
        timer = RunTimer("Verification")

        ckpt = get_ckpt_path()

        with timer.stage("DINOv3 loading"):
            ver = Verifier(ckpt, device, get_dino_token())

        kind = ask_choice("Verification input:",
                          ["Image mode  (1 query + up to 3 references)",
                           "Folder mode"])

        if kind == 1:
            run_verify_image(ver, out_dir, timer)
        else:
            run_verify_folder(ver, out_dir, timer)

        timer.report(out_dir, "verification")
        return

    # ---------------- MODE 3: EXTRACTION + VERIFICATION ----------------
    items, with_ref = collect_items(dino_refs=True)
    model_path = get_gemma_path()
    ckpt = get_ckpt_path()

    timer = RunTimer("Extraction + Verification")

    # Load the checkpoint on the CPU first: a missing threshold is found before the long run.
    with timer.stage("DINOv3 loading"):
        ver = Verifier(ckpt, torch.device("cpu"), get_dino_token())

    print(f"\n[info] cheques: {len(items)} | "
          f"Gemma profile: {'reference' if with_ref else 'plain'}")

    with timer.stage("Gemma loading"):
        processor, model = load_gemma(model_path, device)

    with timer.stage("extraction", count=len(items)):
        results = run_extraction(processor, model, items, with_ref, out_dir, model_path, device)

    # free Gemma before DINOv3 moves to the GPU
    del model, processor
    cleanup()

    with timer.stage("verification", count=len(items)):
        ver.set_device(device)
        rows = verify_extracted(ver, results, out_dir)

    save_extraction(out_dir, results)
    write_rows(out_dir / "verification_cheques.csv", CHEQUE_COLUMNS, rows)

    print(f"All results : {(out_dir / 'all_results.csv').resolve()}")
    print(f"Verification: {(out_dir / 'verification_cheques.csv').resolve()}")

    timer.report(out_dir, "extraction_verification")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOPPED] Progress has been saved.")
        sys.exit(1)
