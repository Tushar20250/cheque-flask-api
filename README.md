# Cheque Signature API

A Flask REST API that finds a signature on a cheque image and checks if it is genuine or forged.

- **Extraction:** Gemma 4 12B-it finds the signature and crops it.
- **Verification:** DINOv3 (`best.pt`) compares the signature with 1-3 reference signatures.

## Files

| File | Purpose |
|------|---------|
| `cheque_flask_api.py` | Flask API (3 POST endpoints and a health check) |
| `cheque_signature_pipeline.py` | Core pipeline (models, extraction, verification). Also works as a command line tool |
| `config.json` | Your local settings (not in the repo, see below) |

> The API imports `cheque_signature_pipeline` (or `cheque_signature_pipeline_offline`). Keep this file name and keep both scripts in the same folder.

## Setup

```
pip install flask pillow numpy torch torchvision transformers opencv-python huggingface_hub waitress
```

Create `config.json` in the same folder:

```json
{
  "gemma_model_path": "path/to/gemma-4-12b-it",
  "dino_checkpoint_path": "path/to/best.pt",
  "dinov3_config_source": "checkpoint",
  "device_mode": "auto",
  "use_4bit": false,
  "hf_token": "",
  "api": {
    "host": "0.0.0.0",
    "port": 8000,
    "api_key": "",
    "preload_models": true,
    "dino_device": "same",
    "max_request_mb": 40,
    "max_pending_requests": 10
  }
}
```

Do not upload `config.json`, model files or `best.pt` to GitHub.

## Run

```
python cheque_flask_api.py
```

Use **one worker process only**. The models are loaded once and cannot be shared between processes.

If `api_key` is set, send it in the header `X-API-Key`.

## Endpoints

All POST endpoints use JSON. Images are base64 strings.

| Method | Path | What it does |
|--------|------|--------------|
| GET | `/health` | Service and model status |
| POST | `/extract-signature` | Find and crop the signature |
| POST | `/verify-signature` | Compare a cropped signature with references |
| POST | `/extract-verify` | Extract and verify in one call |

### `/extract-signature`

Request:

```json
{
  "image_name": "cheque1.tif",
  "image_base64": "...",
  "page_no": 1,
  "ref_image_base64": "...",
  "coordinates": {"left": 0.55, "top": 0.45, "right": 1.0, "bottom": 0.90}
}
```

`ref_image_base64` and `coordinates` are optional.

Response:

```json
{
  "image_name": "cheque1.tif",
  "signatures": [
    {
      "coordinates": {"x1": 0, "y1": 0, "x2": 0, "y2": 0},
      "coordinates_normalized_yxyx_0_1000": [0, 0, 0, 0],
      "image_base64": "<cropped signature, BMP>"
    }
  ]
}
```

An empty `signatures` list means no signature was found.

### `/verify-signature`

Request: `image_name`, `image_base64` (cropped signature), `ref_images_base64` (1 to 3 images).

Response: `{"image_name", "matching", "confidence_percent"}`

### `/extract-verify`

Request: `image_name`, `image_base64`, `page_no`, `ref_images_base64` (1 to 3 images), `coordinates` (optional).

Response: `{"image_name", "matching", "confidence_percent", "coordinates"}`

## Result values

- `matching`: `true` = genuine, `false` = forged, `null` = nothing to verify (no signature found).
- `confidence_percent`: how far the distance is from the threshold saved in `best.pt`. It is **not** a probability.

## Page number

`page_no` is the image or TIFF frame number (1 is the first).

- Single image (PNG, JPEG, BMP, one-page TIFF): the image is used for any `page_no`.
- Multipage TIFF: `page_no` must be between 1 and the number of frames. Otherwise the API returns `PAGE_OUT_OF_RANGE`.

## Custom search area

`coordinates` limits the search to part of the page. Values are fractions of the page (0 to 1).

- All four keys (`left`, `top`, `right`, `bottom`) are required.
- `left` must be smaller than `right`, and `top` smaller than `bottom`.
- If given, only this area is searched and the fixed-area fallback is off.

## Errors

Errors return an HTTP status and this body:

```json
{"error": {"code": "BAD_COORDINATES", "message": "..."}}
```

| Code | Status | Meaning |
|------|--------|---------|
| `BAD_JSON`, `BAD_BASE64`, `BAD_IMAGE`, `BAD_PAGE`, `BAD_COORDINATES` | 400 | Invalid request |
| `PAGE_OUT_OF_RANGE` | 400 | `page_no` is bigger than the TIFF frame count |
| `NO_REFERENCE`, `TOO_MANY_REFERENCES` | 400 | Send 1 to 3 reference images |
| `UNAUTHORIZED` | 401 | Wrong or missing API key |
| `PAYLOAD_TOO_LARGE` | 413 | Request is bigger than `max_request_mb` |
| `BUSY` | 429 | Too many pending requests |
| `EXTRACTION_FAILED`, `VERIFICATION_FAILED` | 500 | Processing failed |
| `MODEL_ERROR` | 503 | A model could not be loaded |

## Example (curl)

```
curl -X POST http://localhost:8000/extract-verify \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-key" \
  -d @request.json
```

## Use the pipeline from the command line

```
python cheque_signature_pipeline.py
```

Menu: 1. Extraction, 2. Verification, 3. Extraction + Verification.
