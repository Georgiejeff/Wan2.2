# API reference

## GET /health

Returns service state, CUDA availability, GPU name, checkpoint presence, and model identifier.

## POST /v1/generations/text

JSON body:

- `prompt` (required, 3–4000 characters)
- `size`: `1280*704` (default) or `704*1280`
- `frame_num`: 4n+1, default 121

Header: `X-API-Key` when `WAN_API_KEY` is configured.

## POST /v1/generations/image

Multipart form upload:

- `image`: PNG/JPEG/WEBP/BMP, max 20 MB by default
- `prompt`: required query parameter
- `size`: supported TI2V orientation
- `frame_num`: 4n+1

## GET /v1/generations/{job_id}

Returns queued/running/completed/failed status and, on success, an `output_url`. Failed jobs include a bounded error tail for debugging.
