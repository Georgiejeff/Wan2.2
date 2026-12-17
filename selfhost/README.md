# Wan2.2 self-hosted inference API (RunPod)

This folder adds a small HTTP service around the repository's **official Wan2.2 TI2V-5B inference entry point**. It does not replace, patch, or fork the model implementation.

## Supported generation

- Text-to-video: `POST /v1/generations/text`
- Image-to-video: `POST /v1/generations/image`
- Job status and output URL: `GET /v1/generations/{job_id}`
- Worker health: `GET /health`

TI2V-5B handles both text-only and image-conditioned generation. This wrapper intentionally targets the 5B model; it does not expose the separate 14B T2V/I2V pipelines.

## Model files

Download the official checkpoint from [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). The checkpoint directory must contain the files expected by the upstream config, including the TI2V transformer weights, `Wan2.2_VAE.pth`, and `models_t5_umt5-xxl-enc-bf16.pth`.

Example on the GPU worker (install the Hugging Face CLI first):

```bash
pip install -U "huggingface_hub[cli]"
hf download Wan-AI/Wan2.2-TI2V-5B --local-dir /workspace/models/Wan2.2-TI2V-5B
```

If the repository is gated or rate-limited, authenticate with a Hugging Face token that has access to the model. Do not put that token in source control.

## RunPod deployment

1. Create a **GPU Pod** in RunPod with a CUDA-compatible NVIDIA GPU. The 5B model is the smaller official Wan2.2 option; use a high-memory GPU (24 GB VRAM or more is a practical starting point, not a guarantee). Larger VRAM and sufficient host RAM improve reliability.
2. Attach persistent storage and mount it at `/workspace/models`. Model weights are large; keep them on persistent storage so they are not downloaded for every new container.
3. Build this image from the repository root, or use the equivalent Docker build in your own CI:

   ```bash
   docker build -f selfhost/Dockerfile -t wan22-selfhost .
   ```

4. Start the container with port `8000` exposed. Configure `WAN_API_KEY` as a secret environment variable and set `WAN_CHECKPOINT_DIR=/workspace/models/Wan2.2-TI2V-5B`.
5. Download the checkpoint into the persistent volume once, then restart the API container if needed.
6. Verify `GET /health` reports `gpu_available: true` and `checkpoint_present: true`.

RunPod GPU Pods are billed while allocated/running according to your RunPod plan. This repository change does **not** create a Pod or start billing.

## Local Docker run (GPU host only)

```bash
docker run --gpus all --rm \
  -p 8000:8000 \
  -e WAN_API_KEY="change-this-secret" \
  -v /path/to/models:/workspace/models \
  -v /path/to/outputs:/workspace/outputs \
  wan22-selfhost
```

## API examples

Text-to-video:

```bash
curl -X POST http://YOUR_HOST:8000/v1/generations/text \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change-this-secret" \
  -d '{"prompt":"A cinematic night-time street in Lagos, rain reflections, slow tracking shot","size":"1280*704","frame_num":121}'
```

Image-to-video:

```bash
curl -X POST "http://YOUR_HOST:8000/v1/generations/image?prompt=The%20subject%20turns%20towards%20the%20camera&size=1280%2A704&frame_num=121" \
  -H "X-API-Key: change-this-secret" \
  -F "image=@reference.jpg"
```

Both generation endpoints return a `job_id`. Poll its status:

```bash
curl http://YOUR_HOST:8000/v1/generations/JOB_ID -H "X-API-Key: change-this-secret"
```

When complete, the response contains an `output_url` under `/v1/outputs/`. Video downloads also require the `X-API-Key` header; browser clients should fetch the MP4 with that header and create a temporary object URL for playback/download.

## Important operational notes

- The API uses an in-memory job registry and a single-process background task. Jobs/status are lost if the container restarts; use a persistent queue/database before multi-worker or production deployment.
- Only one generation runs at a time per container to avoid competing for GPU memory.
- Configure TLS/reverse proxy, a strong API key, private output storage, rate limiting, and cleanup/retention before exposing it publicly.
- The first request may take a long time because model loading and video inference are GPU-intensive.
- The user's Intel UHD 620 is not a supported inference target for this model. Run inference on an NVIDIA GPU worker and call this API from the website.
- This wrapper is an initial deployable integration, not a claim that a RunPod Pod has already been launched or that GPU inference has been tested.


## AITRILL website

The API container now also serves the responsive AITRILL web studio at `/`. It includes account registration/sign-in, text-to-video, image-to-video, generation status, per-account generation history, MP4 playback/download, and a basic administrator user list.

Set these additional environment variables on the GPU worker:

```env
WAN_API_KEY=<long-random-api-secret>
AITRILL_SESSION_SECRET=<different-long-random-session-secret>
AITRILL_ADMIN_EMAIL=admin@example.com
AITRILL_ADMIN_PASSWORD=<strong-bootstrap-password>
```

Use a unique random `AITRILL_SESSION_SECRET` (at least 32 random bytes). Register the configured administrator email using the bootstrap password; other registrations receive the regular user role. Serve the site over HTTPS because the session cookie is Secure. Keep the database path and output/model directories on persistent storage; the default SQLite database path is `/workspace/aitrill.sqlite3`.

The website is served by the same FastAPI process and uses same-origin, HttpOnly session cookies. The Wan API key remains server-side. User accounts and job ownership are persisted in SQLite. The current in-memory inference job registry still means active job status can be lost on API restart; use a durable queue and database-backed job state before scaling to multiple workers.

**Runtime requirement:** this is a real website wired to the Wan2.2 inference entry point, but it cannot render videos until the container is running on a compatible NVIDIA CUDA GPU with the official model checkpoint mounted. A website deployment without that worker will show a clear worker-unavailable message rather than fake a generated result.
