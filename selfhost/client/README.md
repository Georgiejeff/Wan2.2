# AITRILL platform integration

Use `client/wanClient.ts` from your **server-side** application routes/actions. It keeps the Wan API key out of browser JavaScript and provides text-to-video, image-to-video, job polling, and authenticated MP4 download helpers.

## Environment

Set these on your platform's backend only:

```env
WAN_API_URL=https://YOUR_GPU_WORKER_HOST
WAN_API_KEY=your-long-random-server-secret
```

Do not prefix the key with `VITE_`, `NEXT_PUBLIC_`, or any public-client variable prefix.

## Server-side usage

```ts
import { createWanClient } from "./wanClient";

const wan = createWanClient({
  baseUrl: process.env.WAN_API_URL!,
  apiKey: process.env.WAN_API_KEY!,
});

// Text-to-video
const job = await wan.createTextGeneration({
  prompt: "A cinematic aerial shot over a futuristic coastal city at sunrise",
  size: "1280*704",
  frame_num: 121,
});

// Image-to-video: pass a server-received File/Blob
const imageJob = await wan.createImageGeneration({
  prompt: "The subject turns slowly toward the camera",
  image: uploadedImage,
  filename: "reference.png",
});

// Poll from your backend; persist job IDs in your own database.
const status = await wan.getGeneration(job.job_id);

// Once completed, proxy or stream this authenticated response to the signed-in user.
const videoResponse = await wan.downloadVideo(job.job_id);
```

## Platform responsibilities

- Authenticate AITRILL users with your own session/JWT and authorize each job against its owner.
- Call this adapter only from trusted server routes. Never send the Wan API key to the browser.
- Persist `job_id`, owner ID, prompt, status, and timestamps in your database.
- Poll the status endpoint from a background worker or server action; do not hold a browser request open during generation.
- Proxy the MP4 response from your server after checking that the signed-in user owns the job.
- Apply per-user quotas, rate limits, upload limits, and retention policies before public launch.

The adapter is a secure integration layer, not a substitute for AITRILL's user database or admin dashboard. The GPU API still needs to be deployed on a CUDA worker with the model checkpoint installed.
