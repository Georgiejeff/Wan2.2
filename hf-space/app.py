import tempfile
from pathlib import Path

import gradio as gr
import spaces
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
HEIGHT = 704
WIDTH = 1280
FPS = 24

# Load weights when the Space starts. ZeroGPU provides the CUDA device
# during the decorated generation call.
vae = AutoencoderKLWan.from_pretrained(
    MODEL_ID,
    subfolder="vae",
    torch_dtype=torch.float32,
)
pipe = WanPipeline.from_pretrained(
    MODEL_ID,
    vae=vae,
    torch_dtype=torch.bfloat16,
)
pipe.to("cuda")


@spaces.GPU(duration=300)
def generate_video(prompt, image, duration_seconds, steps, seed):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Enter a scene prompt first.")

    # Wan uses 4n+1 frame counts. 49, 73 and 121 frames are
    # approximately 2, 3 and 5 seconds at 24 fps.
    frame_counts = {2: 49, 3: 73, 5: 121}
    num_frames = frame_counts[int(duration_seconds)]

    generator = torch.Generator(device="cuda").manual_seed(int(seed))
    kwargs = {
        "prompt": prompt,
        "height": HEIGHT,
        "width": WIDTH,
        "num_frames": num_frames,
        "num_inference_steps": int(steps),
        "guidance_scale": 5.0,
        "generator": generator,
    }

    if image is not None:
        kwargs["image"] = image

    try:
        result = pipe(**kwargs)
        output_path = tempfile.NamedTemporaryFile(
            suffix=".mp4", delete=False
        ).name
        export_to_video(result.frames[0], output_path, fps=FPS)
        return output_path
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error(
            "The available GPU ran out of memory. Try a shorter clip "
            "or fewer inference steps."
        ) from exc
    except Exception as exc:
        raise gr.Error(f"Generation failed: {exc}") from exc


with gr.Blocks(title="AITRILL — Wan 2.2 Engine") as demo:
    gr.Markdown(
        "# AITRILL · Wan 2.2 Engine\n"
        "Experimental text-to-video and image-to-video backend. "
        "GPU quota and runtime limits apply."
    )
    prompt = gr.Textbox(
        label="Scene prompt",
        placeholder="A cinematic tracking shot through a rainy neon city...",
        lines=4,
    )
    image = gr.Image(
        label="Reference image (optional — enables image-to-video)",
        type="pil",
    )
    with gr.Row():
        duration = gr.Dropdown(
            choices=[2, 3, 5],
            value=2,
            label="Clip duration (seconds)",
        )
        steps = gr.Slider(
            minimum=8,
            maximum=30,
            value=12,
            step=1,
            label="Inference steps",
        )
        seed = gr.Number(value=42, precision=0, label="Seed")
    run = gr.Button("Generate video", variant="primary")
    output = gr.Video(label="Generated video")

    run.click(
        fn=generate_video,
        inputs=[prompt, image, duration, steps, seed],
        outputs=output,
    )

demo.queue(max_size=1).launch()
