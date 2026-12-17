import tempfile

import gradio as gr
import spaces
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

# ZeroGPU supports CUDA emulation during Space startup. Keep model placement
# at module scope, as required by the ZeroGPU runtime.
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


@spaces.GPU(duration=180)
def generate_video(prompt, image, steps, seed):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Enter a prompt before generating.")

    generator = torch.Generator(device="cuda").manual_seed(int(seed))
    kwargs = {
        "prompt": prompt,
        "height": 704,
        "width": 1280,
        "num_frames": 49,
        "num_inference_steps": int(steps),
        "guidance_scale": 5.0,
        "generator": generator,
    }

    # Supplying a reference image switches the unified TI2V pipeline
    # into image-to-video mode.
    if image is not None:
        kwargs["image"] = image

    result = pipe(**kwargs)
    frames = result.frames[0]

    output_path = tempfile.NamedTemporaryFile(
        suffix=".mp4", delete=False
    ).name
    export_to_video(frames, output_path, fps=24)
    return output_path


with gr.Blocks(title="AITRILL — Wan 2.2 Engine") as demo:
    gr.Markdown(
        "# AITRILL · Wan 2.2 Engine\n"
        "Short-clip prototype · Text-to-video and image-to-video"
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
        steps = gr.Slider(
            minimum=10, maximum=30, value=20, step=1,
            label="Inference steps",
        )
        seed = gr.Number(value=42, precision=0, label="Seed")
    run = gr.Button("Generate video", variant="primary")
    output = gr.Video(label="Generated video")

    run.click(
        fn=generate_video,
        inputs=[prompt, image, steps, seed],
        outputs=output,
    )

demo.queue(max_size=2).launch()
