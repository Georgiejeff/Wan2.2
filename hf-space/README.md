---
title: AITRILL Wan 2.2 Engine
emoji: 🎬
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# AITRILL — Wan 2.2 inference prototype

Gradio Space for testing the Wan 2.2 TI2V-5B Diffusers model with text-to-video and image-to-video.

## Hardware

Select **ZeroGPU** in Space Settings. This prototype is configured for short test clips and a maximum 180-second GPU allocation. It is not a production multi-user service.

## Notes

- Model: Wan-AI/Wan2.2-TI2V-5B-Diffusers
- Text-to-video and image-to-video share the TI2V-5B pipeline.
- First startup downloads model weights and can take a while.
- Free ZeroGPU usage is quota-limited. Generation may time out; no paid hardware is configured.
- Keep the Space private if it is intended only for AITRILL's backend.
