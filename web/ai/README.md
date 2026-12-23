# Inpainting model and runtime

The demo's "AI" edges run MI-GAN's ONNX pipeline (`migan_pipeline_v2.onnx`, from [huggingface.co/andraniksargsyan/migan](https://huggingface.co/andraniksargsyan/migan)) through ONNX Runtime Web 1.31.1. Neither is in the repository: `web/ai.sh` downloads the model, checks its SHA-256, and copies the runtime from `web/node_modules` into `web/dist/ai/`, with these licences.

| File | Licence of |
| --- | --- |
| `MI-GAN-LICENSE.txt` | MI-GAN's code and weights, [github.com/Picsart-AI-Research/MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) (`LICENSE` and `LICENSE-WEIGHTS` there are the same MIT text) |
| `onnxruntime-LICENSE.txt` | ONNX Runtime, [github.com/microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) at v1.31.1 (MIT) |
