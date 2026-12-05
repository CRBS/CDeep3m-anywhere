# CDeep3M-anywhere workflow (high level)

2026-12-04

![Workflow](workflow.png)

1. **Fetch remote data**: EM images, labels (for training) and pre-trained models from the CDeep3M model zoo
   (`tools/modelDownload.sh`).
2. **Preprocess (fit to model)**: 8-bit, shrink to the model's pixel size, enhance (`tools/prepare_for_model.py`).
   Training and prediction must use the same preprocessing.
3. **Train** (PyTorch trainer, see [docs/TRAINING.md](../../TRAINING.md)) or start from a pre-trained model.
4. **Convert to ncnn** (`ncnn/convert_model.sh`).
5. **Predict** on CPU or a Vulkan GPU; the result is the segmentation output.

The diagram's source is [workflow.mmd](workflow.mmd) (Mermaid). To change the diagram, edit that file and
regenerate the PNG with the command in its header.
