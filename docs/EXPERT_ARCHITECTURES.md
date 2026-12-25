# Unimodal Expert Model Architectures

## 1. Unified Expert Contract
Every standalone expert in `src/models/` accepts modality-specific inputs and exposes:
- `extract_features(x) -> Tensor[B, 128]`: Unified latent representation prepared for cross-modal fusion.
- `forward(x) -> Tuple[Tensor[B, 2], Tensor[B, 128]]`: Supervised diagnostic logits plus latent embedding.
- `get_target_cam_layer() -> nn.Module` (vision models): Target convolutional/patch stage for Grad-CAM / Grad-CAM++ hooks.

## 2. Configurable Vision Backbones (`src/models/vision/backbones.py`)
Configured via `experts.<modality>.backbone` in `configs/models.yaml` (`supported_vision_backbones`):
- `lightweight`: Default depthwise-separable `LightweightVisionEncoder` (`MammographyClassifier`, `UltrasoundClassifier`, `HistopathologyClassifier`, `MRIClassifier`).
- `efficientnet`: MBConv inverted residual stages with Squeeze-and-Excitation channel attention.
- `resnet`: 3x3 residual basic blocks with projection downsampling shortcuts.
- `convnext`: 7x7 depthwise convolutions with GroupNorm and GELU inverted bottlenecks.
- `densenet`: Feature-concatenating dense stages with 1x1 transition compression.
- `mobilenet`: Depthwise-separable MBConv blocks without SE overhead.
- `vit`: Patch-16 linear projection + `TransformerEncoder` sequence modeling.

## 3. Tabular & Omics Expert Networks
- **Clinical (`ClinicalDiagnosticMLP`, `30 -> 128`):** LayerNorm + ResidualMLP blocks (`[128, 64, 32]`) over standardized WBCD FNA predictors (`43,490` parameters).
- **EHR (`EHRExpertMLP`, `33 -> 128`):** Pre-norm residual dense trunk over imputed/encoded BRCA clinical biomarkers and tumor staging variables (`61,826` parameters).
- **Genomic (`GenomicExpertNetwork`, `54,675 -> 128`):** High-dimensional projection bottleneck (`54,675 -> 256 -> 128`), residual dense compression, and binary + 6-class PAM50 auxiliary classification head (`14,107,080` parameters).
