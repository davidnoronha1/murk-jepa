# Credits

## Data

- **SEALOC** seafloor imagery, navigation and stereo calibration: CC BY 4.0, DOI [10.11582/2026.QRO1LF3Z](https://doi.org/10.11582/2026.QRO1LF3Z), project page https://sealoc.github.io/sealoc/.
  The frames in `site/samples/` are resized to 448×336 from site `qdch0ftq`. The depth maps there are derived from SEALOC stereo (SGBM) and, for `*.fused.u16`, densified with Depth Anything V2 Small. Every render in `docs/media/`, `site/media/` and `reports/` is derived from these frames.
- **FLSea-VI** and **SAUVC** are used only by the training and evaluation scripts. They are not redistributed here. Check their own terms.

## Models

- **Depth Anything V2 Small** (Apache-2.0) is the distillation teacher, fetched from Hugging Face at runtime.
- **DINOv2** weights (Apache-2.0) are fetched through timm at runtime.
- The exported students in `site/models/` were trained in this repository and are released under its MIT licence.

## Software used by the demo page

- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT), loaded from jsDelivr.
- [three.js](https://github.com/mrdoob/three.js) (MIT), loaded from jsDelivr.
- The turbo colormap polynomial in `site/app.js` follows Anton Mikhailov's Turbo colormap (Apache-2.0).
