## Unreleased

- Inspect local model files and run camera inference on a synthetic scene from the desktop or `ai-image-models`.
- Pin the three retrieval and text encoders, resume interrupted transfers and serialize concurrent installers.
- Support read-only package installations, per-user library storage and custom model directories.
- Grade the subject and background independently with two synchronized strip renderers, adjustable strengths and hold-to-compare preview.
- Jump between grading steps, recover saved adjustments and replay evicted frames from the original under a fixed cache budget.
- Preserve alpha during editing and compare both sides against the same checkerboard.
- Import same-size grayscale or alpha masks, preserve soft edges and reuse them in 3D without loading MobileSAM.
- Fix orientation and scaling for rotated TIFFs and share static image decoding between single and batch export.
- Refine a local subject selection with brushes, feathering and edge colour cleanup.
- Export transparent cutouts, masks or new backgrounds and share the edited selection with the 3D workflow.
- Limit CPU GrabCut resolution and composite the selection overlay at display size.
- Edit a master tone curve over a sampled luminance or RGB histogram.
- Save local recipes, share versioned JSON, and reproduce grain consistently across renders.
- Export photos from folders and the library with a preview, progress, cancellation and retry.
- Use the same non-overwriting export engine from the `ai-image-batch` command.

## v1.0.0 - Initial Release

- Initial public release of AI Image Processor
- Core features:
  - Natural-language color grading
  - Image retrieval and indexing
  - 3D generation from images
- Desktop UI built with PySide6
