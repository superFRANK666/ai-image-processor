## Unreleased

- Export self-contained static or animated GLB and glTF files with vertex colours, normalized normals and rotation tracks.
- Keep the exact rendered mesh with its preview, clip it to the subject, preserve proportions and reduce depth spikes at mask boundaries.
- Scrub the preview, save a PNG frame and cancel rendering or encoding. Fix GIF timing and verify videos before replacing a destination.
- Add a session-only choice of automatic, rules-only or offline Qwen grading and report the active backend.
- Validate language model output before rendering, allow cancellation and preserve edits when explicit inference fails.
- Check warm and cool directions with a standalone Qwen probe and avoid loading a second copy during desktop checks.
- Add offline SAM 2 for still photos with point, box and freehand selection and a separate on-device probe.
- Switch between distinct scored outlines without another model call. Preserve the last good mask on failure.
- Correct strided MPS pooling in the SAM 2 encoder and support both OpenCV coordinate layouts for freehand selection.
- Fit cutout controls on shorter displays and verify optional SAM 2 and Qwen snapshots using pinned revisions and SHA-256.
- Add a model-free desktop mode that preserves existing semantic indexes and still supports traditional image processing.
- Enforce serial OpenCV execution in low-memory mode on Apple GCD and report actual thread counts in diagnostics and benchmarks.
- Defer optional 3D libraries until rendering or export. Explain decoder pixel limit failures without disabling Pillow's protections.
- Filter the library by dominant colour, orientation and tone, optionally combined with names or text prompts.
- Keep traditional and semantic vectors separate, use the same ranking in memory and on disk and avoid overwriting failed rebuilds.
- Fix inaccurate unpadded multilingual queries on Apple MPS and verify retrieval with real CPU and GPU checks.
- Load MiniLM on demand, cache normalized style vectors and respect multiple adjustment directions in a single command.
- Vectorize texture extraction and seed palette clustering deterministically.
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
