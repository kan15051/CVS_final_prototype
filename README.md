# Physics QA prototype

Ask a physics question about a video or image using a known physical reference. The app supports QuantiPhy models and an independent geometric measurement pipeline.

## Folder layout

The app expects a `QuantiPhy` folder **next to** `prototype` (paths are set in `_paths.py`):

```
CVS_final_project/
├── prototype/        ← this repo
└── QuantiPhy/
    ├── qp/           ← code the app imports (backends, data, prompting)
    ├── configs/      ← one YAML per qp:* model (Qwen3.5-4B, Code-as-World 4B/9B, ...)
    ├── quantiphy_validation.csv
    └── data/validation/   ← validation videos (downloaded from Hugging Face by the app)
```

`qp/` and `configs/` are **not** in the public QuantiPhy repo, so cloning it is not enough.
Copy those folders from a teammate's checkout.

What works without it:

| `QuantiPhy/` folder                   | Models in the dropdown          | Inputs                                 |
| ------------------------------------- | ------------------------------- | -------------------------------------- |
| Missing                               | `stub`, `Frame geometry`        | Upload my own                          |
| Present with `qp/` and `configs/`     | the above + every `qp:<name>`   | Upload my own + QuantiPhy validation   |

If the Qwen / Code-as-World models are missing from the dropdown, `QuantiPhy/configs/` was
not found. The app hides those models without showing an error. Running them also needs the
`quantiphy` conda env (torch, transformers, qwen-vl-utils, ...) and an NVIDIA GPU.

## Models

The model dropdown lists everything registered in `prototype/models/`:

| Name               | What it is                                                                                                                                       |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Frame geometry` | Automatically identifies objects named in the question and prior, then measures them from frame detections and applies the physical scale.       |
| `stub`           | No ML: echoes the first number in the prior. For testing the UI and as a template.                                                               |
| `qp:<name>`      | One per `QuantiPhy/configs/*.yaml` (Qwen3.5-4B, Code-as-World 4B/9B, ...), run through `qp.backends`. Add a YAML there and it shows up here. |

Pictures are fed to video models as a 2-frame clip of the same image (Qwen's video processor needs
an even number of frames), with a note in the prompt that it is a still image.

## Run

Clone the checkout as `prototype` and run these commands from its parent directory:

```sh
python -m pip install -r prototype/requirements.txt
python -m streamlit run prototype/app.py
```

`stub` repeats a number from the prior for checking the UI. `qp:<name>` entries use the existing sibling `QuantiPhy` integration and require its `qp` package, configurations, model dependencies and validation data. Geometry does not require that integration.

## GPU detector

For new uploads, **Frame geometry** needs actual detections from the GPU worker. Install the worker requirements in its GPU environment, then run from the checkout's parent:

```sh
python -m pip install -r prototype/requirements-geometry-worker.txt
python -m uvicorn prototype.models.frame_geometry.worker:app --host 127.0.0.1 --port 8000
```

Set `FRAME_GEOMETRY_TOKEN` to the same shared secret in the app and worker environments. Set `FRAME_GEOMETRY_URL` in the app environment to the worker's HTTPS `/detect` endpoint, or use loopback HTTP through an SSH tunnel. The worker loads pinned OWLv2 weights on its first request and retains them for later requests. A successful response can be cached under `FRAME_GEOMETRY_CACHE`; cache identity includes media content and ordered queries. No worker weights, private cache, access token or sample video is bundled in this repo.

## 1. Visible measurement evidence

**Measurement evidence** displays the original source frame beside the same frame with selected target/reference boxes. It exposes detector pixel coordinates, scores, timestamps, the reference measurement, physical scale, target quantity and unit conversion. Motion results also show retained track endpoints. Download the JSON record for the full inputs and selected observations. Box scores indicate object matching, not physical accuracy.

The short **Result explanation** describes the stored computation and depth source. When measurement is unavailable, the primary result hides the diagnostic fallback number. Fallbacks remain identified in the technical record. Raw QP generation does not itself provide this evidence; the optional independent check preserves the original QP answer.

## 2. Reference, depth and temporal calibration

Whole-object references reject degenerate, weak and boundary-touching boxes using a 1% boundary margin. Explicit left/right references are never silently replaced. Rejected candidates and reasons are visible and can be overlaid in gray. This boundary heuristic cannot establish that an interior detection is complete or semantically correct.

Two-instance questions use joint association, preserve initial left/right identity and flag ambiguous crossings or large gaps. Dynamic priors and targets use shared supported intervals, without extrapolating fits through unsupported gaps. Static sign separation with a walking-speed prior checks observed sign drift against the fixed-camera assumption.

Depth is radial distance from the camera and is bound to each selected instance. For example:

```text
Prior: height of person on the left = 1.8 m
Depth: distance_left_person = 10 m
       distance_right_person = 20 m
```

Projection uses axial Z/f after converting radial depth to camera coordinates. Compatible reference focal estimates can be combined; missing/ambiguous target depths and incompatible calibrations are unavailable. Timed depth interpolation stays within supplied support. Constant depth and assumed focal length are labeled explicitly. Without supplied depth, 2D scaling assumes comparable reference/target depth and an extent parallel to the image plane.

After a QP answer, **Check with frame geometry** computes an independent estimate without unloading the original model or changing its answer. Unit-compatible disagreement is a diagnostic, not confidence or ground-truth accuracy. Failed checks preserve the original.

## 3. MRA and ground-truth units

Ground truth includes the unit requested by the original dataset question, even when the editable question changes. Model values are converted to that unit before scoring. For example, `0.099 m` equals `9.9 cm`. Unsupported/incompatible units and unavailable measurements display no MRA and explain why.

MRA (Mean Relative Accuracy) is a 0-1 score; higher is better. It averages accuracy over 10 relative-error thresholds, using the existing QuantiPhy scoring formula. Its short description and the relative error are visible below the score without hovering.

## 4. Optional automatic reference and timing

For **Frame geometry > Upload my own**, leave Prior empty and enable **Find an automatic reference when Prior is empty**. The initial catalog assumes a standing person is **1.7 m** tall or a tennis ball is **0.067 m** across. These are unverified nominal-size hypotheses. The result is labeled **Estimated answer** with the chosen size and limitation visible. A measured prior takes precedence. Clipped, small, ambiguous, unsupported-shape, overlapping or inconsistent candidates are rejected. No eligible reference means no measured answer. The shape gate is a heuristic, not pose estimation. No metric depth map is inferred. The independent QP check offers the same opt-in mode when its prior is empty.

**Where the time went** separates model loading and answer execution. Geometry records detection acquisition, reference selection and solving; QP records preparation and generation. Latency includes loading and excludes page rendering. Repeated QP requests can reuse prepared host-memory frames through a content/configuration-keyed cache (2 entries / 64 MiB maximum). Frames and metadata are copied before use; oversized/device buffers bypass the cache. Generated answers are recomputed, and temporal sampling is unchanged. This avoids repeated preparation but does not guarantee a reduction in total model inference latency.

## Verification and limits

Run from the checkout's parent directory:

```sh
python -m unittest discover -s prototype/tests -q
```

Tests use self-contained synthetic detections and controlled backend contracts. They do not require private media, detection caches or model downloads.

Whole-box calibration does not support `ruler calibre = 1 cm`: tick spacing is different from ruler length. No learned depth model or automatic ruler-tick recognition is added. Accuracy against the original wood/sign benchmark GT values of 9.9 cm or 4.77 m has not been validated for this change. Real GPU/VLM latency must be evaluated with the intended hardware, weights and media.

The detector, parser and solver are adapted from [quantiphy-geo-vlm](https://github.com/kuotunyu/quantiphy-geo-vlm/tree/f71a046b61f6e396bf4066f4567e571eaad8593a/methods/geometry), with its MIT notice in [models/frame_geometry/LICENSE](models/frame_geometry/LICENSE).
