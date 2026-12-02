# EndoXAI Research API

Version 0.3 serves the frozen `balanced_v1` A_gpu and C lesion-crop classifiers, class-level pathway references and read-only research results. Legacy 0.2 weights remain available independently. This is a research prototype for non-clinical use.

## Start the API

From the project root, use the existing environment or install `backend/requirements_api.txt` in a dedicated environment. Keep `backend/models/`, `contract/`, `data/pathway/` and the frozen experiment and analysis files in their project locations. The service reads weights in place.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:CORS_ORIGINS = 'http://localhost:3000,http://localhost:5173'
.\.venv\Scripts\python.exe -B -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --workers 1
```

On Linux or macOS, use `.venv/bin/python` and shell `export` for the environment variables. `/docs` provides Swagger UI and `/openapi.json` provides the schema. `/health` checks liveness without loading checkpoints. The default allowed CORS origin is `http://localhost:3000`. `CORS_ORIGINS` accepts a comma-separated list of exact origins. CORS permits GET and POST and does not enable credentials.

## Model and cache policy

- Both crop variants use ResNet18 with the original three-output class head and five-output linear auxiliary head. The class order is `peritoneum`, `ovar`, `tie` (DIE). At first load the service verifies the manifest entry, fold metadata, class contract hash and weight SHA-256, then loads the state dictionary strictly with `weights_only=True`.
- The balanced models run in CPU evaluation mode. A worker loads checkpoints lazily once and caches up to 30 members. Concurrent first requests share the load lock. This avoids reloading weights during later requests. Use one worker initially. In separate worker processes, each worker keeps its own cache and can consume roughly 1.35 GB in balanced parameters alone when fully warmed, plus runtime, activation and legacy-model memory.
- Each balanced variant uses training seeds **42, 43, 44** with equal weight. With no `fold`, the endpoint uses all five folds per seed, for 15 members per variant. Supply `fold=0` through `4` to use the matching fold for all three seeds. Member softmax scores are averaged before `argmax`. The service performs no performance-based selection. For a benchmark crop, the caller must supply its recorded held-out fold. The API cannot establish held-out status from the image alone.
- The API expands the supplied lesion box to a square with a 25% margin and applies black padding where the crop extends past the image. The crop is converted to RGB, resized bilinearly to 224 × 224 and normalized with the training ImageNet mean and SD. The box represents a lesion already selected by the caller.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | API liveness and version |
| GET | `/config` | Classes, model options, crop constraints and legacy-only thresholds |
| POST | `/predict` | Balanced crop classification and Grad-CAM, or legacy inference |
| GET | `/api/gene/pathways?lesion_type=deep` | The five frozen class-level pathway reference values |
| GET | `/api/research/results` | Verified comparison, DIE metrics, bootstrap intervals, experiment summary and limitations |

### Prediction request

Send `multipart/form-data`.

| Field | Values and meaning |
|---|---|
| `image` | Required file. Maximum 15 MiB and 24 million decoded pixels |
| `model` | `legacy` (default), `A_gpu`, `C`, or `compare` |
| `mode` | `crop` or `full`. Balanced requests always use crop mode |
| `x`, `y`, `w`, `h` | Required for crop mode. Original image pixels, with origin at the upper-left. Both dimensions are at least 24 px |
| `fold` | Optional integer in `[0, 4]`. Omit for the full ensemble |
| `target_class` | Optional balanced Grad-CAM target, one of `peritoneum`, `ovar`, `tie` |
| `overlay` | Boolean, default `false`. The grayscale map is returned regardless |
| `apply_exif_orientation` | Boolean, default `false`. When `true`, image dimensions and box coordinates use the EXIF-oriented pixel grid, as in the browser workspace. |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F 'image=@lesion.jpg' -F 'model=compare' -F 'mode=crop' \
  -F x=40 -F y=50 -F w=128 -F h=128 -F fold=2 \
  -F target_class=tie -F overlay=true
```

Balanced responses use `predictions.A_gpu` and/or `predictions.C`. Each model result includes the model version and selection policy under `model`, and `prediction.predicted_class` plus three `prediction.softmax_scores`. The score kind is `uncalibrated_model_score`. Balanced responses use no confidence threshold. The `input.crop_box` uses `[left, top, right, bottom]` in original pixels and can extend slightly beyond the original image because of padding.

When `target_class` is omitted, a single model explains its own predicted class. Comparison mode uses the A_gpu predicted class as the default **shared** target. In either mode, the response's `gradcam_target_class` identifies the target; both comparison maps use it even when model predictions differ. Grad-CAM uses that class logit at the last ResNet block for each member. Each nonconstant map is min-max normalized, maps are averaged and the ensemble map is normalized again. A constant map is represented as zeros. Map intensity is relative within each map. `explanation.heatmap.data` is an 8-bit grayscale PNG encoded as base64 in resized crop coordinates. The optional color overlay uses the same coordinate space. The maps have no validated lesion-segmentation or molecular-activity interpretation.

`pathway.class_reference` is the frozen cohort-level vector for the **predicted** image class. `pathway.auxiliary_prediction` is a separate object for C and averages the raw, signed five-dimensional regression outputs. The auxiliary output is exploratory and has no patient-level molecular validation. A_gpu returns `null` because its auxiliary head did not contribute to training.

### Legacy requests

Omitting `model` preserves legacy routing. With four box coordinates the default is crop mode, otherwise the default is full-image mode. Legacy full mode uses `backend/models/cv_fold0.pt` through `cv_fold4.pt` and returns a binary evidence score. Legacy crop mode uses the previous seed-42 five-fold classifier. Both preserve the singular `prediction` and `explanation` response format. The `label_tr` key is retained for response-shape compatibility; its current display text is English. Legacy thresholds are scoped to the legacy release. An evidence-low label does not rule out a lesion.

Prediction errors use `error.code` and `error.message`. HTTP 400 indicates an unreadable image, 413 an upload limit, 422 an invalid model, mode, box, fold, target or missing field, and 503 an unavailable or incompatible required artifact.

### Pathway and result responses

`GET /api/gene/pathways?lesion_type=deep` accepts the biological classes `peritoneal`, `ovarian`, `deep` or the image labels `peritoneum`, `ovar`, `tie`; `DIE` is accepted. It returns `type`, `source`, `lesion_type`, `image_class_id`, `interpretation`, and five `{id, name, value}` entries in the original JSON order. The cohort reference is the same for all callers requesting that class.

`GET /api/research/results` returns `experiment_summary`, `model_comparison`, `die_metrics`, `bootstrap`, `scientific_limitations`, and `sources`. Main values are crop-level mean and sample SD across training seeds. Exploratory macro AP and DIE precision, recall and F1 are separately labeled. Bootstrap intervals reproduce the original paired case-cluster results and are unadjusted. The API does not run training or recompute metrics. The report does not establish biological specificity or C superiority. Artifact availability errors on the read-only routes use `detail.code` and `detail.message`.

`seed_metrics` preserves separate training and control seed axes. `ensemble_results` reports metrics calculated after probability averaging, separately from the seed means. `/research-figures/{name}` serves a fixed list of approved PNG and PDF figures without exposing the experiment folders.

## HTTP integration tests

The suite starts one ephemeral localhost Uvicorn worker and uses the project checkpoints. It requires the existing backend runtime and no additional HTTP client dependency.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_backend_api.py' -v
```
