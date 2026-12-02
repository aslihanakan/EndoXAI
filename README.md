# EndoXAI

## Project Overview

EndoXAI is a research prototype for classifying manually selected laparoscopic lesion crops as peritoneal, ovarian, or deep infiltrating endometriosis (DIE). Its browser workspace provides image upload, bounding-box editing, model predictions, Grad-CAM, class-level pathway references, and frozen research results. FastAPI serves the API and the static frontend from the same process. This project is for non-commercial research and has no clinical diagnostic use.

## Methodology

The `balanced_v1` study evaluated 560 annotated crops from 98 case groups using case-grouped five-fold cross-validation and training seeds 42, 43, and 44. The image-only baseline (`A_gpu`) and the pathway-guided model (`C`) were evaluated alongside two complete class derangements, random class targets, and randomized pathway memberships. The two prespecified crop-level endpoints were macro AUROC and DIE average precision (AP). The comparison used a paired case-cluster bootstrap. Exploratory analyses include per-class curves, seed variability, separate probability ensembles, target geometry, and paired Grad-CAM. [Experimental protocol](docs/experiment_protocol.md) · [Extended analyses](docs/extended_analysis.md)

## Novelty and Contributions

- The study uses frozen class-level transcriptomic profiles from a separate cohort to supervise an image classifier during training. Inference requires only an image and a lesion box for the balanced models.
- The control variants test whether the observed changes depend on the particular biological target assignment.
- The interface supports comparison of both classifiers using a shared Grad-CAM target. It displays the frozen class reference separately from the exploratory auxiliary output of `C`.

[Scientific contribution and positioning](docs/scientific_novelty.md)

## Datasets

- **GLENDA v1.5** supplies the laparoscopic images and annotations used to construct the lesion crops. The project's three image classes are `peritoneum`, `ovar`, and `tie`. Obtain dataset access directly from the ITEC distribution page and follow its research-use and attribution terms. Cite Leibetseder et al., *GLENDA: Gynecologic Laparoscopy Endometriosis Dataset*, MMM 2020. [Dataset and terms](https://ftp.itec.aau.at/datasets/GLENDA/) · [Original publication](https://doi.org/10.1007/978-3-030-37734-2_36)
- **GSE141549** is a separate human microarray expression cohort. The project used participant-matched differential expression, Reactome enrichment, and five standardized pathway scores per lesion class. The cross-cohort mapping is at lesion-type level. [NCBI GEO record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141549)

The app uses the frozen JSON and CSV files in [`data/pathway/`](data/pathway/) and the aggregate result files under `experiments/`. Raw cohorts, crop images, the benchmark split, and case-level prediction records are excluded from source distribution. To try a prediction, supply an image you are authorized to use. The transcriptomic analysis sources and selected frozen gene-level results are under [`external/gene_analysis/`](external/gene_analysis/).

## Model Architecture

Both balanced variants use ResNet18 with a three-logit classifier and a five-output linear auxiliary head attached to shared image features. `A_gpu` uses a zero auxiliary loss weight. `C` uses the true class-linked pathway vectors with an auxiliary loss weight of 0.1. The classification head uses image features directly. At inference the app expands a user-supplied box to a square crop with a 25% margin, pads if necessary, and resizes it to 224 × 224. For each model it averages three seeds across five folds by default, or the three members of the specified fold. The legacy full-image and crop routes use separate weights. All routes run on CPU, including Grad-CAM. [API and model details](backend/README_API.md)

## Experimental Results

Crop-level means with sample SD across the three training seeds are shown below. The two columns are the prespecified outcomes.

| Model | Macro AUROC | DIE AP |
| --- | ---: | ---: |
| A_gpu | 0.9139 ± 0.0095 | 0.3580 ± 0.0242 |
| C | 0.9169 ± 0.0174 | 0.3826 ± 0.0568 |
| D1 | 0.9138 ± 0.0106 | 0.3669 ± 0.0320 |
| D2 | 0.9191 ± 0.0028 | 0.3771 ± 0.0232 |
| Random Class | 0.9152 ± 0.0115 | 0.3575 ± 0.0346 |
| Random Membership | 0.9165 ± 0.0084 | 0.3651 ± 0.0248 |

For C minus A_gpu, the paired macro AUROC difference was +0.0030 (unadjusted 95% CI −0.0045 to +0.0096) and the DIE AP difference was +0.0247 (−0.0050 to +0.0510). Both primary comparisons were inconclusive. The study did not establish biological specificity. The stored results are shown in the interface without recalculation. [Full results and paired comparisons](docs/scientific_results.md) · [Figures and tables](docs/extended_analysis.md)

## Installation

### 1. Get the private repository and open it in PyCharm

Accept the repository invitation using your GitHub account. In a PowerShell terminal, run the following commands. If you already downloaded the project, use your existing project directory.

```powershell
git clone https://github.com/aslihanakan/EndoXAI.git
cd EndoXAI
```

In PyCharm, choose **File → Open** and select the `EndoXAI` folder. Under **Settings → Project → Python Interpreter**, select Python 3.14 (64-bit). The documented Windows commands assume your interpreter is at `.venv\Scripts\python.exe`. Select an existing compatible environment when available, or create one for your own checkout in PyCharm. Substitute its path in the commands if it differs. Run the remaining commands in PyCharm's PowerShell terminal from the project root.

### 2. Install the runtime dependencies

On Windows, install the pinned CPU builds first, then install the runtime requirements. The frontend has no build step or Node.js runtime dependency.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend/requirements_api.txt
.\.venv\Scripts\python.exe -m pip check
```

On Linux, use the corresponding CPU wheels and your environment's `bin/python`. On macOS, use the platform wheels from the standard package index as directed by PyTorch. The verification environment for this project is Windows x64. [PyTorch installation reference](https://pytorch.org/get-started/previous-versions/)

### 3. Obtain the frozen inference weights

The complete runtime uses 40 original `.pt` files (about 1.67 GiB). They are distributed separately from the Git source. When the maintainer publishes the `inference-v1` assets, authenticated collaborators can fetch them directly into their runtime locations with [GitHub CLI](https://cli.github.com/). If the release is unavailable, request the same original files through the maintainer's authorized distribution channel and preserve the paths below. No dataset download or training is needed.

```powershell
gh auth login --hostname github.com
gh release download inference-v1 --pattern 'cv_fold*.pt' --pattern 'cv_kirpma_resnet18_lr0.0001_ep20_ex1_s42_fold*.pt' --dir backend/models --skip-existing
if ($LASTEXITCODE -ne 0) { throw 'The legacy checkpoints could not be downloaded.' }

foreach ($seed in 42, 43, 44) {
    gh release download inference-v1 --pattern "cv_kirpma_resnet18_lr0.0001_ep20_ex1_A_s${seed}_fold*.pt" --dir "experiments/runs/balanced_v1/A_gpu/s$seed" --skip-existing
    if ($LASTEXITCODE -ne 0) { throw "A_gpu checkpoints for seed $seed could not be downloaded." }
    gh release download inference-v1 --pattern "cv_kirpma_resnet18_lr0.0001_ep20_ex1_C_lam0.1_s${seed}_fold*.pt" --dir "experiments/runs/balanced_v1/C_lam0.1/s$seed" --skip-existing
    if ($LASTEXITCODE -ne 0) { throw "C checkpoints for seed $seed could not be downloaded." }
}
```

There should be five legacy full-image and five legacy crop weights in `backend/models/`, plus five fold weights directly in each of the six seed directories shown above. Keep the tracked checkpoint metadata under each seed directory's `checkpoints/` tree. The app checks the balanced model file SHA-256 and metadata when it first loads each checkpoint. Obtain weights only from the maintainer's approved source.

## Usage

Start one Uvicorn worker from the project root. The first inference can be slower while the app checks and loads the weights. A fully warmed balanced comparison can cache 30 ResNet18 members and needs about 1.35 GB for model parameters plus runtime memory.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -B -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --workers 1
```

On macOS or Linux use `export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` and substitute the environment's `bin/python` in the start command.

1. Open [the workspace](http://127.0.0.1:8000/). Choose **Lesion Analysis** and upload a permitted image.
2. Draw or enter a box around an already selected lesion. Choose `A_gpu`, `C`, or a comparison of both, and run the analysis. For a known benchmark crop use its original held-out fold. For a new image use the default all-fold setting.
3. Review the class scores, Grad-CAM and pathway references. The legacy full-image option uses a separate binary evidence model. See [API documentation](http://127.0.0.1:8000/docs) for request details.
4. Open **Research Results** to inspect the archived charts and tables. Comparative Grad-CAM panels containing source image crops require separate redistribution authorization. Live Grad-CAM is computed for the uploaded image when the requested weights are present.

The startup check at `/health` reports liveness. It does not load checkpoints. If a prediction returns an artifact error, check the model paths and checkpoint metadata above. The optional benchmark integration test also requires the original split, crops and saved case-level outcomes, which are outside the runtime distribution.

## Limitations

- Evidence comes from internal, case-grouped evaluation using annotated lesion crops. Independent-cohort performance, probability calibration, prospective validation, and clinical utility remain unestablished.
- Because the two cohorts contain different people, the pathway references apply to classes. The auxiliary output is exploratory and cannot provide patient-level molecular measurements.
- Grad-CAM describes relative spatial sensitivity of a model score. Quantitative localization and explanation faithfulness remain unvalidated.
- The application's balanced models classify a selected box. A legacy low-evidence score cannot rule out disease.

[Full scientific limitations](docs/scientific_limitations.md)
