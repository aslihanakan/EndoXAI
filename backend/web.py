"""Same-origin frontend and a bounded public surface for research figures."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
FIGURES = ROOT / "experiments/results/balanced_v1_extended"
ASSETS = frozenset({"app.mjs", "analysis.mjs", "box.mjs", "style.css", "endoxai-mark.svg",
                    "biomedical-icons.svg", "biomedical-hero.svg"})
FIGURE_STEMS = frozenset({
    "model_performance", "die_performance", "training_seed_variability", "bootstrap_forest",
    "roc_seed_mean", "roc_ensemble", "precision_recall_seed_mean", "precision_recall_ensemble",
    "confusion_matrices", "pathway_target_heatmap", "pathway_geometry_comparison", "comparative_gradcam",
})
MEDIA_TYPES = {".html": "text/html", ".css": "text/css", ".mjs": "text/javascript", ".svg": "image/svg+xml",
               ".png": "image/png", ".pdf": "application/pdf"}

router = APIRouter(include_in_schema=False)


def serve(directory, name):
    file = directory / name
    if file.is_symlink() or file.resolve().parent != directory.resolve() or not file.is_file():
        raise HTTPException(404, detail="Asset unavailable.")
    return FileResponse(file, media_type=MEDIA_TYPES[file.suffix], headers={"X-Content-Type-Options": "nosniff"})


@router.get("/")
def frontend():
    response = serve(FRONTEND, "index.html")
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    )
    return response


@router.get("/ui/assets/{name}")
def frontend_asset(name: str):
    if name not in ASSETS:
        raise HTTPException(404, detail="Asset unavailable.")
    return serve(FRONTEND / "assets", name)


@router.get("/research-figures/{name}")
def research_figure(name: str):
    path = Path(name)
    if path.stem not in FIGURE_STEMS or path.suffix not in (".png", ".pdf") or path.name != name:
        raise HTTPException(404, detail="Figure unavailable.")
    return serve(FIGURES, name)
