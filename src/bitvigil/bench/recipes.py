"""BitVigil Bench: versioned, reproducible benchmark recipe schemas and runner."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from bitvigil.campaigns import CampaignResult, run_campaign
from bitvigil.config import CampaignConfig
from bitvigil.utils import load_yaml_safe


class BenchmarkRecipe(BaseModel):
    """Versioned benchmark recipe requiring explicit provenance and comparability rules."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    recipe_id: str
    title: str
    description: str
    license_notes: str
    hardware_tier: str = "cpu_only_8gb"
    comparability_requirements: list[str] = Field(
        default_factory=lambda: [
            "Same model_sha256, dataset_sha256, preprocessing, and software versions.",
            "Do not merge sampled results across different trial counts or hardware classes.",
        ]
    )
    campaign: CampaignConfig


def load_recipe(path: Path) -> BenchmarkRecipe:
    """Load and strictly validate a YAML benchmark recipe."""
    raw = load_yaml_safe(path)
    return BenchmarkRecipe.model_validate(raw)


def discover_recipes(
    recipes_dir: Path = Path("benchmarks/recipes"),
) -> list[tuple[Path, BenchmarkRecipe]]:
    """Discover and validate all YAML recipes inside `recipes_dir`."""
    if not recipes_dir.is_dir():
        return []
    found: list[tuple[Path, BenchmarkRecipe]] = []
    for path in sorted(recipes_dir.glob("*.yaml")):
        found.append((path, load_recipe(path)))
    return found


def resolve_recipe_path(recipe_ref: str, recipes_dir: Path = Path("benchmarks/recipes")) -> Path:
    """Resolve either an explicit YAML file path or a registered `recipe_id`."""
    candidate = Path(recipe_ref)
    if candidate.is_file():
        return candidate
    for path, recipe in discover_recipes(recipes_dir):
        if recipe.recipe_id == recipe_ref:
            return path
    raise FileNotFoundError(
        f"Benchmark recipe '{recipe_ref}' not found as a path or inside '{recipes_dir}'."
    )


def run_recipe(
    recipe_ref: str | Path,
    *,
    recipes_dir: Path = Path("benchmarks/recipes"),
    output_dir: Path | None = None,
) -> tuple[BenchmarkRecipe, CampaignResult]:
    """Load a benchmark recipe and execute its campaign reproducibly."""
    path = (
        recipe_ref if isinstance(recipe_ref, Path) else resolve_recipe_path(recipe_ref, recipes_dir)
    )
    recipe = load_recipe(path)
    result = run_campaign(recipe.campaign, output_dir=output_dir)
    return recipe, result
