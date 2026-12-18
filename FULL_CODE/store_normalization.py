"""Store-exposure helpers for fair issue-volume comparisons.

The preferred denominator is average weekly footfall. When it is missing or
non-positive, square footage is used as an explicit fallback. Rows with neither
valid denominator are not normalised and retain an explicit ``None`` exposure.
"""

from __future__ import annotations

from math import isfinite
from typing import Iterable

import pandas as pd

DEFAULT_EXPOSURE = 10_000.0
FOOTFALL_BASIS = "per_10k_avg_weekly_footfall"
SQUARE_FEET_BASIS = "per_10k_square_feet"
RAW_COUNT_BASIS = "raw_count_fallback"


def positive_metadata(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not isfinite(number) or number <= 0:
        return None
    return number


def add_store_exposure(stores: pd.DataFrame) -> pd.DataFrame:
    out = stores.copy()
    footfall = (
        out["avg_weekly_footfall"].map(positive_metadata)
        if "avg_weekly_footfall" in out
        else pd.Series([None] * len(out), index=out.index)
    )
    square_feet = (
        out["size_sqft"].map(positive_metadata)
        if "size_sqft" in out
        else pd.Series([None] * len(out), index=out.index)
    )
    out["footfall_exposure"] = footfall
    out["square_feet_exposure"] = square_feet
    # Compatibility field for older consumers. New calculations must use the
    # explicitly named exposure columns and retain the associated basis.
    out["store_exposure"] = footfall.where(footfall.notna(), square_feet)
    out["exposure_basis"] = [
        "footfall" if pd.notna(footfall_value)
        else "square_feet" if pd.notna(square_feet_value)
        else "unavailable"
        for footfall_value, square_feet_value in zip(footfall, square_feet)
    ]
    return out


def store_exposure_map(
    stores: pd.DataFrame, basis: str = "footfall"
) -> dict[str, float | None]:
    """Return one explicitly chosen exposure type per store.

    ``preferred`` is retained for compatibility with callers that also read
    ``exposure_basis`` from :func:`add_store_exposure`.
    """
    columns = {
        "footfall": "footfall_exposure",
        "square_feet": "square_feet_exposure",
        "preferred": "store_exposure",
    }
    if basis not in columns:
        raise ValueError(f"Unsupported exposure basis: {basis}")
    enriched = add_store_exposure(stores)
    if "store_id" not in enriched:
        return {}
    return {
        str(store_id): positive_metadata(exposure)
        for store_id, exposure in zip(
            enriched["store_id"], enriched[columns[basis]]
        )
    }


def normalise_count(count: float, exposure: float | None,
                    scale: float = DEFAULT_EXPOSURE) -> float | None:
    exposure_value = positive_metadata(exposure)
    if exposure_value is None:
        return None
    try:
        count_value = float(count)
        scale_value = float(scale)
    except (TypeError, ValueError):
        return None
    if (not isfinite(count_value) or count_value < 0
            or not isfinite(scale_value) or scale_value <= 0):
        return None
    result = count_value * scale_value / exposure_value
    return result if isfinite(result) else None


def normalised_issue_counts(counts: Iterable[tuple[str, float]],
                            stores: pd.DataFrame,
                            basis: str = "footfall") -> dict[str, float | None]:
    """Normalise counts against exactly one requested exposure unit."""
    exposures = store_exposure_map(stores, basis=basis)
    return {
        store_id: normalise_count(count, exposures.get(store_id))
        for store_id, count in counts
    }


def normalised_baseline_details(
    current_count: float,
    prior_average: float,
    *,
    footfall_exposure: float | None,
    square_feet_exposure: float | None,
) -> tuple[float, float, str]:
    """Return two same-basis values and an explicit normalization label."""
    try:
        current = float(current_count)
        prior = float(prior_average)
    except (TypeError, ValueError) as exc:
        raise ValueError("Issue counts must be finite non-negative numbers") from exc
    if (not isfinite(current) or current < 0
            or not isfinite(prior) or prior < 0):
        raise ValueError("Issue counts must be finite non-negative numbers")

    footfall = positive_metadata(footfall_exposure)
    if footfall is not None:
        current_rate = normalise_count(current, footfall)
        prior_rate = normalise_count(prior, footfall)
        if current_rate is not None and prior_rate is not None:
            return current_rate, prior_rate, FOOTFALL_BASIS
        return current, prior, RAW_COUNT_BASIS

    area = positive_metadata(square_feet_exposure)
    if area is not None:
        current_rate = normalise_count(current, area)
        prior_rate = normalise_count(prior, area)
        if current_rate is not None and prior_rate is not None:
            return current_rate, prior_rate, SQUARE_FEET_BASIS

    return current, prior, RAW_COUNT_BASIS


def normalised_baseline(current_count: float, prior_average: float,
                        exposure: float | None) -> tuple[float, float]:
    """Backward-compatible single-exposure wrapper.

    ``exposure`` is treated as footfall. Callers with area metadata must use
    :func:`normalised_baseline_details` so the rate basis remains explicit.
    """
    current, baseline, _basis = normalised_baseline_details(
        current_count,
        prior_average,
        footfall_exposure=exposure,
        square_feet_exposure=None,
    )
    return current, baseline


def regional_normalised_volume(report: pd.DataFrame, stores: pd.DataFrame,
                               *, issue_type_column: str = "issue_type_id",
                               store_column: str = "store_id_eff",
                               count_column: str = "n") -> pd.DataFrame:
    """Aggregate regional counts/rates by exposure cohort, including zeroes.

    Footfall rates use only stores with valid footfall; area rates use only
    stores without footfall but with valid square footage. Each denominator
    includes every in-region store in its cohort, including stores with no
    reports for the issue. Stores with neither exposure remain a separate raw
    count and are never folded into either rate.
    """
    columns = [
        "region", issue_type_column, "total_count", "footfall_count",
        "footfall_exposure", "footfall_rate_per_10k",
        "footfall_store_count", "square_feet_count", "square_feet_exposure",
        "square_feet_rate_per_10k", "square_feet_store_count",
        "raw_fallback_count", "raw_fallback_store_count",
    ]
    if report.empty:
        return pd.DataFrame(columns=columns)
    if "store_id" not in stores or "region" not in stores:
        raise ValueError("Store metadata must include store_id and region")
    if stores["store_id"].duplicated().any():
        raise ValueError("Store metadata contains duplicate store_id values")
    missing = {issue_type_column, store_column, count_column} - set(report.columns)
    if missing:
        raise ValueError(f"Regional report is missing columns: {sorted(missing)}")

    counts = report[[issue_type_column, store_column, count_column]].copy()
    counts[store_column] = counts[store_column].astype(str)
    counts[count_column] = pd.to_numeric(counts[count_column], errors="coerce")
    if (counts[count_column].isna().any()
            or not counts[count_column].map(isfinite).all()
            or (counts[count_column] < 0).any()):
        raise ValueError("Regional issue counts must be finite and non-negative")
    counts = (counts.groupby([issue_type_column, store_column], dropna=False)
              [count_column].sum().reset_index())
    issue_types = counts[issue_type_column].dropna().drop_duplicates()
    if issue_types.empty:
        return pd.DataFrame(columns=columns)

    metadata = add_store_exposure(stores)
    metadata = metadata[
        metadata.region.notna()
        & metadata.region.astype(str).str.strip().ne("")
    ][[
        "region", "store_id", "footfall_exposure", "square_feet_exposure"
    ]].copy()
    metadata["store_id"] = metadata.store_id.astype(str)
    metadata["_cross_key"] = 1
    issue_grid = pd.DataFrame({issue_type_column: issue_types})
    issue_grid["_cross_key"] = 1
    grid = metadata.merge(issue_grid, on="_cross_key").drop(columns="_cross_key")
    grid = grid.merge(
        counts,
        left_on=[issue_type_column, "store_id"],
        right_on=[issue_type_column, store_column],
        how="left",
    )
    grid[count_column] = grid[count_column].fillna(0.0)

    rows = []
    for (region, issue_type), group in grid.groupby(
        ["region", issue_type_column], dropna=False
    ):
        footfall_mask = group.footfall_exposure.notna()
        area_mask = (~footfall_mask) & group.square_feet_exposure.notna()
        raw_mask = (~footfall_mask) & group.square_feet_exposure.isna()

        footfall_count = float(group.loc[footfall_mask, count_column].sum())
        footfall_exposure = (
            float(group.loc[footfall_mask, "footfall_exposure"].sum())
            if footfall_mask.any() else None
        )
        area_count = float(group.loc[area_mask, count_column].sum())
        area_exposure = (
            float(group.loc[area_mask, "square_feet_exposure"].sum())
            if area_mask.any() else None
        )
        rows.append({
            "region": region,
            issue_type_column: issue_type,
            "total_count": float(group[count_column].sum()),
            "footfall_count": footfall_count,
            "footfall_exposure": footfall_exposure,
            "footfall_rate_per_10k": normalise_count(
                footfall_count, footfall_exposure
            ),
            "footfall_store_count": int(footfall_mask.sum()),
            "square_feet_count": area_count,
            "square_feet_exposure": area_exposure,
            "square_feet_rate_per_10k": normalise_count(
                area_count, area_exposure
            ),
            "square_feet_store_count": int(area_mask.sum()),
            "raw_fallback_count": float(group.loc[raw_mask, count_column].sum()),
            "raw_fallback_store_count": int(raw_mask.sum()),
        })
    return pd.DataFrame(rows, columns=columns)
