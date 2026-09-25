"""Detect data quality issues without applying changes automatically."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class CleaningProposal:
    action: str
    reason: str
    rows: list[int]
    default_apply: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def detect_cleaning_proposals(
    df: pd.DataFrame,
    x_col: str | None = None,
    y_col: str | None = None,
    vertical_jump_dx: float = 1e-5,
    vertical_jump_dy: float = 0.3,
) -> list[CleaningProposal]:
    proposals: list[CleaningProposal] = []

    non_finite_rows = df.index[~np.isfinite(df.select_dtypes(include=[np.number])).all(axis=1)].tolist()
    if non_finite_rows:
        proposals.append(
            CleaningProposal("remove_non_finite", "NaN or Inf values", non_finite_rows, True)
        )

    if y_col and y_col in df:
        numeric_y = pd.to_numeric(df[y_col], errors="coerce")
        negative_rows = df.index[numeric_y < 0].tolist()
        if negative_rows:
            proposals.append(
                CleaningProposal("review_negative_values", f"negative values in {y_col}", negative_rows)
            )

        positive = numeric_y > 0
        if positive.any():
            first_positive = int(positive.idxmax())
            pre_rows = df.index[df.index < first_positive].tolist()
            if pre_rows:
                proposals.append(
                    CleaningProposal(
                        "review_preload_region",
                        f"rows before first positive {y_col}",
                        pre_rows,
                    )
                )

    if x_col and y_col and x_col in df and y_col in df:
        work = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce")
        dx = work[x_col].diff().abs()
        dy = work[y_col].diff().abs()
        jump_rows = df.index[(dx < vertical_jump_dx) & (dy > vertical_jump_dy)].tolist()
        if jump_rows:
            proposals.append(
                CleaningProposal(
                    "review_vertical_jumps",
                    f"delta {x_col} < {vertical_jump_dx} and delta {y_col} > {vertical_jump_dy}",
                    jump_rows,
                )
            )

    duplicate_rows = df.index[df.duplicated()].tolist()
    if duplicate_rows:
        proposals.append(CleaningProposal("review_duplicates", "duplicated rows", duplicate_rows))

    return proposals


def apply_cleaning(df: pd.DataFrame, proposals: list[CleaningProposal], accepted_actions: set[str]) -> pd.DataFrame:
    rows_to_drop = set()
    for proposal in proposals:
        if proposal.action in accepted_actions:
            rows_to_drop.update(proposal.rows)
    return df.drop(index=sorted(rows_to_drop)).reset_index(drop=True)
