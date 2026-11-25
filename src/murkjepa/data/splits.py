"""Frame partitions grouped by survey ID."""

from collections.abc import Collection, Mapping, Sequence

import numpy as np

from .base import PlaceDataset


def split_by_survey(ds: PlaceDataset, val_surveys: Collection[str],
                    test_surveys: Collection[str]) -> dict[str, np.ndarray]:
    val, test = set(val_surveys), set(test_surveys)
    if val & test:
        raise ValueError("Validation and test survey IDs overlap")
    groups: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for i in range(len(ds)):
        survey = ds.survey_id(i)
        key = "val" if survey in val else "test" if survey in test else "train"
        groups[key].append(i)
    return {key: np.asarray(indices, dtype=np.int64) for key, indices in groups.items()}


def assert_no_leakage(ds: PlaceDataset, splits: Mapping[str, Sequence[int] | np.ndarray]) -> None:
    """Raise if frames from a survey belong to multiple splits."""
    seen: set[str] = set()
    for indices in splits.values():
        surveys = {ds.survey_id(int(i)) for i in indices}
        if surveys & seen:
            raise ValueError(f"Survey leakage across splits: {sorted(surveys & seen)}")
        seen.update(surveys)
