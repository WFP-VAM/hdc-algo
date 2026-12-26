"""hcd-algo utility functions."""

from collections.abc import Iterable
from typing import TypeAlias

import numpy as np
import pandas as pd
from numpy.typing import NDArray

DateType: TypeAlias = str | pd.Timestamp | np.datetime64


def to_linspace(x) -> tuple[NDArray[(np.int16,)], list[int]]:
    """Map input array to linear space.

    Returns array with linear index (0 - n-1) and list of
    original keys matching the indices.
    """
    keys = np.unique(x)
    keys.sort()
    values = np.arange(keys.size)

    idx = np.searchsorted(keys, x.ravel()).reshape(x.shape)
    idx[idx == keys.size] = 0
    mask = keys[idx] == x.data
    new_pix = np.where(mask, values[idx], 0)

    return new_pix, list(keys)


def _calibration_groups(
    groups: Iterable[int | float | str], num_groups: int | None
) -> tuple[np.ndarray, int]:
    """Keep explicit group indices or encode distinct labels in sorted order."""
    labels = np.asarray(groups)
    if labels.ndim == 0:
        labels = np.asarray(list(groups))
    if (
        num_groups is not None
        and labels.dtype.kind in "iuf"
        and np.isin(labels, np.arange(num_groups)).all()
    ):
        return labels, num_groups
    keys, indices = np.unique(labels, return_inverse=True)
    if num_groups is not None and len(keys) != num_groups:
        raise ValueError("num_groups must match the number of distinct group labels")
    return indices, len(keys)


def get_calibration_indices(
    time: pd.DatetimeIndex,
    calibration_range: tuple[DateType, DateType],
    groups: Iterable[int | float | str] | None = None,
    num_groups: int | None = None,
) -> tuple[int, int] | np.ndarray:
    """
    Get the calibration indices for a given time range.

    This function returns indices for a calibration period (e.g. used for SPI)
    given an index of timestamps and a start & stop date.
    If groups are provided, the indices are returned per group, as an
    array of shape (num_groups, 2) where the first column is the start index and
    the second column is the stop index.

    Parameters
    ----------
        time: The time index.
        start: The start time of the calibration range.
        stop: The stop time of the calibration range.
        groups: Optional groups to consider for calibration.
        num_groups: Number of output rows. With an explicit count, zero-based
            indices retain their positions even if some groups are absent.
            Other labels map to rows in sorted order.
    """
    begin, end = calibration_range

    def _get_ix(x: NDArray[(np.datetime64,)], v: DateType, side: str):
        return x.searchsorted(np.datetime64(v), side)  # type: ignore

    if groups is not None:
        labels, num_groups = _calibration_groups(groups, num_groups)
        return np.array(
            [
                [
                    _get_ix(time[labels == ix].values, begin, "left"),  # type: ignore[attr-defined]
                    _get_ix(time[labels == ix].values, end, "right"),  # type: ignore[attr-defined]
                ]
                for ix in range(num_groups)
            ],
            dtype="int16",
        )

    return _get_ix(time.values, begin, "left"), _get_ix(time.values, end, "right")
