from abc import ABC

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

__all__ = ["FinTimeSeriesCV"]


class FinTimeSeriesCV(BaseCrossValidator):

    def __init__(
            self,
            test_size: int | pd.Timedelta,
            first_test_start: pd.Timestamp,
            last_test_end: pd.Timestamp,
            min_train_size: int | pd.Timedelta,
            step_size: int | pd.Timedelta | None = None,
            n_splits: int | None = None,
            max_train_size: int | pd.Timedelta | None = None,
            embargo: int | pd.Timedelta | None = 0,
            purge_horizon: int | pd.Timedelta | None = 0
    ):
        self.test_size = test_size

        self.first_test_start = first_test_start
        self.last_test_end = last_test_end
        self.n_splits = n_splits
        self.step_size = step_size

        self.min_train_size = min_train_size
        self.max_train_size = max_train_size
        self.embargo = embargo
        self.purge_horizon = purge_horizon

    def _validate_n_splits(self):
        if self.step_size is None and self.n_splits is None:
            raise ValueError("Params: step_size and n_splits are both None! ")
        if self.step_size is not None and self.n_splits is not None:
            raise ValueError("Params: step_size and n_splits are both defined! "
                             "pass only one. ")

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    @staticmethod
    def _get_pred_times(X) -> pd.Series:
        if isinstance(X, (pd.DataFrame, pd.Series)):
            if not isinstance(X.index, (pd.DatetimeIndex, pd.RangeIndex, pd.Index)):
                raise ValueError("X must have an ordered index.")
            return pd.Series(X.index, index=range(len(X)))

        return pd.Series(np.arange(len(X)), index=range(len(X)))

    def split(self, X, y=None, groups=None):
        pred_times = self._get_pred_times(X)
        indices = np.arange(len(pred_times))

        if groups is not None:
            eval_times = pd.Series(groups, index=pred_times.index)
        else:
            eval_times = self._infer_eval_times(pred_times)

        if self._uses_time_based_splits():
            yield from self._split_by_time(indices, pred_times, eval_times)
        else:
            yield from self._split_by_position(indices, pred_times, eval_times)

    # ------------------------------------------------------------------
    # Position-based split, e.g. test_size=2000, min_train_size=10000
    # ------------------------------------------------------------------

    def _split_by_position(self, indices, pred_times, eval_times):
        n = len(indices)

        first_test_start = self.min_train_size

        for k in range(self.n_splits):
            test_start = first_test_start + k * self.step_size
            test_end = test_start + self.test_size

            if test_end > n:
                break

            test_idx = indices[test_start:test_end]
            test_start_time = pred_times.iloc[test_start]

            train_end = test_start

            if isinstance(self.embargo, int):
                train_end = max(0, train_end - self.embargo)
                train_mask = indices < train_end
            else:
                cutoff = test_start_time - self.embargo
                train_mask = pred_times < cutoff

            # Purging: training labels must finish before test starts.
            train_mask &= eval_times <= test_start_time

            train_idx = indices[np.asarray(train_mask)]

            if self.max_train_size is not None:
                train_idx = train_idx[-self.max_train_size:]

            if len(train_idx) >= self.min_train_size:
                yield train_idx, test_idx

    # ------------------------------------------------------------------
    # Time-based split, e.g. test_size="7D", min_train_size="90D"
    # ------------------------------------------------------------------

    def _split_by_time(self, indices, pred_times, eval_times):
        start_time = pred_times.iloc[0]
        end_time = pred_times.iloc[-1]

        first_test_start = start_time + self.min_train_size

        for k in range(self.n_splits):
            test_start_time = first_test_start + k * self.step_size
            test_end_time = test_start_time + self.test_size

            if test_start_time > end_time:
                break

            test_mask = (
                    (pred_times >= test_start_time)
                    & (pred_times < test_end_time)
            )

            test_idx = indices[np.asarray(test_mask)]

            if len(test_idx) == 0:
                continue

            if isinstance(self.embargo, pd.Timedelta):
                train_cutoff = test_start_time - self.embargo
            else:
                # Row-count embargo in time-based mode.
                first_test_pos = test_idx[0]
                train_cutoff_pos = max(0, first_test_pos - self.embargo)
                train_cutoff = pred_times.iloc[train_cutoff_pos]

            train_mask = pred_times < train_cutoff

            # Purging.
            train_mask &= eval_times <= test_start_time

            if self.max_train_size is not None:
                train_start_time = test_start_time - self.max_train_size
                train_mask &= pred_times >= train_start_time

            train_idx = indices[np.asarray(train_mask)]

            if self._has_min_train_size(train_idx, pred_times,
                                        test_start_time):
                yield train_idx, test_idx

    def _uses_time_based_splits(self):
        return any(
            isinstance(x, pd.Timedelta)
            for x in [
                self.test_size,
                self.min_train_size,
                self.max_train_size,
                self.step_size,
            ]
            if x is not None
        )

    def _has_min_train_size(self, train_idx, pred_times, test_start_time):
        if isinstance(self.min_train_size, int):
            return len(train_idx) >= self.min_train_size

        if len(train_idx) == 0:
            return False

        earliest_train_time = pred_times.iloc[train_idx[0]]
        return test_start_time - earliest_train_time >= self.min_train_size
