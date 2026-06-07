from datetime import timedelta

from dateutil.relativedelta import relativedelta
import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

from tscv.aliases import DateInterval

__all__ = ["CalTimeSeriesCV"]


class CalTimeSeriesCV(BaseCrossValidator):

    def __init__(
            self,
            test_dis: list[DateInterval],
            train_size: relativedelta,
            embargo: timedelta | relativedelta,
            purge_horizon: timedelta | relativedelta | None = None
    ):
        self.train_size: relativedelta = train_size
        self.test_dis: list[DateInterval] = test_dis
        self.n_splits = len(test_dis)
        self.embargo = embargo
        self.purge_horizon = purge_horizon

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
