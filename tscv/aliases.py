from datetime import date
from typing import TypeAlias

import pandas as pd

__all__ = ["TimeInterval", "DateInterval"]


TimeInterval: TypeAlias = tuple[pd.Timestamp, pd.Timestamp]

DateInterval: TypeAlias = tuple[date, date]
