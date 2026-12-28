""" The :obj:`datetimes` submodule: datetimes as input data.

Datetimes are recognised in the input data, and converted to numbers to
be sonified as any other data. These are matplotlib's date numbers, days
since 1970-01-01 (UTC), so resolve about a microsecond. Sources note
which of their inputs were datetimes, and the timezone these were in, so
that tables, plots and the figure's time axis can give them as datetimes.

Datetimes without a timezone are placed as if UTC, and given back without
one.
"""
import datetime as dt
import warnings

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from pandas.tseries.api import guess_datetime_format

_datetime_types = (dt.date, np.datetime64)   # dt.datetime, pd.Timestamp are dates
_duration_types = (dt.timedelta, np.timedelta64)
_nested_types = (list, tuple, np.ndarray, pd.Series, pd.Index)


def _is_missing(val):
    """ Whether an entry is a gap in the data: None, NaN, NaT or blank """
    if isinstance(val, str):
        return not val.strip()
    return val is None or (np.ndim(val) == 0 and bool(pd.isna(val)))


def _parse_strings(strings):
    """ Read datetime-formatted strings, all in one format

    Args:
      strings (:obj:`list`): strings, or :obj:`None` where missing

    Returns:
      index (:obj:`pandas.DatetimeIndex` or :obj:`None`): the datetimes,
        or :obj:`None` if the strings aren't datetimes

    Raises:
      ValueError: if the first is a datetime, but others can't be read
        in the same format
    """
    given = [s for s in strings if s is not None]
    try:
        # numbers as strings stay numbers, e.g. '2024'
        [float(s) for s in given]
        return None
    except ValueError:
        pass
    # pandas reads words such as 'now' as times
    if not all(any(c.isdigit() for c in s) for s in given[:1]):
        return None

    def read(fmt):
        try:
            return pd.to_datetime(strings, format=fmt)
        except ValueError as err:
            if 'utc=True' not in str(err):
                raise
            # differing UTC offsets have no one timezone but UTC
            return pd.to_datetime(strings, format=fmt, utc=True)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        formats = [guess_datetime_format(given[0], dayfirst=d) for d in (True, False)]
    # ISO 8601 can mix precisions, e.g. dates and times
    is_iso = given[0][:4].isdigit()
    formats = ['ISO8601'] if is_iso else list(dict.fromkeys(f for f in formats if f))

    parsed, error = [], None
    for fmt in formats:
        try:
            parsed.append(read(fmt))
        except ValueError as err:
            error = err
    if not parsed:
        try:
            first_reads = bool(formats) and pd.to_datetime(given[0], format=formats[0])
        except ValueError:
            first_reads = False
        if first_reads:
            raise ValueError(f"Data starting '{given[0]}' looks like datetimes, but "
                             f"not all of it can be read as such: {error}") from error
        return None
    if len(parsed) > 1 and not parsed[0].equals(parsed[1]):
        warnings.warn(f"Dates such as '{given[0]}' could be read day or month first, "
                      "so are read day first. Use ISO dates (e.g. '2024-03-01') or "
                      "datetime objects to be unambiguous.", stacklevel=2)
    return parsed[0]


def _to_numbers(index):
    """ Convert a :obj:`pandas.DatetimeIndex` to numbers, NaT as NaN """
    if index.tz is not None:
        index = index.tz_convert('UTC').tz_localize(None)
    return np.asarray(mdates.date2num(index.to_numpy()), dtype=float)


def convert(values):
    """ Convert data to numbers, if it is datetimes

    Datetimes can be strings, or :obj:`datetime`, :obj:`numpy` or
    :obj:`pandas` datetimes, in any sequence, or a sequence of these (e.g.
    one per object). Strings need a full date, in one format throughout, and
    are read day first where ambiguous (e.g. '03/04/2024'), with a warning.
    Missing entries are converted to NaN.

    Args:
      values: the input data

    Returns:
      converted (:obj:`tuple` or :obj:`None`): `(numbers, tz)`, the
        :obj:`ndarray` of numbers (a :obj:`list` of these for nested
        data) and the timezone, :obj:`None` for datetimes without one.
        :obj:`None` in place of the tuple where not datetimes

    Raises:
      ValueError: if only some of the values are datetimes
    """
    if isinstance(values, (str, bytes, dict)) or not (
            hasattr(values, '__len__') and hasattr(values, '__iter__')):
        return None
    dtype = getattr(values, 'dtype', None)
    if isinstance(dtype, np.dtype) and dtype.kind in 'biufcm':
        return None
    if isinstance(values, np.ndarray) and values.ndim == 0:
        return None

    first = next((v for v in values if isinstance(v, _nested_types)
                  or not _is_missing(v)), None)
    if isinstance(first, _nested_types):
        rows = [convert(v) for v in values]
        found = [r for r in rows if r is not None]
        if not found:
            return None
        if len(found) < len(rows):
            raise ValueError("Some sources are given datetimes, and others not, "
                             "for the same parameter.")
        return [r[0] for r in rows], found[0][1]
    if not isinstance(first, (str,) + _datetime_types):
        return None

    values = [None if _is_missing(v) else v for v in values]
    if isinstance(first, str):
        if not all(v is None or isinstance(v, str) for v in values):
            return None
        index = _parse_strings(values)
        if index is None:
            return None
    else:
        stray = next((v for v in values if v is not None
                      and not isinstance(v, _datetime_types)), None)
        if stray is not None:
            raise ValueError(f"Data mixes datetimes with other values, e.g. {stray!r}.")
        try:
            index = pd.DatetimeIndex(pd.to_datetime(values))
        except ValueError as err:
            if 'utc=True' not in str(err):
                raise
            index = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    return _to_numbers(index), index.tz


def convert_one(value, tz=None):
    """ Convert a single datetime to a number, e.g. an axis limit

    Args:
      value: a datetime, or string of one
      tz (`optional`): timezone to take it in, where it has none

    Returns:
      number (:obj:`float` or :obj:`None`): :obj:`None` if not a datetime
    """
    if not isinstance(value, (str,) + _datetime_types):
        return None
    converted = convert([value])
    if converted is None:
        return None
    (number,), own_tz = converted
    if tz is not None and own_tz is None and np.isfinite(number):
        number, = _to_numbers(restore([number]).tz_localize(
            tz, ambiguous=True, nonexistent='shift_forward'))
    return float(number)


def to_days(step):
    """ A duration (e.g. :obj:`datetime.timedelta`) in days, as date numbers
    are. Anything else is returned as it is """
    if isinstance(step, _duration_types):
        return pd.Timedelta(step) / pd.Timedelta(days=1)
    return step


def restore(numbers, tz=None):
    """ Convert numbers back to datetimes, to the nearest microsecond

    Args:
      numbers: as given by :func:`convert`
      tz (`optional`): the timezone to give them in, if any

    Returns:
      index (:obj:`pandas.DatetimeIndex`): the datetimes
    """
    numbers = np.atleast_1d(np.asarray(numbers, dtype=float))
    epoch = np.datetime64(mdates.get_epoch(), 'us')
    out = np.full(numbers.shape, np.datetime64('NaT', 'us'))
    good = np.isfinite(numbers)
    # whole days apart, to not lose precision
    days = np.floor(numbers[good])
    micros = np.round((numbers[good] - days) * 86400e6)
    out[good] = (epoch + days.astype('timedelta64[D]')
                 + micros.astype('timedelta64[us]'))
    index = pd.DatetimeIndex(out)
    return index if tz is None else index.tz_localize('UTC').tz_convert(tz)


def column_numbers(column):
    """ A table column's values, as numbers if it holds datetimes """
    if pd.api.types.is_datetime64_any_dtype(column.dtype):
        return _to_numbers(pd.DatetimeIndex(column))
    return column.to_numpy()


def tick_dates(lo, hi, increment=None, tz=None):
    """ Where ticks fall along a range of datetimes

    Args:
      lo, hi (:obj:`float`): the range, as numbers
      increment (`optional`, :obj:`float`): days between ticks, counted
        from midnight in `tz`. Calendar steps are chosen where not given
      tz (`optional`): the timezone

    Returns:
      values (:obj:`ndarray`): tick positions, as numbers
    """
    tol = 1e-9 * (hi - lo)
    if increment is None:
        locator = mdates.AutoDateLocator(tz=tz or 'UTC', minticks=3, maxticks=8)
        values = np.asarray(locator.tick_values(*mdates.num2date([lo, hi], tz=tz or 'UTC')))
    else:
        offset = 0. if tz is None else restore([lo], tz)[0].utcoffset() / dt.timedelta(days=1)
        values = increment * np.arange(np.ceil((lo + offset - tol)/increment),
                                       np.floor((hi + offset + tol)/increment) + 1) - offset
    return values[(values >= lo - tol) & (values <= hi + tol)]
