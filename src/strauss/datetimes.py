""" The :obj:`datetimes` submodule: datetimes as input data.

.. note::
    Provisional: this feature is new, and it may change in a future
    release.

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
# steps between ticks chosen for datetimes, in seconds, up to half a day.
# Longer ones are whole days, and shorter ones decimal
_tick_steps = ([1, 2, 5, 10, 15, 30]
               + [60*n for n in (1, 2, 5, 10, 15, 30)]
               + [3600*n for n in (1, 2, 3, 6, 12)])
_nested_types = (list, tuple, np.ndarray, pd.Series, pd.Index)


def _is_missing(val):
    """ Whether an entry is a gap in the data: None, NaN, NaT or blank """
    if isinstance(val, str):
        return not val.strip()
    return val is None or (np.ndim(val) == 0 and bool(pd.isna(val)))


def _day_first(fmt):
    """ Whether a strftime format puts the day before the month, or
    :obj:`None` where it doesn't matter (e.g. ISO dates or named months) """
    if '%d' not in fmt or '%m' not in fmt or fmt.startswith('%Y'):
        return None
    return fmt.index('%d') < fmt.index('%m')


def _to_index(strings, fmt):
    """ Read strings in a given format, as a :obj:`pandas.DatetimeIndex` """
    try:
        return pd.to_datetime(strings, format=fmt)
    except ValueError as err:
        if 'utc=True' not in str(err):
            raise
        # differing UTC offsets have no one timezone but UTC
        return pd.to_datetime(strings, format=fmt, utc=True)


def _parse_strings(strings, day_first=None, datetime_format=None):
    """ Read datetime-formatted strings, all in one format

    Args:
      strings (:obj:`list`): strings, or :obj:`None` where missing
      day_first, datetime_format (`optional`): as for :func:`convert`

    Returns:
      parsed (:obj:`tuple` or :obj:`None`): `(index, day_first)`, the
        :obj:`pandas.DatetimeIndex` and the order they were read in
        (:obj:`None` where it doesn't matter), or :obj:`None` in place of
        the tuple if the strings aren't datetimes

    Raises:
      ValueError: if the first is a datetime, but others can't be read
        in the same format, or they don't fit the order or format given
    """
    given = [s for s in strings if s is not None]
    try:
        [float(s) for s in given]
        are_numbers = True
    except ValueError:
        are_numbers = False

    if datetime_format is not None:
        try:
            return _to_index(strings, datetime_format), _day_first(datetime_format)
        except ValueError as err:
            if are_numbers:
                return None
            raise ValueError(f"Data starting '{given[0]}' can't all be read with "
                             f"datetime_format='{datetime_format}': {err}") from err

    # numbers as strings stay numbers, e.g. '2024', and pandas reads
    # words such as 'now' as times
    if are_numbers or not any(c.isdigit() for c in given[0]):
        return None

    orders = (True, False) if day_first is None else (day_first,)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        formats = [guess_datetime_format(given[0], dayfirst=d) for d in orders]
    # ISO 8601 can mix precisions, e.g. dates and times
    is_iso = given[0][:4].isdigit()
    formats = ['ISO8601'] if is_iso else list(dict.fromkeys(f for f in formats if f))

    asked = ''
    if day_first is not None and not is_iso:
        asked = f" {'day' if day_first else 'month'} first"
        # pandas swaps the order where the first string only fits the other
        if any(_day_first(f) is (not day_first) for f in formats):
            raise ValueError(f"'{given[0]}' can't be read{asked}, as other "
                             "dates are (see the 'day_first' keyword).")

    parsed, error = [], None
    for fmt in formats:
        try:
            parsed.append((_to_index(strings, fmt), _day_first(fmt)))
        except ValueError as err:
            error = err
    if not parsed:
        try:
            first_reads = bool(formats) and pd.to_datetime(given[0], format=formats[0])
        except ValueError:
            first_reads = False
        if first_reads:
            raise ValueError(f"Data starting '{given[0]}' looks like datetimes, but "
                             f"not all of it can be read as such{asked}: {error}") from error
        return None
    if len(parsed) > 1:
        if parsed[0][0].equals(parsed[1][0]):
            # e.g. '01/01/2024', which doesn't tell which order is used
            return parsed[0][0], None
        warnings.warn(f"Dates such as '{given[0]}' could be read day or month first, "
                    "so are read day first (UK). Pass day_first=True or False to "
                      "'sonify' to set explicitly, or use ISO dates (e.g. "
                      "'2024-03-01') or datetime objects.", stacklevel=2)
    return parsed[0]


def _to_numbers(index):
    """ Convert a :obj:`pandas.DatetimeIndex` to numbers, NaT as NaN """
    if index.tz is not None:
        index = index.tz_convert('UTC').tz_localize(None)
    return np.asarray(mdates.date2num(index.to_numpy()), dtype=float)


def read(values, day_first=None, datetime_format=None):
    """ Convert data to numbers as :func:`convert`, noting the order strings
    were read in

    Returns:
      converted (:obj:`tuple` or :obj:`None`): `(numbers, tz, day_first)`,
        with `day_first` as :obj:`None` where it doesn't matter, or can't
        be told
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
        rows = [read(v, day_first, datetime_format) for v in values]
        found = [r for r in rows if r is not None]
        if not found:
            return None
        if len(found) < len(rows):
            raise ValueError("Some sources are given datetimes, and others not, "
                             "for the same parameter.")
        order = next((r[2] for r in found if r[2] is not None), None)
        return [r[0] for r in rows], found[0][1], order
    if not isinstance(first, (str,) + _datetime_types):
        return None

    values = [None if _is_missing(v) else v for v in values]
    order = None
    if isinstance(first, str):
        if not all(v is None or isinstance(v, str) for v in values):
            return None
        parsed = _parse_strings(values, day_first, datetime_format)
        if parsed is None:
            return None
        index, order = parsed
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
    return _to_numbers(index), index.tz, order


def convert(values, day_first=None, datetime_format=None):
    """ Convert data to numbers, if it is datetimes

    Datetimes can be strings, or :obj:`datetime`, :obj:`numpy` or
    :obj:`pandas` datetimes, in any sequence, or a sequence of these (e.g.
    one per object). Strings need a full date, in one format throughout, and
    are read day first where ambiguous (e.g. '03/04/2024'), with a warning,
    unless told otherwise. Missing entries are converted to NaN.

    Args:
      values: the input data
      day_first (`optional`, :obj:`bool`): whether strings have the day
        before the month, inferred where not given. ISO dates (e.g.
        '2024-03-01') are read as such regardless
      datetime_format (`optional`, :obj:`str`): the `strftime` format of
        strings, e.g. :obj:`'%m/%d/%Y %H:%M'`. Strings of digits (e.g.
        '20240301') are taken as numbers without it

    Returns:
      converted (:obj:`tuple` or :obj:`None`): `(numbers, tz)`, the
        :obj:`ndarray` of numbers (a :obj:`list` of these for nested
        data) and the timezone, :obj:`None` for datetimes without one.
        :obj:`None` in place of the tuple where not datetimes

    Raises:
      ValueError: if only some of the values are datetimes, or they don't
        fit the order or format given
    """
    converted = read(values, day_first, datetime_format)
    return None if converted is None else converted[:2]


def convert_one(value, tz=None, day_first=None, datetime_format=None):
    """ Convert a single datetime to a number, e.g. an axis limit

    Args:
      value: a datetime, or string of one
      tz (`optional`): timezone to take it in, where it has none
      day_first, datetime_format (`optional`): how the data it goes with
        was read, as for :func:`convert`. A string not in that format is
        read as any other, in the same day and month order

    Returns:
      number (:obj:`float` or :obj:`None`): :obj:`None` if not a datetime
    """
    if not isinstance(value, (str,) + _datetime_types):
        return None
    converted = None
    if datetime_format is not None:
        day_first = _day_first(datetime_format)
        try:
            converted = convert([value], datetime_format=datetime_format)
        except ValueError:
            pass
    if converted is None:
        converted = convert([value], day_first)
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


def epoch():
    """ The date numbers of days are counted from, as a string """
    return str(np.datetime64(mdates.get_epoch(), 'D'))


def describe(numbers, tz=None):
    """ Write out numbers and corresponding datetimes for printing

    Args:
      numbers: as given by :func:`convert`
      tz (`optional`): the timezone to give the datetimes in, if any

    Returns:
      dates, days (:obj:`list` of :obj:`str`): each to the minute where
        all are whole minutes, otherwise to the second, or millisecond if
        they span less than a couple of minutes
    """
    index = restore(numbers, tz)
    if (index == index.floor('min')).all():
        spec, places = 'minutes', 4
    elif np.ptp(numbers) < 1e-3 and (index != index.floor('s')).any():
        spec, places = 'milliseconds', 8
    else:
        spec, places = 'seconds', 5
    return ([t.isoformat(' ', spec) for t in index],
            [f'{n:.{places}f}'.rstrip('0').rstrip('.') for n in numbers])


def column_numbers(column):
    """ A table column's values, as numbers if it holds datetimes """
    if pd.api.types.is_datetime64_any_dtype(column.dtype):
        return _to_numbers(pd.DatetimeIndex(column))
    return column.to_numpy()


def _tick_step(span, max_steps=8):
    """ The shortest round step dividing a span into at most `max_steps`

    Steps are fixed lengths of time rather than calendar units, as months
    and years (and days, where clocks change) vary in length.

    Args:
      span (:obj:`float`): in days
      max_steps (`optional`, :obj:`int`): the most steps in the span

    Returns:
      step (:obj:`float`): in days
    """
    shortest = span / max_steps
    seconds = shortest * 86400
    if 1 < seconds <= _tick_steps[-1]:
        for step in _tick_steps:
            if step >= seconds * (1 - 1e-9):
                return step / 86400
    # 1, 2 or 5 times a power of ten, in days or fractions of a second
    unit = 1. if seconds > 1 else 1/86400
    power = np.floor(np.log10(shortest / unit))
    if unit == 1.:
        power = max(power, 0)
    for multiple in (1, 2, 5):
        step = multiple * 10**power * unit
        if step >= shortest * (1 - 1e-9):
            return step
    return 10**(power + 1) * unit


def tick_dates(lo, hi, increment=None, tz=None):
    """ Where ticks fall along a range of datetimes

    Args:
      lo, hi (:obj:`float`): the range, as numbers
      increment (`optional`, :obj:`float`): days between ticks, counted
        from midnight in `tz` (by its UTC offset at `lo`). Chosen where not
        given, as a fixed length of time (see :func:`_tick_step`)
      tz (`optional`): the timezone

    Returns:
      values (:obj:`ndarray`): tick positions, as numbers
    """
    tol = 1e-9 * (hi - lo)
    if increment is None:
        increment = _tick_step(hi - lo)
    offset = 0. if tz is None else restore([lo], tz)[0].utcoffset() / dt.timedelta(days=1)
    values = increment * np.arange(np.ceil((lo + offset - tol)/increment),
                                   np.floor((hi + offset + tol)/increment) + 1) - offset
    return values[(values >= lo - tol) & (values <= hi + tol)]
