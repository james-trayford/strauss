# relative imports of submodules
from . import generator as generator_module # Renamed to avoid conflict with 'generator' variable
from . import score as score_module # Renamed to avoid conflict with 'score' variable
from . import sonification as sonification_module # Renamed to avoid conflict with 'sonification' variable
from . import sources as sources_module # Renamed to avoid conflict with 'sources' variable

# relative imports of submodules
from . import channels
from . import filters
from . import generator
from . import notes
from . import score
from . import sonification
from . import sources
from . import stream
from . import presets
from . import styles
from . import assets
from . import datetimes

# Import core classes for direct use in the sonify function
from .score import Score
from .sources import Events, Objects, set_limits, map_func_expression
from .generator import Synthesizer, Sampler, Spectralizer
from .sonification import Sonification
from . import plotting
from .utilities import (nested_dict_reassign, merge_events, rescale_values,
                        parse_level)

import numpy as np
from . import channels
from .stream import Stream
from .channels import audio_channels
from .utilities import const_or_evo, nested_dict_idx_reassign, apply_fades, rescale_values, NoSoundDevice, is_notebook
from .utilities import ring_out_length, tick_positions, tick_audio, check_tick_settings
from .utilities import write_audio, ffmpeg_layout, peak_to_int32, play_audio, mixdown_stereo, INTMAX32
from .tts_caption import caption_audio
from scipy.io import wavfile
import IPython.display as ipd
import subprocess as sp
import tempfile
try:
    if is_notebook:
        from tqdm.notebook import tqdm
    else:
        from tqdm import tqdm
except ModuleNotFoundError:
    tqdm = list
    
import yaml
import glob
import warnings
from pathlib import Path
import hashlib
import json
import pandas as pd
from matplotlib.ticker import MaxNLocator

p = Path(__file__)
thisdir = p.parent

INTMAX32 = (pow(2, 31)-1)

_kw_defaults = {
    'duration': 10,
    'is_mapped': ['pitch', 'time_evo'],
    # units the input data gives spatial angles in (polar, azimuth, theta,
    # phi), overriding the style's own angle_unit where given. Where neither
    # says, cycles are assumed, a full turn being 1 as it is for the mapped
    # parameters themselves
    'angle_unit': None,
    # names to identify each source by, when looking up its table
    'source_names': None,
    # how events merged by max_notes_per_sec take their values, overriding
    # the style's own merge_mode where given
    'merge_mode': None,
    # Treatment of non-finite (NaN or infinite) input data, overriding the
    # style's own handle_nans where given
    'handle_nans': None,
    # Style File
    'style' : None,
    'caption': None,
    'name': None,
    'level': 1,
    # notes to play, overriding the style's own notes where given
    'notes': None,
    # 'shared' places a sonification's time window on the figure's shared
    # time axis; 'fit' stretches it over the whole play range
    # (reproducing) original STRAUSS behaviour
    'time_scaling': 'shared',
    # is the date given day first (UK) or month first (US)?
    'day_first': None,
    # any fully specified format or datetimes, otherwise guess:
    'datetime_format': None,
}

_time_scalings = ('shared', 'fit')

_exclude_keys = ['name', 'level']

# keywords that don't change sonifications, so don't tell
_unhashed_keys = _exclude_keys + ['caption', 'day_first', 'datetime_format']

# seconds of silence between a figure's captions, and its content
_caption_pause = 0.5

# where a figure's captions can go, before or after its content
_caption_positions = ('pre', 'post')


class _Overlap:
    """ A play range limit representing where sonifications overlap
    windows, as set by `set_play_range(auto='overlap')` """
    def __repr__(self):
        return "'overlap'"

_OVERLAP = _Overlap()


def _is_name_end(val):
    """ Whether a play range limit is a sonification's name, rather than
    a percentage string """
    return isinstance(val, str) and not val.strip().endswith('%')

def _format_numbers(numbers, span=None):
    """ Write out numbers, with enough digits to distinguish those spanning
    `span`"""
    numbers = np.asarray(numbers, dtype=float)
    span, largest = span or np.ptp(numbers), np.abs(numbers).max()
    digits = 4
    if span > 0:
        digits += max(int(np.ceil(np.log10(largest/span))), 0)
    return [f"{n:.{min(digits, 15)}g}" for n in numbers]

def _column_data(column, datetime_format):
    """ A data frame column's values, as numbers unless using datetimes, 
    which are left to be converted with any other input data """
    if datetimes.convert(column, **datetime_format) is not None:
        return column.to_numpy()
    return column.to_numpy(dtype=float, na_value=np.nan)

def fill_from_kwargs(input_kwargs):
        """ function to store provided keyword arguments against defaults
        """
        sonpars = input_kwargs.copy()
        is_default = {}
        for k in _kw_defaults.keys():
            if k not in sonpars:
                sonpars[k] = _kw_defaults[k]
                is_default[k] = True
            else:
                is_default[k] = False
        return sonpars, is_default
    
def _get_style_path(name="default"):
        path = Path(name)
        if (len(path.parts) > 1) or (path.suffix != ''):
            # if open user directly
            return Path(name)
        else:
            # else load built-in preset of that name
            return Path(f"{thisdir}", "styles", f"{name}.yml")
        
def load_style(name="default"):
    filename = _get_style_path(name)
    return read_yaml(filename)

def get_style(name, print_style=False):
    filename = _get_style_path(name)
    with filename.open(mode='r') as fdata:
        # strip unnecessary whitespace
        yaml_string = fdata.read().rstrip().lstrip()
    if print_style:
        print(yaml_string)
    return yaml_string
        
def read_yaml(filename):
    with filename.open(mode='r') as fdata:
        try:
            yamldict = yaml.safe_load(fdata)
        except yaml.YAMLError as err:
            print(err)
    return yamldict


def _time_window(data_maps, args, formats={}):
    """ Find a sonification's window on the figure's time axis

    A 'window' represents the time input range truncated or extended with
    respect to the sonification's duration (applied after any
    time mapping functions) and following the same percentile scalings.

    Args:
      data_maps (:obj:`list`): the style's data mappings, in the order
        specified
      args (:obj:`list`): the input data, one entry per data mapping
      formats (`optional`, :obj:`dict`): how datetimes got interpreted,
        by index in `args`, to then set and interpret any limits.

    Returns:
      tdx (:obj:`int` or :obj:`None`): index of the time data in
        `args`, :obj:`None` if time is not mapped directly
      tvals (:obj:`ndarray` or :obj:`None`): the time data, after any
        time mapping functions
      window (:obj:`tuple` or :obj:`None`): (start, end) of the window,
        in (transformed) input time units
    """
    tdx = next((i for i, m in enumerate(data_maps)
                if m.output in ('time', 'time_evo')), None)
    if (tdx is None) or (tdx >= len(args)):
        return None, None, None
    mapping = data_maps[tdx]

    tvals = np.asarray(args[tdx], dtype=float)
    if mapping.function:
        funcs = [mapping.function] if isinstance(mapping.function, str) else mapping.function
        for f in funcs:
            tvals = styles.MAPPING_FUNCTIONS[f](tvals)

    # only limits explicitly asked for, as for the mapping itself
    if 'input_range' in mapping.model_fields_set:
        vallims = mapping.input_range
    else:
        vallims = ('0%', '100%')
    window = tuple(float(l) for l in set_limits(
        vallims, tvals, warn=False, datetime_format=formats.get(tdx)))
    return tdx, tvals, window

def _clip_track(args, tvals, lo, hi):
    """ Clip an object's track to the stretch of time it is heard

    Samples outside the `lo` to `hi` range are dropped, and samples interpolated
    to each edge the track crosses put in their place, so that the
    track runs right up to the edge. Interpolation is linear in sample
    order, so is exact for the time data where it has no mapping
    function. Samples with no finite time are kept, to be handled with
    the rest of the missing data.

    Args:
      args (:obj:`list`): the input data, one array per data mapping,
        each a sample per entry of `tvals`
      tvals (:obj:`ndarray`): the time of each sample, after any time
        mapping functions, in increasing order
      lo, hi (:obj:`float`): the stretch of time heard

    Returns:
      args (:obj:`list`): the clipped input data. Left as it is where
        nothing is outside, or nothing is inside, to be gated silent.
      outside (:obj:`list`): the samples dropped from each array, or
        :obj:`None` for an array that is not a track
    """
    finite = np.isfinite(tvals)
    inside = finite & (tvals >= lo) & (tvals <= hi)
    if inside.all() or not inside.any():
        return args, [None]*len(args)
    keep = inside | ~finite
    tf = tvals[finite]
    clipped = []
    outside = []
    for a in args:
        a = np.asarray(a, dtype=float)
        if a.shape != tvals.shape:
            # not a track, e.g. a single value for the whole object
            clipped.append(a)
            outside.append(None)
            continue
        outside.append(a[~keep])
        parts = [a[keep]]
        # put an interpolated sample at each edge the track crosses, where
        # no sample sits on it already
        for edge, at_start in ((lo, True), (hi, False)):
            if (tf.min() < edge < tf.max()) and not np.any(tf == edge):
                val = np.interp(edge, tf, a[finite])
                parts.insert(0 if at_start else len(parts), np.array([val]))
        clipped.append(np.concatenate(parts))
    return clipped, outside

def arg_hash(arg):
    if isinstance(arg, np.ndarray):
        return hashlib.md5(arg.tobytes()).hexdigest()
    return str(arg)


class AudioFigure:
    """
    A figure-like wrapper to manage, mix, and render multiple STRAUSS sonifications.

    Args:
      samprate (:obj:`int`): sample rate in Hz
      system (:obj:`str` or :obj:`dict`): the audio setup, as for
        :class:`~strauss.channels.audio_channels` (e.g. :obj:`'stereo'`,
        :obj:`'5.1'` or :obj:`'ambiX1'`), or a dict of custom channels
      surround_mixing (:obj:`str`): how sources are mixed between the
        channels of a surround or custom system, :obj:`'vbap'` (the
        default) or :obj:`'cardioid'`, as for
        :class:`~strauss.channels.audio_channels`
      ring_out (:obj:`float`): the longest, in seconds, that the audio may
        run on past the duration, so that sounds still playing at the end
        of the play range (e.g. the release of the final notes) ring out
        rather than being cut off. The ring-out ends where the mix falls
        below -60 dB of its peak. :obj:`0` cuts the audio at the duration.
    """
    def __init__(self, samprate=48000, system="stereo", surround_mixing=None,
                 ring_out=10):
        self.length = None             # Master duration in seconds
        self.ring_out = ring_out         # longest ring-out past the duration
        self.samprate = samprate         # Master sampling rate
        self.system = system             # Master channel format (mono/stereo/etc.)
        self.surround_mixing = surround_mixing
        
        self.figure_hashes = {}
        self.style_cycle_index = 0
        self.style_cycle = {"theremin",
                            "windy",
                            "clicker"}

        # Store sonifications in a dict for easy access and modification
        self.sonifications = {}
        
        # Store mixing levels
        self.levels = {}

        # tick specification from add_ticks
        self.ticks = None

        # text and voice of the captions set via set_caption, where a 'pre'
        # text of None uses any sonification-level captions
        self.captions = {position: (None, None) for position in _caption_positions}

        # Store any prescribed styles
        self.styles = {}

        # the data and keywords of each sonify call, by name, so that each
        # can be re-run as the shared time axis changes
        self.calls = {}
        # each sonification's window on the shared time axis (start, end)
        self.windows = {}
        # each sonification's time data on that axis, for print_timeline
        self.times = {}
        # the time's input limits for each sonification's last render, by
        # name, mapped onto the output audio duration
        self.time_lims = {}
        # the 'play range' set by the user, as [lo, hi]: None values
        # will autoscale that limit (see set_play_range)
        self.play_range = [None, None]
        # flag if sonifications need re-running to match latest configuration
        self.is_stale = False
        
        # The final mixed audio array
        self.master_audio = None
        # each sonification's rendered track, kept so that remixing (e.g.
        # for a new level or ticks) doesn't re-render it: keyed by the
        # sonification's id, with the output stream it was made from
        self._tracks = {}

        # has this figure been rendered?
        self.is_rendered = False
    
        
    def sonify(self, *args, **kwargs):
        """
        Generate a sonification in a matplotlib-like interface and add it to the AudioFigure.

        Args:
            data: The input data for sonification. This can be multiple arrays
                    or Pandas Series, a path to a CSV file, or a Pandas DataFrame.
            style (str or Path, optional): The name of a built-in style (e.g.
                                    'windy'), or the path to a style YAML file.
                                    Defaults to 'default' (free pitch mapping).
            notes (list or str, optional): the notes to play in place of the
                                    style's own, as a list such as ['C3'] or
                                    ['C3', 'G3'], or a chord name such as 'Cmaj7'.
            duration (float, optional): the length in seconds. Defaults to the
                                    figure's duration, set by the first
                                    sonification (where it defaults to 10s).
            caption (str, optional): a caption to say before the figure content,
                                    used if the figure isn't given one of its
                                    own (see `set_caption`).
            day_first (bool, optional): for datetimes given as strings,
                                    whether the day is before the month, e.g.
                                    False for '03/25/2024'. Inferred where
                                    not given if possible, else day first.
            datetime_format (str, optional): the full `strftime` format of
                                    datetimes given as strings, in place of
                                    `day_first`, e.g. '%m/%d/%Y %H:%M'.
                                    (Datetimes as input data are provisional,
                                    and may change in a future release.)
            **kwargs: Additional parameters to override or supplement the style.
                                    Keywords not recognised raise a warning.

        Returns:
            The generated Sonification object.
        """

        unknown = [k for k in kwargs
                   if k not in _kw_defaults and not k.startswith('fix_')]
        if unknown:
            warnings.warn(f"Ignoring unrecognised keywords: {unknown}. Choose "
                          f"from {list(_kw_defaults)}, or 'fix_<parameter>' to "
                          "fix a parameter's value.")

        sonpars, style, args = self._prepare(args, kwargs)
        args, zones, formats = self._read_datetimes(style, args, sonpars)

        # We analyse if this is a repeat sonification...
        # Initially filter relevent keys
        kwargs_to_hash = {k: v for k, v in sonpars.items()
                          if k not in _unhashed_keys}
        args_to_hash = [arg_hash(arg) for arg in args]

        # Put it in a dictionary, and get a unique hash
        param_dict = {
            'args': args_to_hash,
            'kwargs': kwargs_to_hash  # Use the filtered dict here
        }
        param_str = json.dumps(param_dict, sort_keys=True)
        current_hash = hashlib.md5(param_str.encode('utf-8')).hexdigest()

        # now check against existing hashes and rename sonification
        # or re-set volume level if necessary
        if current_hash in self.figure_hashes.keys():
            name = self.figure_hashes[current_hash]
            mssg = 'Matching sonification exists, '
            actions = []
            if ('name' in sonpars) and sonpars['name'] and sonpars['name'] != name:
                actions.append('renaming')
                self.rename(old=name, new=sonpars['name'])
                name = sonpars['name']
            if (sonpars['level'] != self.levels[name]):
                actions.append(f"re-setting level to {sonpars['level']}")
                self.set_level(name, sonpars['level'])
            if sonpars['caption'] != self.sonifications[name].caption:
                actions.append('updating its caption')
                self.sonifications[name].caption = sonpars['caption']
                # and for when it is next re-run
                self.calls[name]['kwargs']['caption'] = sonpars['caption']
                self._check_overridden_captions([name])
            if not actions:
                actions.append('skipping')
            print(mssg + ' and '.join(actions) + '...')

            # replace the named hash
            self.figure_hashes[current_hash] = name
            return self.sonifications[name]

        if sonpars['time_scaling'] not in _time_scalings:
            raise ValueError(f"time_scaling '{sonpars['time_scaling']}' is not "
                             f"recognised, choose from {list(_time_scalings)}.")

        # keep the call to re-run it later. Arrays are copied, so that
        # changing them afterwards cannot change the re-run
        call = {'args': tuple(np.array(a) if isinstance(a, np.ndarray) else a
                              for a in args),
                'kwargs': {k: v for k, v in kwargs.items()
                           if k not in _exclude_keys},
                # a single data array has no time data of its own
                'implicit_time': len(args) == 1,
                # the timezone of data given as datetimes, by mapping order
                'datetimes': zones,
                # and how any datetime strings were read where relevant
                'datetime_formats': formats}

        _sonification, window, lims, times = self._build(sonpars, style, args, call)

        name = self.add(_sonification, name=sonpars["name"], level=sonpars["level"])
        self.figure_hashes[current_hash] = name
        self.calls[name] = call
        self.windows[name] = window
        self.times[name] = times
        self.time_lims[name] = lims
        self._check_time_functions(name)
        self._check_datetimes(name)

        return _sonification

    def _time_function(self, name):
        """ The mapping function a sonification applies to its time data,
        as an expression in `x` (just `x` for none) """
        funcs = getattr(self.sonifications[name].sources, 'map_funcs', {})
        funcs = funcs.get('time', funcs.get('time_evo'))
        return map_func_expression(funcs) or 'x'

    def _check_time_functions(self, name):
        """ Warn if a sonification's time function differs from the figure's

        Sonifications sharing the time axis are taken to share time units.
        A mapping function on time (e.g. a style's `log10`) changes them,
        so one differing from that of the first sonification sharing the
        axis places its data on a different scale.
        """
        if self._time_scaling(name) != 'shared':
            return
        shared = [n for n in self.sonifications
                  if n != name and self._time_scaling(n) == 'shared']
        if not shared:
            return
        new, prior = self._time_function(name), self._time_function(shared[0])
        if new != prior:
            desc = lambda e: "with no function" if e == 'x' else f"as {e}"
            warnings.warn(
                f"Sonification '{name}' maps time {desc(new)}, but '{shared[0]}' "
                f"{desc(prior)}, so their times are in different units on the "
                "figure's shared time axis. Transform the time data before "
                "sonifying rather than with a mapping function, or pass "
                "time_scaling='fit'.", stacklevel=3)

    def _check_datetimes(self, name):
        """ Warn if a sonification's time data can't fit on the timeline

        Datetimes are handled internally on an absolute scale (days since
        1970, as matplotlib's date numbers), so can clash with other time
        inputs, or with those without an explicit timezone (assuming UTC).
        """
        # times changed by a function are warned of by _check_time_functions
        zones = {}
        for n in self._shared_windows():
            if self._time_scaling(n) == 'shared' and self._time_function(n) == 'x':
                zones[n] = self._sonification_zone(n)
        if name not in zones:
            return
        new = zones.pop(name)
        dated, numeric = [], []
        for n, tz in zones.items():
            if tz is False:
                # as we use a 'False' tz to indicate non-datetime data
                numeric.append(n)
            else:
                dated.append(n)
        if new is False and dated:
            self._warn_numbers([name], dated)
        elif new is not False and numeric and not dated:
            self._warn_numbers(numeric, [name])
        elif new is not False and dated and (new is None) != (zones[dated[0]] is None):
            none, some = (name, dated[0]) if new is None else (dated[0], name)
            warnings.warn(
                f"Sonification '{none}' has datetimes without a timezone, but "
                f"'{some}' has one, {none}'s is taken to be in UTC.",
                stacklevel=3)

    def _warn_numbers(self, numeric, dated):
        """ Warn that sonifications with numbers for times share an axis with
        datetimes, and say how to line them up

        Args:
          numeric, dated (:obj:`list` of :obj:`str`): the sonifications with
            numbers, and with datetimes
        """
        def ends(names):
            # of the data itself, as windows can extend further out
            starts, stops = [], []
            for n in names:
                starts.append(np.nanmin(self.times[n]))
                stops.append(np.nanmax(self.times[n]))
            return [np.nanmin(starts), np.nanmax(stops)]

        numbers = ' to '.join(_format_numbers(ends(numeric)))
        dates, days = datetimes.describe(ends(dated), self._time_zone())
        names = ', '.join(f"'{n}'" for n in numeric)
        subject = (f"Sonification {names} has" if len(numeric) == 1
                   else f"Sonifications {names} have")
        warnings.warn(
            f"{subject} numbers for times ({numbers}), but the figure's time "
            f"axis has datetimes ({' to '.join(dates)}, or days "
            f"{' to '.join(days)}). Numbers are read as days since "
            f"{datetimes.epoch()} UTC, so convert them to datetimes to line "
            "them up, e.g. pd.to_datetime(times, unit='D', "
            f"origin='{dates[0][:10]}').", stacklevel=4)

    def _sonification_zone(self, name):
        """ The timezone of a sonification's time data, as for :meth:`_time_zone` """
        return self.sonifications[name]._time_zone()

    def _time_zone(self):
        """ The timezone of the shared time axis, where it is of datetimes

        Returns:
          tz: that of the first sonification on the axis with datetimes,
            :obj:`None` for datetimes without one, or :obj:`False` where
            none have datetimes
        """
        for name in self._shared_windows():
            tz = self._sonification_zone(name)
            if tz is not False:
                return tz
        return False

    def _datetime_format(self):
        """ How to read datetimes given as strings for a shared time axis

        Returns:
          datetime_format (:obj:`dict`): the keywords of
            :func:`strauss.datetimes.convert_one`, as the time data was
            read. Empty where that doesn't say, or sonifications differ
        """
        formats, orders = [], set()
        for name in self._shared_windows():
            fmt = self.sonifications[name]._datetime_format()
            if any(v is not None for v in fmt.values()):
                formats.append(fmt)
                orders.add(fmt.get('day_first'))
        if len(orders - {None}) > 1:
            return {}
        # a full format says the most
        formats.sort(key=lambda f: f.get('datetime_format') is None)
        return formats[0] if formats else {}

    def _read_datetimes(self, style, args, sonpars):
        """ Convert any input data given as datetimes to numbers

        Args:
          style (:class:`~strauss.styles.Style`): the loaded style
          args (:obj:`tuple`): the data arrays, as from :meth:`_prepare`
          sonpars (:obj:`dict`): the keywords, likewise

        Returns:
          args (:obj:`tuple`): the data arrays, with datetimes converted
          zones (:obj:`dict`): the timezone of each array converted, by
            the index of its data mapping
          formats (:obj:`dict`): likewise, how strings are to be read, as
            the keywords of :func:`strauss.datetimes.convert_one`

        Raises:
          ValueError: if given a `datetime_format` no array is in
        """
        given = {k: sonpars[k] for k in ('day_first', 'datetime_format')}
        outputs = [m.output for m in style.map if m.fixed is None]
        # the point index stands in for time with a single data array
        first = 1 if len(args) == 1 else 0
        args, zones, formats = list(args), {}, {}
        for i, arg in enumerate(args, start=first):
            if i < len(outputs) and outputs[i] in sources.categorical:
                # labels are names, whatever they look like
                continue
            converted = datetimes.read(arg, **given)
            if converted is not None:
                args[i - first], zones[i], day_first = converted
                formats[i] = dict(given)
                if day_first is not None:
                    formats[i]['day_first'] = day_first
        if given['datetime_format'] is not None and not zones:
            raise ValueError(f"datetime_format='{given['datetime_format']}' was "
                             "given, but no data are datetimes, or strings in that "
                             "format. Note digit columns (e.g. 20240301) are read "
                             "from files as numbers, so must be made strings first.")
        return tuple(args), zones, formats

    def _prepare(self, args, kwargs):
        """ Read the keywords, style and data of a :meth:`sonify` call

        Returns:
          sonpars (:obj:`dict`): the keywords, filled from the defaults
          style (:class:`~strauss.styles.Style`): the loaded style
          args (:obj:`tuple`): the data arrays, one per data mapping
        """
        sonpars, is_default = fill_from_kwargs(kwargs)
        datetime_format = {k: sonpars[k] for k in ('day_first', 'datetime_format')}
        if None not in datetime_format.values():
            raise ValueError("Give either 'day_first' or 'datetime_format', not both.")
        if sonpars['day_first'] not in (None, True, False):
            raise ValueError(f"day_first={sonpars['day_first']!r} is not True or False.")
        # sonifications share the figure's duration, unless given another
        if is_default['duration'] and self.length is not None:
            sonpars['duration'] = self.length

        # Load style
        if not sonpars['style']:
            sonpars['style'] = 'default'
        style = styles.Style(**load_style(sonpars['style']))
        if sonpars['notes'] is not None:
            style.notes = sonpars['notes']
        if style.notes is None:
            #TODO: allow a style to have no notes, and use aliases instead.
            raise ValueError(f"Style '{style.name}' has no notes to play, "
                             "so 'notes' must be given, e.g. notes=['C3'].")

        # a Series indexes by label rather than position, so take its values
        args = tuple(a.to_numpy() if isinstance(a, pd.Series) else a for a in args)

        # an entry is a data mapping or a fixed value by what it holds, not by
        # where it sits in the map. Data mappings take the input data in the
        # order they are given
        data_maps = [m for m in style.map if m.fixed is None]
        fixed_maps = [m for m in style.map if m.fixed is not None]
        
        # Check if data is in CSV or Pandas DataFrame format
        if len(args) == 1:
            arg = args[0]
            if isinstance(arg, (str, Path)) and Path(arg).suffix.lower() == '.csv':
                df = pd.read_csv(arg)
            elif isinstance(arg, pd.DataFrame):
                df = arg.copy()
            else:
                df = None
            
            # If using CSV or DF, check for specified 'input' columns in style and resolve these
            if df is not None:
                resolved = []
                for i, mapping in enumerate(data_maps):
                    col = getattr(mapping, 'input', None)
                    if col is None:
                        # If no input, default to auto-mapping based on position in style file
                        if i < len(df.columns):
                            resolved.append(_column_data(df.iloc[:, i], datetime_format))
                        else:
                            break
                    elif isinstance(col, int):
                        # If input is int, use that column index
                        if col >= len(df.columns):
                            raise IndexError(
                                f"Column index {col} out of range. "
                                f"DataFrame has {len(df.columns)} columns."
                            )
                        resolved.append(_column_data(df.iloc[:, col], datetime_format))
                    elif isinstance(col, str):
                        # If string, use that column name
                        if col not in df.columns:
                            raise KeyError(
                                f"Column '{col}' not found in data. "
                                f"Available columns: {list(df.columns)}"
                            )
                        resolved.append(_column_data(df[col], datetime_format))
                    else:
                        raise TypeError(
                            f"style.map[i].input must be an int (column index) or str "
                            f"(column name), got {type(col).__name__!r}"
                        )
                args = tuple(resolved)            

        return sonpars, style, args

    def _build(self, sonpars, style, args, call, name=None):
        """ Build a sonification from a prepared :meth:`sonify` call

        Its time data is mapped from the play range onto the figure's
        duration, or from its own window where its time scaling is
        :obj:`'fit'`. Events outside both are dropped.

        Args:
          sonpars, style, args: as returned by :meth:`_prepare`
          call (:obj:`dict`): the stored call, as kept by :meth:`sonify`
          name (`optional`, :obj:`str`): the sonification being re-run,
            or :obj:`None` for one not yet added to the figure

        Returns:
          soni (:class:`~strauss.sonification.Sonification`): the
            sonification
          window (:obj:`tuple` or :obj:`None`): its window
          lims (:obj:`tuple` or :obj:`None`): the input time limits
            mapped onto the duration, :obj:`None` where there are none
          times (:obj:`ndarray` or :obj:`None`): its time data, after
            any time mapping functions, :obj:`None` where there is none
        """
        data_maps = [m for m in style.map if m.fixed is None]
        fixed_maps = [m for m in style.map if m.fixed is not None]

        if len(args) == 0:
            raise Exception("No data to sonify!")
        elif len(args) == 1:
            args = [np.arange(len(args[0])), args[0]]
                
        if len(data_maps) > len(args):
            # a style may map more than the data given, drop these quietly for now.
            data_maps = data_maps[:len(args)]
        elif len(args) > len(data_maps):
            # data given that no mapping asks for is more likely a mistake
            warnings.warn(f"{len(args)} data arrays were given but the style "
                          f"maps only {len(data_maps)} parameters, so the last "
                          f"{len(args) - len(data_maps)} will not be used.")

        # with a single data array, the point index stands in for time
        tdx, tvals, window = _time_window(data_maps, args,
                                          call['datetime_formats'])
        times = tvals

        # the input time limits mapped onto the figure's duration
        if (window is None) or not np.all(np.isfinite(window)):
            # no time data, or none finite: left to the sources to handle
            lims = None
        elif self._time_scaling(name, call) == 'fit':
            lims = window
        else:
            lims = self._play_range(extra=None if name else window)

        source_names = sonpars['source_names']
        is_events = style.sources.lower() == 'events'
        if is_events and (source_names is not None) and (len(source_names) != len(args[0])):
            # names are given per input event, so must be dropped and merged too
            raise ValueError(f"Got {len(source_names)} source names for "
                             f"{len(args[0])} input events.")

        gate = None
        # the data not heard, kept for tables
        outside_args, outside_names = [None]*len(args), None
        if lims is not None:
            # data outside the window or the play range is not heard
            lo, hi = max(window[0], lims[0]), min(window[1], lims[1])
            if is_events:
                # Non-finite times are left to be dropped, with a warning, below
                keep = ~np.isfinite(tvals) | ((tvals >= lo) & (tvals <= hi))
                if not keep.all():
                    outside_args = [np.asarray(a)[~keep] for a in args]
                    args = [np.asarray(a)[keep] for a in args]
                    tvals = tvals[keep]
                    if source_names is not None:
                        outside_names = [n for n, k in zip(source_names, keep) if not k]
                        source_names = [n for n, k in zip(source_names, keep) if k]
            else:
                args, outside_args = _clip_track(args, tvals, lo, hi)
                # objects sound for the whole duration, so are gated to
                # where they are heard, as fractions of it
                gate = tuple(rescale_values(np.array([lo, hi]), lims, (0, 1)))

        # a merge_mode keyword overrides the style
        merge_mode = sonpars['merge_mode'] or style.merge_mode
        if merge_mode not in ('average', 'central'):
            raise ValueError(f"merge_mode '{merge_mode}' is not recognised, "
                             "choose from 'average' or 'central'.")

        # a handle_nans keyword overrides the style
        handle_nans = sonpars['handle_nans'] or style.handle_nans
        if handle_nans not in sources.nan_modes:
            raise ValueError(f"handle_nans '{handle_nans}' is not recognised, "
                             f"choose from {list(sources.nan_modes)}.")

        # an angle_unit keyword overrides the style. Left as None where neither
        # says, so that sources can tell the user it is assuming cycles rather
        # than obeying a unit that was asked for
        angle_unit = sonpars['angle_unit'] or style.angle_unit
        if (angle_unit is not None) and (angle_unit not in sources.angle_unit_maxs):
            raise ValueError(f"angle_unit '{angle_unit}' is not recognised, "
                             f"choose from {list(sources.angle_unit_maxs)}.")

        clusters = None
        if is_events and style.max_notes_per_sec and (tdx is not None):
            # an event with no finite time has nowhere in the sonification
            # to be placed, so cannot be sorted into a cluster to merge
            # with.
            finite = np.isfinite(tvals)
            if not finite.all():
                warnings.warn(f"Dropping {(~finite).sum()} events with a "
                              "non-finite 'time'")
                args = [np.asarray(a)[finite] for a in args]
                tvals = tvals[finite]
                if source_names is not None:
                    source_names = [n for n, f in zip(source_names, finite) if f]

            # merging spaces events by seconds of the sonification, so
            # by their place within the limits mapped onto its duration
            tlims = lims if lims is not None else set_limits(('0%', '100%'), tvals, warn=False)
            time = rescale_values(tvals, tlims, (0,1))

            # azimuthal angles wrap around the circle, so must be merged as
            # directions. Any angle given an input_range is mapped linearly
            # rather than wrapped, so is merged that way too
            amax = sources.angle_unit_maxs[angle_unit or 'cycles']
            cyclic = {i: amax for i, m in enumerate(data_maps)
                      if (m.output in sources.azimuthal_angles)
                      and ('input_range' not in m.model_fields_set)}

            # lets now thin the data according to max events per second if using events
            args, clusters = merge_events(sonpars['duration'], style.max_notes_per_sec,
                                          time, args, mode=merge_mode,
                                          time_index=tdx, cyclic=cyclic,
                                          return_index=True)

            if source_names is not None:
                if merge_mode == 'central':
                    # the merged event is the event representing it, so is named
                    # by it
                    source_names = [source_names[i] for i in clusters['central']]
                else:
                    # the merged event is an average of several, so name it for
                    # the span it covers, from the earliest event to the latest
                    source_names = [source_names[a] if a == b else
                                    f'{source_names[a]}->{source_names[b]}'
                                    for a, b in zip(clusters['first'],
                                                    clusters['last'])]
        
        to_map = []
        in_lims = {}
        out_lims = {}
        mapping_functions = {}

        # track where each mapping came from, so that tables and summaries
        # can tell user-specified mappings from those we add here
        origin = {}
        
        # Iterate through the mappings and add lims and funcs to their own dicts
        for mapping in data_maps:

            if mapping.output == 'time' and style.sources == 'objects':
                # Automatically swap time for time_evo if using Objects
                mapping.output = 'time_evo'
                
            if mapping.output == "cutoff":
                # Automatically turn on cutoff filter
                style.generator.mods = style.generator.mods or {}
                style.generator.mods["filter"] = "on" 
                
            to_map.append(mapping.output)
            origin[to_map[-1]] = 'mapped'

            # only limits explicitly  asked for given angle_unit handling
            if 'input_range' in mapping.model_fields_set:
                in_lims[to_map[-1]] = mapping.input_range
            if mapping.output_range:
                out_lims[to_map[-1]] = mapping.output_range
            if mapping.function:
                funcs = [mapping.function] if isinstance(mapping.function, str) else mapping.function
                mapping_functions[to_map[-1]] = [styles.MAPPING_FUNCTIONS[f] for f in funcs]
        map_data = dict(zip(to_map, args[:len(data_maps)]))

        if lims is not None:
            # the time limits replace any input range, which set the window
            in_lims[data_maps[tdx].output] = lims
        
        voices = 1
        if 'pitch' not in to_map:
            to_map.append('pitch')
            origin['pitch'] = 'auto'

            if style.sources == 'objects':
                # the object plays a chord, using a copy per
                # note, registered as voices of a single source
                nnote = len(style.notes)
                voices = nnote
                for k in map_data.keys():
                    # Use a list of arrays for Objects
                    map_data[k] = [map_data[k]]*nnote
                map_data['pitch'] = list(range(nnote))
                # Without pitch, pitches are mapped in input order
                in_lims['pitch'] = (0, max(nnote-1, 1))

            else:  # Events
                map_data["pitch"] = np.zeros(len(map_data[to_map[0]]))
                # every event plays the bottom note by default
                in_lims['pitch'] = (0, 1)
        
        # we now iterate through style fixed values
        for mapping in fixed_maps:
            if mapping.output in to_map:
                warnings.warn(f"'{mapping.output}' is mapped by the style, but "
                              f"is also being fixed at {mapping.fixed}.")
            else:
                to_map.append(mapping.output)
            origin[mapping.output] = 'fixed'

            if mapping.output not in sources.spatial_angles:
                lims = sources.param_lim_dict[mapping.output]
                in_lims[mapping.output] = lims
                out_lims[mapping.output] = lims
            # spatial angles are left to apply_mapping_functions, which
            # scales them by angle_unit and wraps them around the circle

            map_data[mapping.output] = len(map_data[to_map[0]])*[mapping.fixed]

        # and finally overwrite with any kwarg fixed values:
        for k in sonpars.keys():
            if k.startswith('fix_'):
                prop = k[len('fix_'):]
                if prop in to_map:
                    # already mapped, so overwrite it in place rather than
                    # mapping the same parameter twice
                    warnings.warn(f"'{prop}' is mapped by the style, but is being "
                                  f"overwritten with the fixed value {sonpars[k]}.")
                else:
                    to_map.append(prop)
                map_data[prop] = [sonpars[k]]*len(map_data[to_map[0]])
                # as above: angles are scaled and wrapped later
                
                if prop not in sources.spatial_angles:
                    in_lims[prop] = sources.param_lim_dict[prop]
                    out_lims[prop] = sources.param_lim_dict[prop]
                origin[prop] = 'fixed'

       
        _sources = getattr(sources, style.sources.capitalize())(to_map, handle_nans=handle_nans)
        _sources.origin = origin
        _sources.voices = voices

        # report angles in whatever units they were given in, or in degrees
        # where neither the user nor the style expressed a preference
        if angle_unit:
            _sources.table_angle_unit = angle_unit
        _sources.fromdict(map_data)
        _sources.datetimes, _sources.datetime_formats = {}, {}
        for i, tz in call['datetimes'].items():
            if i < len(data_maps):
                _sources.datetimes[to_map[i]] = tz
        for i, fmt in call['datetime_formats'].items():
            if i < len(data_maps):
                _sources.datetime_formats[to_map[i]] = fmt

        # name the sources, now that we know how many there are
        if source_names is not None:
            _sources.names = source_names
        # record how many input events each was merged from, if any were
        if (clusters is not None) and (np.max(clusters['size']) > 1):
            _sources.merged = np.asarray(clusters['size'])
        _sources.gate = gate
        # by mapped quantity, now that time has its name for the source type
        _sources.outside = {
            'data': {m.output: a for m, a in zip(data_maps, outside_args)
                     if a is not None},
            'names': outside_names}
        _sources.apply_mapping_functions(map_funcs=mapping_functions, map_lims=in_lims,
                                         param_lims=out_lims, angle_unit=angle_unit)

        # TODO: Get 'call' column working. Currently as the columns are read as floats. 
        # also need phrases to be handled correctly for score

        # Set up Generator
        # TODO: support the 'speech' generator here, which needs a way for a
        # Style to carry the list of phrases to speak.
        gentype = style.generator.type
        
        if gentype == 'sampler':
            s = style.generator.sample
            if '/' in s or '\\' in s or '.' in s:
                # this is probably intended to be a file path
                asset = s
            else:
                # if not, assume intention is in-built name
                asset = assets.get_asset_path(s.lower())
            _generator = getattr(generator, "Sampler")(asset, sf_preset=style.generator.sf_preset)
        else:
            _generator = getattr(generator, gentype.capitalize())()
        _generator.load_preset(style.generator.preset)
        if style.generator.mods:
            _generator.modify_preset(style.generator.mods)
            
        # Set up Score
        snotes = style.notes
    
        if not isinstance(style.notes, str):    
            snotes = [snotes]
            
        _score = Score(snotes, length=sonpars['duration'], pitch_binning=style.pitch_binning)
        
        # Combine into Sonification object
        _sonification = Sonification(
            score=_score,
            sources=_sources,
            generator=_generator,
            audio_setup=self.system,
            surround_mixing=self.surround_mixing,
            caption=sonpars["caption"],
            samprate=_generator.samprate, # Use generator's samprate for consistency
            handle_nans=handle_nans,
        )

        return _sonification, window, lims, times
    
    
    def list_sonifications(self):
        for i, k in enumerate(self.sonifications.keys()):
            print(f"\t{i+1}.\t {k}")

    def print_timeline(self, width=80):
        """ Print a block diagram of the sonifications on the time axis

        .. note::
            Provisional: this feature is new, and may change in a
            future release.

        A row per sonification, spanning the play range and every
        sonification's data. Each character covers an equal stretch of
        time, filled from the sonification's first time to its last
        (events may still be sounding between them): `█` where any of
        that time is inside the play range, so heard, and `░` where it
        is all outside it. The play range is bracketed above and below
        the rows.

        A sonification fitted to the play range (`time_scaling='fit'`,
        or a later one given a single data array) is drawn as heard,
        with data stretched over the play range, and marked `(fit)`.
        One with no time data yet is marked as `(no time data)`.

        Where times are datetimes, the numbers of days used for them
        internally are given too.

        Args:
          width (`optional`, :obj:`int`): Num. chars representing time axis
        """
        prange = self._play_range()
        if prange is None:
            print("No sonification has time data to place on a timeline.")
            return
        lo, hi = prange
        extent = self._windows_extent()
        start, end = (lo, hi) if extent is None else (min(lo, extent[0]),
                                                      max(hi, extent[1]))

        def column(t):
            return np.clip(((np.asarray(t) - start) / (end - start)
                            * width).astype(int), 0, width - 1)
        first, last = column(lo), column(hi)

        rows = {}
        for name, soni in self.sonifications.items():
            times, window = self.times.get(name), self.windows.get(name)
            if (times is None) or (window is None) or not np.all(np.isfinite(window)):
                rows[f"{name} (no time data)"] = ' '*width
                continue
            times = times[np.isfinite(times)]
            label = name
            if self._time_scaling(name) == 'fit':
                # stretched from its own window over the play range
                frac = ((times - window[0]) / (window[1] - window[0])
                        if window[1] > window[0] else np.full(times.shape, 0.5))
                times = lo + frac*(hi - lo)
                label = f"{name} (fit)"
            # its data's span, heard where that overlaps the play range,
            # so a character holding any heard time is drawn heard
            t0, t1 = times.min(), times.max()
            row = np.full(width, ' ')
            row[column(t0):column(t1) + 1] = '░'
            if max(t0, lo) <= min(t1, hi):
                row[column(max(t0, lo)):column(min(t1, hi)) + 1] = '█'
            rows[label] = ''.join(row)

        pad = max(len(label) for label in rows) + 2
        bracket = lambda left, right: (' '*(pad + first) + left
                                       + '─'*max(last - first - 1, 0)
                                       + (right if last > first else ''))
        tz = self._time_zone()
        days = None
        if tz is False:
            # enough digits to tell the ends of the play range apart
            lo, hi, start, end = _format_numbers([lo, hi, start, end], span=hi - lo)
        else:
            (lo, hi, start, end), days = datetimes.describe([lo, hi, start, end], tz)
        print(f"play range {lo} - {hi} over {self.length:g} s, "
              f"of {start} - {end} shown")
        if days is not None:
            print("(days, used internally: {} - {}, of {} - {})".format(*days))
        print(bracket('┌', '┐'))
        for label, row in rows.items():
            print(f"{label:<{pad}}{row}")
        print(bracket('└', '┘'))

    def _get_sonification(self, name=None):
        """Look up one of the figure's sonifications by name.

        Args:
          name (`optional`, :obj:`str`): name of the sonification. Can
            be omitted where the figure holds only one.

        Returns:
          soni (:class:`~strauss.sonification.Sonification`): the named
          sonification

        Raises:
          KeyError: if no such sonification exists, or if no name is
            given for a figure holding more than one.
        """
        if not self.sonifications:
            raise KeyError("AudioFigure has no sonifications yet.")
        self._refresh()

        if name is None:
            if len(self.sonifications) > 1:
                raise KeyError("AudioFigure has more than one sonification, so "
                               "a 'name' is needed. Choose from: "
                               f"{list(self.sonifications)}")
            return next(iter(self.sonifications.values()))

        if name not in self.sonifications:
            raise KeyError(f"No sonification named '{name}' in this AudioFigure. "
                           f"Choose from: {list(self.sonifications)}")

        return self.sonifications[name]

    def get_event_table(self, name=None, include_input=False,
                        include_unheard=False):
        """Get the table of events for a sonification.

        Wrapper for
        :meth:`~strauss.sonification.Sonification.event_table`, giving a
        row per event with the time it sounds, the note played and the
        value of each user-specified mapped parameter.

        Args:
          name (`optional`, :obj:`str`): name of the sonification. Can
            be omitted where the figure holds only one.
          include_input (`optional`, :obj:`bool`): if True, also give
            the input data value of each parameter, before mapping.
          include_unheard (`optional`, :obj:`bool`): if True, also give
            the events outside the sonification's window or the play
            range, which are not heard, flagged in an `Unheard` column

        Returns:
          table (:obj:`pandas.DataFrame`): one row per event
        """
        return self._get_sonification(name).event_table(
            include_input=include_input, include_unheard=include_unheard)

    def get_object_table(self, name=None, source=None, include_input=False,
                         include_unheard=False):
        """Get the table of one object's evolution in a sonification.

        Wrapper for
        :meth:`~strauss.sonification.Sonification.object_table`, giving
        a row per point in the object's evolution.

        Args:
          name (`optional`, :obj:`str`): name of the sonification. Can
            be omitted where the figure holds only one.
          source (`optional`, :obj:`str` or :obj:`int`): name or index
            of the source. Can be omitted where the sonification has
            only one.
          include_input (`optional`, :obj:`bool`): if True, also give
            the input data value of each parameter, before mapping.
          include_unheard (`optional`, :obj:`bool`): if True, also give
            the points outside the sonification's window or the play
            range, which are not heard, flagged in an `Unheard` column

        Returns:
          table (:obj:`pandas.DataFrame`): one row per point in the
          object's evolution
        """
        soni = self._get_sonification(name)
        return soni.object_table(source, include_input=include_input,
                                 include_unheard=include_unheard)

    def get_fixed_table(self, name=None, source=None):
        """Get the table of unmapped parameters for a sonification.

        Wrapper for
        :meth:`~strauss.sonification.Sonification.fixed_table`, giving a
        row per parameter that the user did not map, and the value it
        takes.

        Args:
          name (`optional`, :obj:`str`): name of the sonification. Can
            be omitted where the figure holds only one.
          source (`optional`, :obj:`str` or :obj:`int`): name or index
            of a source to report values for. If omitted, values are
            reported for the sonification as a whole.

        Returns:
          table (:obj:`pandas.DataFrame`): one row per unmapped parameter
        """
        return self._get_sonification(name).fixed_table(source)

    def get_table(self, name=None, source=None, include_input=False,
                  include_unheard=False):
        """Get the timing table for a sonification.

        Returns the table appropriate to the sonification's source type
        - :meth:`get_event_table` for `Events`, where the sonification
        has a single table of events, and :meth:`get_object_table` for
        `Objects`, where each source has a table of its own evolution.

        Args:
          name (`optional`, :obj:`str`): name of the sonification. Can
            be omitted where the figure holds only one.
          source (`optional`, :obj:`str` or :obj:`int`): name or index
            of the source, for `Objects` sonifications. Can be omitted
            where the sonification has only one.
          include_input (`optional`, :obj:`bool`): if True, also give
            the input data value of each parameter, before mapping.
          include_unheard (`optional`, :obj:`bool`): if True, also give
            the data outside the sonification's window or the play
            range, which is not heard, flagged in an `Unheard` column

        Returns:
          table (:obj:`pandas.DataFrame`): the sonification's table of
          events, or the named source's table of evolution

        Raises:
          TypeError: if a `source` is given for an `Events`
            sonification, where events are not divided by source.
        """
        soni = self._get_sonification(name)

        if isinstance(soni.sources, sources.Events):
            if source is not None:
                raise TypeError("Events sonifications have a single table of "
                                f"all events, so cannot take source '{source}'.")
            return soni.event_table(include_input=include_input,
                                    include_unheard=include_unheard)

        return soni.object_table(source, include_input=include_input,
                                 include_unheard=include_unheard)

    def _mapping_columns(self, name):
        """The sonifications a mapping plot shows, by name: one, a list
        of them, or all where `name` is None."""
        self._refresh()
        if name is None:
            name = list(self.sonifications)
        elif isinstance(name, str):
            name = [name]
        columns = {n: self._get_sonification(n) for n in name}
        # tell each where it sits on the shared time axis
        for n, soni in columns.items():
            soni.time_axis = self._time_axis(n)
        return columns

    def _time_axis(self, name):
        """ Where a sonification sits on the figure's time axis, for plots

        Returns:
          time_axis (:obj:`dict` or :obj:`None`): the `'span'` of its
            time axis, and the stretch of it `'played'`, in input time
            units, and its timezone `'tz'` as for :meth:`_time_zone`, or
            :obj:`None` where it has no time limits. A
            :obj:`'fit'` sonification spans and plays its own window.
        """
        lims = self.time_lims.get(name)
        if lims is None:
            return None
        if self._time_scaling(name) == 'fit':
            return {'span': lims, 'played': lims,
                    'tz': self._sonification_zone(name)}
        extent = self._windows_extent() or lims
        return {'span': (min(extent[0], lims[0]), max(extent[1], lims[1])),
                'played': lims, 'tz': self._time_zone()}

    def plot_mapping(self, name=None, show=True, panel_size=None,
                     title=None, **kwargs):
        """Plot constituent sonifications' mapped parameters against
        their input data, with one column per sonification.

        .. note::
            Provisional: this feature is new, and it may change in a
            future release.

        Each column is the plot of
        :meth:`strauss.sonification.Sonification.plot_mapping` for one
        sonification, titled by its name in this figure. Can pass
        `plot_mapping` kwargs to modify the animation templates.

        Args:
          name (`optional`, :obj:`str` or :obj:`list`): name(s) of the
            sonification(s) to plot. Otherwise, plot all.
          show (`optional`, :obj:`bool`): display the figure once made
          panel_size (`optional`, :obj:`tuple`): width and height of each
            panel in inches - `strauss.plotting.PANEL_SIZE` by default
          title (`optional`, :obj:`str`): title across the whole figure

        Returns:
          fig (:obj:`matplotlib.figure.Figure`): the figure
        """
        columns = self._mapping_columns(name)
        if len(columns) == 1:
            (name, soni), = columns.items()
            if panel_size is not None:
                kwargs['panel_size'] = panel_size
            fig = soni.plot_mapping(show=show, title=title or name, **kwargs)
        else:
            fig = plotting.plot_columns(columns, show, panel_size or plotting.PANEL_SIZE,
                                        title, **kwargs)
        self.mapping_figure = fig
        return fig

    def animate_mapping(self, name=None, fname=None, fps=30, dpi=100,
                        highlight=0.5, preview_fps=10, max_panels=6,
                        ffmpeg_output=False, waveform=True, audio_codec='aac',
                        **kwargs):
        """Animate the figure's mapping plot along with its mixed audio.

        .. note::
            Provisional: this feature is new, and it may change in a
            future release.

        Draws the figure of :meth:`plot_mapping`, and runs a playhead
        across every column at the pace of the sonifications, as
        :meth:`strauss.sonification.Sonification.animate_mapping` does
        for one. The video's audio is the `AudioFigure`'s master mix,
        as saved by :meth:`save`, whichever sonifications are shown. The
        playhead waits at the start or end while any caption there is
        spoken. Renders the figure first if needed.

        Args:
          name (`optional`, :obj:`str` or :obj:`list`): name(s) of the
            sonification(s). Otherwise, animate all.
          fname (`optional`, :obj:`str`): the video filename to write,
            as for :meth:`Sonification.animate_mapping`. Otherwise the
            animation data is returned.
          fps, dpi, highlight, preview_fps, max_panels, ffmpeg_output, waveform, audio_codec:
            as for
            :meth:`strauss.sonification.Sonification.animate_mapping`.
            `max_panels` applies to each column, where each column gets
            its own sonification waveform
          **kwargs: passed on to :meth:`plot_mapping`

        Returns:
          anim (:obj:`matplotlib.animation.FuncAnimation`): the preview
          animation, when no `fname` is given
        """
        columns = self._mapping_columns(name)
        if (fname is not None or waveform) and not self.is_rendered:
            # the video and waveform need rendering!
            self.render()
        # run over the mix, ringing out past the duration once rendered
        duration = (self.master_audio.shape[0] / self.samprate
                    if self.is_rendered else self.length)
        # a preview is silent, so has no captions to wait for
        lead, tail = (0. if fname is None
                      else self._caption_audio(position).shape[0] / self.samprate
                      for position in _caption_positions)
        if len(columns) == 1:
            (name, soni), = columns.items()
            kwargs.setdefault('title', name)
            return plotting.animate_mapping(soni, fname, fps, dpi, highlight,
                                            preview_fps, max_panels,
                                            ffmpeg_output, waveform, audio_codec,
                                            write_audio=self.save,
                                            duration=duration, lead=lead,
                                            tail=tail, **kwargs)
        return plotting.animate_columns(columns, duration, self.save, fname,
                                        fps, dpi, highlight, preview_fps,
                                        max_panels, ffmpeg_output, waveform,
                                        audio_codec, lead, tail, **kwargs)

    def list_tables(self):
        """Print the tables available from this figure.

        Lists each sonification with the tables it offers - a single
        table of events for `Events` sonifications, or one per named
        source, with the note it plays, for `Objects`.
        """
        for i, (name, soni) in enumerate(self.sonifications.items()):
            stype = type(soni.sources).__name__
            print(f"\t{i+1}.\t {name} ({stype})")

            if isinstance(soni.sources, sources.Events):
                print(f"\t\t - {soni.sources.n_sources} events")
                continue

            notes, _ = soni._assign_notes()
            # sources voicing a whole chord group their notes
            voices = soni.sources.voices
            for i in range(0, soni.sources.n_sources, voices):
                print(f"\t\t - {soni.sources.names[i]} "
                      f"({' '.join(notes[i:i+voices])})")

    def rename(self, old, new):
        dicts = [self.sonifications, self.levels, self.styles, self.calls,
                 self.windows, self.times, self.time_lims]
        for d in dicts:
            if old in d:
                # rebuilt to keep the order sonifications were added
                items = [(new if k == old else k, v) for k, v in d.items()]
                d.clear()
                d.update(items)
        # object hashes are used as  keys to their sonification
        for h, n in self.figure_hashes.items():
            if n == old:
                self.figure_hashes[h] = new
        # as are play range ends set by the sonification's window
        self.play_range = [new if _is_name_end(v) and v == old else v
                           for v in self.play_range]
            
    def add(self, soni, name=None, level='0dB', style=None):
        """
        Add a sonification to the figure.
        Enforces the common timebase so it can be mixed seamlessly.
        
        Parameters:
            soni: The sonification object.
            name (str): Optional name for the track.
            level (str or float): Mixing level (e.g., '0dB', '-6dB', 0.5).
        """
        # Enforce global timebase on the child
        soni.samprate = self.samprate
        soni.system = self.system
        soni.ring_out = self.ring_out
        
        # Set up channels and channel_arrays on first sonification
        if self.length is None:
            self.length = soni.score.length

            self.channels = channels.audio_channels(setup=self.system,
                                                    surround_mixing=self.surround_mixing)

            self.channel_arrays = {}

            for c in range(self.channels.Nmics):
                self.channel_arrays[str(c)] = Stream(
                    self.length,
                    self.samprate
                )

        if self.sonifications:
            # preliminary check if sonification is consistent with existing timebase
            # TODO: build this out to a better overall system
            pre_soni = list(self.sonifications.values())[0]
            mssg = ''
            if pre_soni.channels.setup != soni.channels.setup:
                mssg += (f"Clashing sonification channel setup: added setup '{soni.channels.setup}' does not "
                         f"match existing '{pre_soni.channels.setup}.'")

            new_length = np.round(soni.score.length, decimals=1)
            old_length = np.round(pre_soni.score.length, decimals=1)
            if old_length != new_length:
                mssg += (f"Clashing sonification length: added duration {new_length} s does not "
                         f"match existing '{old_length} s.'")
            if mssg:
                raise ValueError(mssg)

            
        # Determine key name
        if name is None:
            name = f"sonification_{len(self.sonifications) + 1}"
            
        # will need to re-render now there's a new sonification
        self.is_rendered = False

        # reset flag for reprocessing in style
        # style.reset_processing_flag()
        
        self.sonifications[name] = soni
        self.levels[name] = level
        self.styles[name] = style

        # the shared time axis may have changed
        self.is_stale = True

        self._check_overridden_captions([name])
        
        return name
        
    def set_caption(self, caption, voice=None, position='pre'):
        """ Set a caption for the figure, spoken before or after its audio

        .. note::
            Provisional: this feature is new, and it may change in a
            future release.

        The caption is spoken using text-to-speech (see
        :obj:`strauss.tts_caption`), with a short pause between it and
        the figure content. It is included by :meth:`save`, :meth:`hear`,
        :meth:`notebook_display` and the videos of
        :meth:`animate_mapping`. A figure can have a caption both before
        and after. Calling this again replaces the one at that `position`.

        Where none is set to go before, the captions of the figure's
        sonifications (if any) are spoken instead, one after another in
        the order they were added (see :ref:`captioning individual
        sonifications <sonification-captions>`). Setting a caption
        there overrides these, with a warning.

        Args:
          caption (:obj:`str`): the text to speak. :obj:`''` gives no
            caption, whether or not the sonifications have their own,
            and :obj:`None` returns to using constituents' captions
            (see :ref:`captioning individual sonifications
            <sonification-captions>`) for any available in the case
            of a pre-caption, otherwise the caption is skipped.
          voice (`optional`): the text-to-speech voice, in the form the
            current engine expects (see
            :func:`strauss.tts_caption.getVoices`). Defaults to any
            set for the sonifications' captions if using those
            (their `ttsmodel`), or otherwise the engine's default. A
            caption after the audio defaults to the voice of that before
          position (`optional`, :obj:`str`): :obj:`'pre'` to speak it
            before the figure's audio, or :obj:`'post'` for after

        Raises:
          TypeError: if the caption is not a string or :obj:`None`
          ValueError: if the position is not recognised
        """
        if position not in _caption_positions:
            raise ValueError(f"Caption position '{position}' is not recognised, "
                             f"choose from {list(_caption_positions)}.")
        if caption is not None and not isinstance(caption, str):
            raise TypeError("caption must be a string, or None (to use the "
                            f"sonifications' captions), not {type(caption).__name__}.")
        # spoken on output, so there's no need to re-render or remix
        self.captions[position] = (caption, voice)
        if position == 'pre':
            self._check_overridden_captions(self.sonifications)

    def _check_overridden_captions(self, names):
        """ Warn if the figure's caption overrides those of sonifications

        An empty figure caption is a choice to have none, so doesn't warn.

        Args:
          names (:obj:`iterable`): the sonifications to check
        """
        if not (self.captions['pre'][0] or '').strip():
            return
        unused = [name for name in names
                  if str(self.sonifications[name].caption or '').strip()]
        if unused:
            warnings.warn(f"The figure's caption is used instead of those of its "
                          f"sonifications: {unused}. Use set_caption(None) to "
                          "revert to using them.", stacklevel=3)

    def _resolve_caption(self, position='pre'):
        """ The caption to read out: set or concatenated from sonifications

        Args:
          position (:obj:`str`): `'pre'` or `'post'`, the latter only
            having a caption if set

        Returns:
          :obj:`tuple`: `(text, voice)`, with the text empty for no
          caption, and :obj:`None` for the engine's default voice
        """
        caption, voice = self.captions[position]
        if position == 'post':
            caption = (caption or '').strip()
            if caption and voice is None:
                with warnings.catch_warnings():
                    # any clash of voices is warned of for the first caption
                    warnings.simplefilter('ignore')
                    _, voice = self._resolve_caption('pre')
            return caption, voice
        if caption is not None:
            return caption.strip(), voice

        captioned = [soni for soni in self.sonifications.values()
                     if str(soni.caption or '').strip()]
        lines = []
        for soni in captioned:
            line = str(soni.caption).strip()
            # ensure captions are spoken as separate sentences
            if line.rstrip('"\')’”')[-1:] not in tuple('.!?…'):
                line += '.'
            lines.append(line)

        if voice is None:
            voices = [soni.ttsmodel for soni in captioned
                      if soni.ttsmodel is not None]
            if voices:
                voice = voices[0]
                if any(v != voice for v in voices[1:]):
                    warnings.warn("The sonification captions have different "
                                  "voices, but are spoken together using the "
                                  f"first, {voice}. Choose one with set_caption.",
                                  stacklevel=3)
        return '\n'.join(lines), voice

    def _caption_audio(self, position='pre'):
        """ Make a caption's audio, with the pause between it and the content

        Args:
          position (:obj:`str`): `'pre'` or `'post'`

        Returns:
          audio (:obj:`ndarray`): (samples, channels), peaking at 1, and
            of no samples without a caption
        """
        nchan = self.channels.Nmics
        text, voice = self._resolve_caption(position)
        if not text:
            return np.zeros((0, nchan))
        speech = caption_audio(text, self.samprate, voice)
        # captions placed front & centre
        panenv = np.array([self.channels.mics[i].antenna(0, 0.5*np.pi)
                           for i in range(nchan)])
        audio = speech[:, None] * panenv
        peak = np.abs(audio).max(initial=0)
        if peak > 0:
            audio /= peak
        pause = int(_caption_pause*self.samprate)
        return np.pad(audio, ((0, pause) if position == 'pre' else (pause, 0), (0, 0)))

    def _output_audio(self, embed_caption=True):
        """ The total audio to output, including content and any captions

        Kept apart from `master_audio`, so that times in the mix (e.g. of
        ticks) are from the start of the play range.
        """
        if not embed_caption:
            return self.master_audio
        pre, post = (self._caption_audio(position) for position in _caption_positions)
        if not (pre.shape[0] or post.shape[0]):
            return self.master_audio
        return np.concatenate([peak_to_int32(pre), self.master_audio,
                               peak_to_int32(post)])

    def add_ticks(self, increment=None, duration=0.04, level=0.25):
        """ Add ticks marking regular steps of the play range

        .. note::
            Provisional: this feature is new, and it may change in a
            future release.

        Ticks are short transients, like tick marks on a plot's axis,
        mixed into the figure's audio when it is rendered, at round
        multiples of `increment` across the whole play range (see
        :meth:`set_play_range`), or at given positions. Calling this
        again replaces the figure's ticks.

        Args:
          increment (`optional`, :obj:`float` or iterable): step between
            ticks, in the input time units of the play range, or (as
            matplotlib's `set_xticks`) the tick positions themselves,
            those outside the play range being dropped. For datetimes,
            can be a :obj:`datetime.timedelta`, a number of days, or
            specific datetimes to tick. Chosen automatically where not
            given, always as a fixed length of time (so not months or
            years, which vary).
          duration (`optional`, :obj:`float`): length of each tick in
            seconds
          level (`optional`, :obj:`float` or :obj:`str`): tick volume
            relative to the loudest peak of the mix, as an amplitude
            from 0 to 1 or a string in decibels, e.g. :obj:`'-12 dB'`

        Raises:
          ValueError: if `increment` or `duration` is not positive
        """
        increment = check_tick_settings(increment, duration, self._time_zone(),
                                        self._datetime_format())
        self.ticks = {'increment': increment, 'duration': duration,
                      'level': level, 'muted': False}

        # change in state, need to remix (sonifications aren't re-rendered)
        self.is_rendered = False

    def mute_ticks(self, mute=True):
        """ Mute (or unmute) the figure's ticks, keeping their settings

        Args:
          mute (`optional`, :obj:`bool`): :obj:`False` to unmute
        """
        if not self.ticks:
            raise ValueError("The figure has no ticks, see add_ticks.")
        self.ticks['muted'] = bool(mute)
        # change in state, need to remix (sonifications aren't re-rendered)
        self.is_rendered = False

    def remove_ticks(self):
        """ Remove the figure's ticks and their settings (see :meth:`add_ticks`) """
        self.ticks = None
        # change in state, need to remix (sonifications aren't re-rendered)
        self.is_rendered = False

    def get_tick_times(self):
        """ Get where the figure's ticks fall

        Returns:
          :obj:`tuple`: `(values, times)`, the :obj:`ndarray` of each
          tick in the input time units of the play range (a
          :obj:`pandas.DatetimeIndex` for datetimes), and in seconds
          of the audio

        Raises:
          ValueError: if the figure has no ticks, or no play range to
            place them on, or they would fall closer together than
            their duration
        """
        if not self.ticks:
            raise ValueError("The figure has no ticks, see add_ticks.")
        prange = self._play_range()
        if prange is None:
            raise ValueError("The figure has no time data to place ticks on. "
                             "Set the play range with set_play_range.")
        lo, hi = prange
        inc = self.ticks['increment']
        tz = self._time_zone()
        values = tick_positions(lo, hi, inc, tz)
        times = (values - lo) / (hi - lo) * self.length
        if (values.size > 1) and (np.diff(times).min() < self.ticks['duration']):
            spacing = "at those positions" if np.ndim(inc) > 0 else f"every {inc}"
            raise ValueError(f"Ticks {spacing} would fall closer together "
                             f"than their {self.ticks['duration']} s duration. "
                             "Use a larger increment.")
        if tz is not False:
            values = datetimes.restore(values, tz)
        return values, times

    def _make_ticks(self):
        """ Make the tick audio, as (samples, channels), peaking at 1 """
        _, times = self.get_tick_times()
        # ticks sound from the front centre
        panenv = np.array([self.channels.mics[i].antenna(0, 0.5*np.pi)
                           for i in range(self.channels.Nmics)])
        return tick_audio(times, self.ticks['duration'], self.samprate, panenv)

    def remove(self, name):
        """Remove a sonification from the figure.

        A play range end set by its window (see :meth:`set_play_range`)
        stays where it was, at the window's start or end.
        """
        for i, val in enumerate(self.play_range):
            if _is_name_end(val) and val == name:
                self.play_range[i] = float(self.windows[name][i])
        if name in self.sonifications:
            del self.sonifications[name]
        for d in (self.levels, self.styles, self.calls, self.windows,
                  self.times, self.time_lims):
            d.pop(name, None)
        # so that sonifying the same data again adds it afresh
        self.figure_hashes = {h: n for h, n in self.figure_hashes.items()
                              if n != name}

        # change in state, need to re-render
        self.is_rendered = False
        self.is_stale = True

    def _time_scaling(self, name, call=None):
        """ How a sonification's time data is scaled to the figure

        A sonification sonified with no time data of its own, its point
        index standing in for time, is :obj:`'fit'` unless it is the
        first, there being no other sonification to share time with.

        Args:
          name (:obj:`str` or :obj:`None`): the sonification, or
            :obj:`None` for one not yet added (so added last)
          call (`optional`, :obj:`dict`): its stored call, if not yet
            kept by the figure

        Returns:
          time_scaling (:obj:`str`): :obj:`'shared'` or :obj:`'fit'`
        """
        call = call or self.calls.get(name, {'kwargs': {}})
        scaling = call['kwargs'].get('time_scaling', _kw_defaults['time_scaling'])
        first = (not self.sonifications) or (name == next(iter(self.sonifications)))
        if call.get('implicit_time') and not first:
            scaling = 'fit'
        return scaling

    def _shared_windows(self, extra=None):
        """ The windows on the shared time axis

        The window of each :obj:`'shared'` sonification or that of
        the first :obj:`'fit'`-type if none are included, to provide
        units for time axes. Windows with no finite time data, and
        sonifications that don't map time (or time-evo), are left out.

        Args:
          extra (`optional`, :obj:`tuple`): the window of a shared
            sonification not yet added, to include

        Returns:
          windows (:obj:`dict`): (start, end) of each, by name, with
            `extra` under :obj:`None`
        """
        wins = {n: self.windows.get(n) for n in self.sonifications}
        wins[None] = extra
        wins = {n: w for n, w in wins.items()
                if (w is not None) and np.all(np.isfinite(w))}
        shared = {n: w for n, w in wins.items()
                  if (n is None) or (self._time_scaling(n) == 'shared')}
        if shared:
            return shared
        else:
            return dict(list(wins.items())[:1])

    def _windows_extent(self, extra=None):
        """ Find the extent of the windows on the shared time axis

        Spans the windows of :meth:`_shared_windows`.

        Args:
          extra (`optional`, :obj:`tuple`): the window of a shared
            sonification not yet added, to include

        Returns:
          extent (:obj:`tuple` or :obj:`None`): (start, end), or
            :obj:`None` where no window counts towards it
        """
        wins = self._shared_windows(extra).values()
        if not wins:
            return None
        return (min(w[0] for w in wins), max(w[1] for w in wins))

    def get_play_range(self, as_numbers=False):
        """ Get the play range: the stretch of the shared time axis heard

        .. note::
            Provisional: this feature is new, and it may change in a future
            release.

        The play range is mapped onto the figure's duration. Ends not
        set by :meth:`set_play_range` autoscale to the extent of the
        sonifications' windows.

        Args:
          as_numbers (`optional`, :obj:`bool`): give datetimes as the
            numbers used internally, i.e. days since the epoch
            (1970-01-01 UTC)

        Returns:
          play_range (:obj:`tuple` or :obj:`None`): (lo, hi), in input
            time units (as :obj:`pandas.Timestamp` for datetimes), or
            :obj:`None` where an end scales to the windows but no
            sonification has time data to scale it to

        Raises:
          ValueError: if the play range resolves to `lo` >= `hi`
        """
        prange, tz = self._play_range(), self._time_zone()
        if (prange is None) or (tz is False) or as_numbers:
            return prange
        return tuple(datetimes.restore(prange, tz))

    def get_windows(self, as_numbers=False):
        """ Get each sonification's window: the stretch of time it covers

        .. note::
            Provisional: this feature is new, and it may change in a future
            release.

        This is the extent of any time data, unless time limits are set by
        the style, e.g. time after which to add a tail after last event.

        Args:
          as_numbers (`optional`, :obj:`bool`): give datetimes as the
            numbers used internally, i.e. days since the epoch
            (1970-01-01 UTC)

        Returns:
          windows (:obj:`dict`): (start, end) of each by sonification name,
            in input time units (as :obj:`pandas.Timestamp` where on a time
            axis of datetimes), or :obj:`None` for one with no time data
        """
        windows = {}
        for name in self.sonifications:
            window = self.windows.get(name)
            if (window is None) or not np.all(np.isfinite(window)):
                windows[name] = None
                continue
            tz = (self._time_zone() if self._time_scaling(name) == 'shared'
                  else self._sonification_zone(name))
            windows[name] = (window if (tz is False) or as_numbers
                             else tuple(datetimes.restore(window, tz)))
        return windows

    def _play_range(self, extra=None):
        """ Resolve the play range, see :meth:`get_play_range`

        Args:
          extra (`optional`, :obj:`tuple`): the window of a shared
            sonification not yet added, to autoscale to as well
        """
        wins = list(self._shared_windows(extra).values())
        extent = self._windows_extent(extra)
        if extent is not None and extent[0] == extent[1]:
            # a single moment, e.g. one event, has no extent to scale to.
            # Centre it in a play range one time unit wide
            extent = (extent[0] - 0.5, extent[1] + 0.5)

        resolved = []
        for i, val in enumerate(self.play_range):
            if _is_name_end(val):
                # the start or end of that sonification's window
                resolved.append(float(self.windows[val][i]))
            elif not wins and ((val is None) or (val is _OVERLAP)
                               or isinstance(val, str)):
                # nothing to scale to
                return None
            elif val is None:
                resolved.append(float(extent[i]))
            elif val is _OVERLAP:
                # the last window to start, or the first to end
                resolved.append(float(max(w[0] for w in wins) if i == 0
                                      else min(w[1] for w in wins)))
            elif isinstance(val, str):
                # a percentage of the extent, from its start
                frac = float(val.strip().rstrip('%')) / 100.
                resolved.append(extent[0] + frac*(extent[1] - extent[0]))
            else:
                resolved.append(float(val))

        if resolved[0] >= resolved[1]:
            given, shown = self.play_range, [f"{r:g}" for r in resolved]
            tz = self._time_zone()
            if tz is not False:
                shown = [str(t) for t in datetimes.restore(resolved, tz)]
                # ends set as datetimes are kept as numbers
                given = [val if isinstance(val, (str, _Overlap, type(None))) else t
                         for val, t in zip(given, shown)]
            raise ValueError(f"The play range {given} resolves to "
                             f"({shown[0]}, {shown[1]}), i.e. a start "
                             "occurs after its end.")
        return tuple(resolved)

    def set_play_range(self, lo=None, hi=None, auto=False):
        """ Set the play range: the stretch of the shared time axis heard

        .. note::
            Provisional: this feature is new, and it may change in a
            future release.

        The play range is mapped onto the figure's duration, and data
        outside it is not heard. As with :meth:`matplotlib.axes.Axes.set_xlim`,
        the limits can be given as a tuple `(lo, hi)`, a limit given as
        :obj:`None` is left as it was, and limits never set autoscale to
        the extent of the sonifications' windows. `time_scaling='fit'`
        only dictates the play range if it is the first sonification set in
        a figure where all sonifications use this setting. Last-set limits
        are used by the current figure, whether given here or by `auto`.

        A limit given as a sonification's name follows the start (for
        `lo`) or end (for `hi`) of its window, e.g. `('survey', 'flares')`
        to play from the start of `survey` to the end of `flares`. If
        that sonification is removed, the limit stays put.

        Args:
          lo, hi (`optional`, :obj:`float` or :obj:`str`): start and end
            of the play range, in input time units (after any time
            mapping functions), as percentage strings of the windows'
            extent, e.g. :obj:`'0%'` for its start, or :obj:`'120%'` to
            add a tail a fifth its length, or as the name of a
            sonification on the shared time axis. For datetimes, also a
            datetime or string of one, in the axis' timezone if it has
            none. Strings are read in the same day and month order as
            existing time data. Numbers are taken as days since the epoch
            (1970-01-01 UTC). `lo` can instead be a tuple `(lo, hi)`, with
            `hi` not given
          auto (`optional`, :obj:`bool` or :obj:`str`): :obj:`True`
            returns both ends to autoscaling over every window, and
            :obj:`'overlap'` scales them to where every window overlaps,
            from the last to start to the first to end. Applied before
            setting any `lo` or `hi` given

        Raises:
          ValueError: if `lo` is a tuple not of length 2 or `hi` is also
            given, `auto` is not one of its options, an end is a string
            that is neither a percentage nor the name of a sonification
            on the shared time axis, or the play range resolves to
            `lo` >= `hi`
        """
        if isinstance(lo, (tuple, list)):
            if (len(lo) != 2) or (hi is not None):
                raise ValueError("Give the play range as a tuple (lo, hi), "
                                 "or as separate lo and hi.")
            lo, hi = lo
        if auto is True:
            new = [None, None]
        elif auto == 'overlap':
            new = [_OVERLAP, _OVERLAP]
        elif auto is False:
            new = list(self.play_range)
        else:
            raise ValueError(f"auto={auto!r} is not one of True, False or "
                             "'overlap'.")
        shared = self._shared_windows()
        for i, val in enumerate((lo, hi)):
            if val is None:
                continue
            date = None if val in shared else datetimes.convert_one(
                val, self._time_zone() or None, **self._datetime_format())
            if date is not None:
                if shared and self._time_zone() is False:
                    raise ValueError(f"Play range end '{val}' is a datetime, but "
                                     "the figure's times are numbers.")
                val = date
            if _is_name_end(val) and val not in shared:
                raise ValueError(f"Play range end '{val}' must be a number, "
                                 "a percentage string such as '120%', a datetime, or the "
                                 "name of a sonification on the shared time "
                                 f"axis: {list(shared)}.")
            if isinstance(val, str) and not _is_name_end(val):
                try:
                    float(val.strip().rstrip('%'))
                except ValueError:
                    raise ValueError(f"Play range end '{val}' is not a "
                                     "percentage, such as '120%'.") from None
            new[i] = val

        old = self.play_range
        self.play_range = new
        try:
            self._play_range()
        except ValueError:
            self.play_range = old
            raise

        # the sonifications need re-running for the new time axis
        self.is_stale = True
        self.is_rendered = False

    def _time_lims(self, name):
        """ The input time limits a sonification should now be built with """
        window = self.windows.get(name)
        if (window is None) or not np.all(np.isfinite(window)):
            return None
        if self._time_scaling(name) == 'fit':
            return window
        return self._play_range()

    def _refresh(self):
        """ Re-run the sonifications whose time limits have changed

        Changing the shared time axis (adding or removing a sonification,
        or setting the play range) changes where each sonification's
        time data falls in its duration, and so which events are heard
        and merged. Re-running is put off until the audio or its tables
        and plots are next needed. A sonification added with
        :meth:`add` rather than :meth:`sonify` is not re-run.
        """
        if not self.is_stale:
            return
        for name in list(self.sonifications):
            if name not in self.calls:
                continue
            lims = self._time_lims(name)
            if lims == self.time_lims.get(name):
                continue
            call = self.calls[name]
            sonpars, style, args = self._prepare(call['args'], call['kwargs'])
            soni, window, lims, _ = self._build(sonpars, style, args, call, name=name)
            soni.samprate = self.samprate
            soni.system = self.system
            soni.ring_out = self.ring_out
            self.sonifications[name] = soni
            self.windows[name] = window
            self.time_lims[name] = lims
            self.is_rendered = False
        self.is_stale = False
            
    def set_level(self, name, level):
        """
        Update the mixing level for a specific sonification.
        
        Parameters:
            name (str): The name of the sonification.
            level (str or float): The new level (e.g., '-3dB', 0.8).
        """
        if name in self.sonifications:
            self.levels[name] = level
            
            # change in state, need to re-render
            self.is_rendered = False

        else:
            raise KeyError(f"Sonification '{name}' not found in AudioFigure.")

    def _parse_level(self, level):
        """ 
        Parses a mixing level to a linear amplitude fraction.
        
        Supports:
        - Strings ending in 'dB' (e.g., '-6 dB', '-inf dB')
        - Floats/linear fractions (0.0 to 1.0)
        """
        return parse_level(level)

    def render(self, progress=True, normalize='peak'):
        """
        Render the attached sonifications and mix them additively.

        Only sonifications not yet rendered (or re-run since, e.g. for a
        new play range) are rendered; the rest reuse their last render,
        so changing levels or ticks only remixes.

        Parameters:
        normalize (str): 'peak', 'soft', or None to handle clipping.
        """
        self._refresh()

        if progress:
            print('Processing audio figure...')
        self.list_sonifications()
        items = self.sonifications.items()
        for name, soni in tqdm(items) if progress else items:
            self._track(soni)
        # forget tracks of sonifications no longer in the figure
        live = {id(soni) for soni in self.sonifications.values()}
        self._tracks = {k: v for k, v in self._tracks.items() if k in live}

        self._mix()
        self.is_rendered = True

    def _track(self, soni):
        """ A sonification's track, rendering it only if needed

        Returns:
          track (:obj:`ndarray`): (samples, channels), its peak at 1
        """
        cached = self._tracks.get(id(soni))
        # the sonification's own ticks are in its track too
        key = (soni.out_channels.get('0') if soni.is_rendered else None,
               repr(getattr(soni, 'ticks', None)))
        if (cached is not None and soni.is_rendered
                and cached[0][0] is key[0] and cached[0][1] == key[1]):
            return cached[1]
        if not soni.is_rendered:
            soni.render(progress=False)
        track = soni._make_out_array(embed_caption=False)
        nchan = self.channels.Nmics
        if track.shape[1] != nchan:
            name = next(n for n, s in self.sonifications.items() if s is soni)
            raise ValueError(f"Channel mismatch: sonification '{name}' has "
                             f"{track.shape[1]} channels, the figure {nchan}.")
        self._tracks[id(soni)] = ((soni.out_channels['0'],
                                   repr(getattr(soni, 'ticks', None))), track)
        return track

    def _overlays(self):
        """ Audio laid over the mixed sonifications, like a plot's axes

        Returns:
          overlays (:obj:`list`): (audio, level) pairs, audio as
            (samples, channels) peaking at 1, level relative to the
            loudest peak of the sonifications' mix
        """
        overlays = []
        if self.ticks and not self.ticks['muted']:
            overlays.append((self._make_ticks(),
                             self._parse_level(self.ticks['level'])))
        return overlays

    def _mix(self):
        """ Mix the rendered tracks and any overlays into `master_audio` """
        nchan = self.channels.Nmics
        tracks = [self._track(soni) * self._parse_level(self.levels.get(name, 1))
                  for name, soni in self.sonifications.items()]
        # tracks run on past the duration by their own ring-out, so the mix
        # is as long as the longest of them
        mix = np.zeros((max((t.shape[0] for t in tracks), default=0), nchan))
        for track in tracks:
            mix[:track.shape[0]] += track

        # each track's ring-out was cut relative to its own peak, so now cut
        # the mix's relative to the mix's
        nsamp = int(self.length * self.samprate)
        end = nsamp + ring_out_length(mix, nsamp)
        mix = mix[:max(end, nsamp)]

        # overlays sit at their level relative to the sonifications' peak
        vmax = np.abs(mix).max(initial=0)
        if vmax > 0:
            mix /= vmax
        for audio, level in self._overlays():
            # e.g. a tick at the end of the play range sounds in full,
            # into the ring-out
            if audio.shape[0] > mix.shape[0]:
                mix = np.pad(mix, ((0, audio.shape[0] - mix.shape[0]), (0, 0)))
            mix[:audio.shape[0]] += audio * level

        # the loudest peak, including any overlays, sits at full scale, so
        # nothing clips
        self.master_audio = peak_to_int32(mix)

    def notebook_display(self, show_waveform=True):
        if not self.is_rendered:
            self.render()

        # the notebook player only supports up to stereo
        outfmt = mixdown_stereo(self._output_audio(), self.system)
        ipd.display(ipd.Audio(outfmt.T,rate=self.samprate, autoplay=False))

    def hear(self):
        """ Play the mixed audio figure directly to the sound device

        For playback outside a notebook, with any captions. Renders first
        if the figure has not been rendered already, then streams the mix
        to the default sound output (speakers, headphones, etc.) via
        ``sounddevice``, with every channel where the device has
        enough outputs, else mixed down (see :obj:`utilities.play_audio`).
        """
        if not self.is_rendered:
            self.render()
        play_audio(self._output_audio() / INTMAX32, self.samprate, self.system,
                   label="AudioFigure")

    def save(self, fname, master_volume=1., embed_caption=True):
        """ Save the mixed audio figure to a file

        Renders first if the figure has not been rendered already. As
        with `Sonification.save`, a non-WAV extension is converted to
        via ffmpeg, and surround setups are passed through ffmpeg where
        available so that their channel layout is recorded in the
        output.

        Args:
          fname (:obj:`str`) Filename or filepath
          master_volume (:obj:`float` or :obj:`str`) Amplitude of the
            largest volume peak, from 0-1, or an attenuation below the
            maximum volume, specified as a string in decibels, e.g. 
            :obj:`'-6 dB'`
          embed_caption (:obj:`bool`) Whether to include any captions,
            before or after (see :meth:`set_caption`)
        """
        # combine and write out file
        if not self.is_rendered:
            self.render()

        write_audio(fname, self.samprate, self._output_audio(embed_caption),
                    layout=ffmpeg_layout(self.channels.setup),
                    master_volume=master_volume)

        
    def _apply_normalization(self, method):
        """Prevents the additive mix from causing digital clipping (>1.0 or <-1.0)."""
        if method == 'peak':
            # Scales everything down proportionally if it breaches 1.0
            peak = np.max(np.abs(self.master_audio))
            if peak > 1.0:
                self.master_audio /= peak
        elif method == 'soft':
            # Applies a soft-clipping limiter (tanh) for a warmer, compressed mix
            self.master_audio = np.tanh(self.master_audio)
