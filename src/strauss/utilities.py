""" The :obj:`utilities` submodule: useful functions for ``strauss``

This submodule is for useful utility functions used by other
``strauss`` modules. Generally these are not intended for direct
use by the user.
"""
from functools import reduce
import operator
import numpy as np
from scipy.interpolate import interp1d
from contextlib import contextmanager,redirect_stderr,redirect_stdout
from os import devnull
from io import StringIO 
import sys
from scipy.stats import binned_statistic as bs1d
from scipy.io import wavfile
from pathlib import Path
import subprocess as sp
import tempfile
import warnings
from . import datetimes
from matplotlib.ticker import Locator, MaxNLocator

INTMAX32 = pow(2, 31) - 1

# Some utility classes (these may graduate to somewhere else eventually)

class NoSoundDevice:
    """
    Drop-in replacement for sounddevice module if not working,
    so we can still use other functionality.

    Attributes:
      err (:obj:`Exception`): Error message from trying to import
        sounddevice
    """
    def __init__(self, err):
        self.err = err
    def play(self, *args, **kwargs):
        """Dummy function replacing `sounddevice.play` when unavailable.

        Args:
          *args: arguments (ignored)
          **kwargs: keyword-only arguments (ignored)
        """
        raise self.err

try:
    import sounddevice as sd
except (OSError, ModuleNotFoundError) as sderr:
    sd = NoSoundDevice(sderr)

def mixdown_stereo(samples, setup):
    """Mix audio down to two channels for stereo playback

    A mono input is duplicated for both channels. Surround setups
    (:obj:`"5.1"`, :obj:`"7.1"`) take the standard BS.775 approach
    downmix, adding the centre and surround channels of each side to
    the front at -3 dB, Dropping LFE. Ambisonic (:obj:`"ambiX<N>"`)
    setups play their omnidirectional W channel as mono. For any other
    setup with more than two channels, only the first two are kept.

    Args:
      samples (:obj:`numpy.ndarray`): audio of shape (number of
        samples, number of channels), in the channel order of `setup`
      setup (:obj:`str`): the audio setup the channels follow, as
        named for :obj:`strauss.channels.audio_channels`

    Returns:
      out (:obj:`numpy.ndarray`): audio of shape (number of samples, 2),
        which can peak above the input for surround downmixes
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples[:, None]
    nchan = samples.shape[1]
    if setup[:-1] == 'ambiX':
        return np.column_stack([samples[:, 0]]*2)
    if nchan == 1:
        return np.column_stack([samples[:, 0]]*2)
    if setup in ("5.1", "7.1"):
        # left and right channels besides the fronts, by azimuth:
        # 5.1 is FL FR FC LFE SL SR, 7.1 adds the side pair
        lefts, rights = ([4], [5]) if setup == "5.1" else ([4, 6], [5, 7])
        g = np.sqrt(0.5)
        left = samples[:, 0] + g*(samples[:, 2] + samples[:, lefts].sum(1))
        right = samples[:, 1] + g*(samples[:, 2] + samples[:, rights].sum(1))
        return np.column_stack([left, right])
    if nchan > 2:
        print(f"Warning: for a stereo mix of the {nchan}-channel \"{setup}\" "
              "setup, only the first two channels are played, as left and right.")
    return samples[:, :2]

def play_audio(samples, samprate, setup, label="Sonification"):
    """Play audio to the default sound output device

    Streams audio via ``sounddevice`` (via underlying ``PortAudio``
    C-library), blocking until playback ends. Channels play in order
    to the device's outputs, so where the device has enough outputs,
    every channel plays as is (e.g. :obj:`"5.1"` to a 6-channel
    device, whose outputs are taken to follow the standard
    FL FR FC LFE SL SR order). Otherwise, the audio is mixed down to
    stereo with :obj:`mixdown_stereo`, then to mono for a mono output
    device (e.g. a virtual device, such as 'Microsoft Teams Audio').
    Ambisonic setups always play the W channel as mono, since
    direct ambisonic playback to a device isn't supported (yet).
    Device playback issues are reported rather than raising errors.

    Args:
      samples (:obj:`numpy.ndarray`): audio of shape (number of
        samples, number of channels), or 1D for mono, peaking at 1
      samprate (:obj:`int`): sample rate in Hz
      setup (:obj:`str`): the audio setup the channels follow, as
        named for :obj:`strauss.channels.audio_channels`
      label (:obj:`str`): what is playing, for the playback message
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples[:, None]
    nchan = samples.shape[1]

    try:
        device = sd.query_devices(kind='output')
    except Exception:
        device = None
    # without device info, assume a stereo output
    nout = device['max_output_channels'] if device is not None else 2

    if setup[:-1] == 'ambiX':
        print(f"Warning: playing ambisonic audio to a device isn't supported "
              f"yet, so only the omnidirectional W channel of \"{setup}\" is "
              "played, as mono. Use `save` for the full ambisonic audio.")
    if nchan > 1 and nout >= nchan and setup[:-1] != 'ambiX':
        out = samples
    else:
        out = mixdown_stereo(samples, setup)
        if nout == 1:
            out = out.mean(axis=1, keepdims=True)
        # downmixing can push the peak above full scale
        out /= max(1., np.abs(out).max())

    print(f"Playing {label} ({int(np.round(out.shape[0]/samprate))} s): ")
    try:
        sd.play(out, samprate, blocking=1)
    except getattr(sd, 'PortAudioError', ()) as error:
        # PortAudio is there, but the device won't take the audio
        name = device['name'] if device is not None else 'default'
        print(f"Couldn't play to the '{name}' output device: {error}\n"
              "Try another output device, or save the audio with `save`.")
    except (OSError, ModuleNotFoundError) as error:
        print(error)
        print("Playback requires the PortAudio C-library. This may be missing "
              "from your system or \nunsupported in this context. This should "
              "be installed by pip on Windows and OSX automatically with the \n"
              "sounddevice library, but on Linux you may need to install "
              "manually using e.g.:\n\t 'sudo apt-get install libportaudio2.'\n")

class Equaliser:
    def __init__(self):

        self.factor_rms = None
        parpath = Path(f"{Path(__file__).parent}","data","params.csv")
        # Read in parameters for ISO 226:2024 standard.
        pars = np.genfromtxt(parpath, delimiter=',', names=True)
        self.parfuncs = {}
        for c in pars.dtype.names:
            if c == 'freq':
                continue
            self.parfuncs[c] = interp1d(np.log10(pars['freq']),
                                        pars[c],
                                        fill_value='extrapolate')
            
    def get_relative_loudness_norm(self, freq, phon=70.):
        """
        Relative normalisation of sound frequencies
        To compensate for pereceptual loudness, following
        the ISO 226:2024 standard.

        Args:
          freq (:obj:`array-like`) audio frequencies in Hz
          phon (:obj:`float`) listening level for a 1 kHz
            note 

        Returns:
          rnorm (:obj:`array-like`) volume normalisation
            for spectra
        """
        lfreq = np.log10(freq)
        L_U = self.parfuncs['L_U'](lfreq)
        alpha_f = self.parfuncs['alpha_f'](lfreq)
        T_f = self.parfuncs['T_f'](lfreq)

        A = pow(4e-10, 0.3 - alpha_f)
        B = pow(10., (phon)*3e-2) - pow(10, 7.2e-2)
        C = pow(10., alpha_f * 0.1*(T_f + L_U))

        L_f = 10*np.log10(A*B + C)/alpha_f - L_U
        norm = pow(10., (L_f - phon)/20)
        rnorm = norm/norm.max()
        return rnorm

    
# a load of utility functions used by STRAUSS

def nested_dict_reassign(fromdict, todict):
    """
    Recurse through dictionaries and sub-dictionaries in
    `fromdict` and reassign equivalent values in `todict`

    Args
     fromdict (:obj:`dict`): Dictionary containing values
      to assign
     todict (:obj:`dict`): Dictionary containing values
      to be reassigned
    """
    for k, v in fromdict.items():
        if isinstance(v, dict):
            # recurse through nested dictionaries
            nested_dict_reassign(v, todict[k])
        else:
            # reassign todict value
            todict[k] = v

def nested_dict_fill(fromdict, todict):
    """
    Recurse through dictionaries and sub-dictionaries in
    `fromdict` and assign to any entries missing from
    `todict` 
    
    Args:
     fromdict (:obj:`dict`): Dictionary containing values
      to assign
    todict (:obj:`dict`): Dictionary containing values to
      be reassigned
    """
    for k, v in fromdict.items():
        if k not in todict:
            # assign todict value
            todict[k] = v
        elif isinstance(v, dict):
            # recurse through nested dictionaries
            nested_dict_fill(todict[k], v)
            
def nested_dict_idx_reassign(fromdict, todict, idx):
    """
    Recurse through dictionaries and sub-dictionaries of
    iterables in `fromdict` and index value idx to assign
    or replact value in todict
    
    Args:
     fromdict (:obj:`dict`): Dictionary containing values
      to assign
     todict (:obj:`dict`): Dictionary containing values
      to be reassigned
     idx (:obj:`dict`): Index value for retrieving value
      from iterables
    """
    for k, v in fromdict.items():
        if isinstance(v, dict):
            # recurse through nested dictionaries
            nested_dict_idx_reassign(todict[k], v, idx)
        else:
            # reassign todict value
            todict[k] = v[idx]

def reassign_nested_item_from_keypath(dictionary, keypath, value):
    """
    Reassign item in a nested dictionary to value using keypath syntax,
    to traverse multiple dictionaries

    Args:
     dictionary (:obj:`dict`): dict object to reassign values within
     keypath (:obj:`str`): Using filepath syntax on given OS to
       traverse dictionary, i.e 'a/b/c' ('a\\b\\c') corresponds to
       dict['a']['b']['c'] on Unix (Windows).
     value: value to reassign dictionary value with
    """
    p = Path(keypath)
    keylist = list(p.parts)
    get_item = lambda d, kl: reduce(operator.getitem, kl, d)
    get_item(dictionary, keylist[:-1])[keylist[-1]] = value
            
def linear_to_nested_dict_reassign(fromdict, todict):
    """
    Iterate through a linear dictionary to reassign nested values
    using keypaths (d1['a/b/c'] -> d2['a']['b']['c'], d1['a']->d2['a'])

    Args:
     fromdict (:obj:`dict`):
      Dictionary containing values to assign
     todict (:obj:`dict`):
      Dictionary containing values to be reassigned    
    """
    for k, v in fromdict.items():
        reassign_nested_item_from_keypath(todict, k, v)
            
def const_or_evo_func(x):
    """
    If x is callable, return x, else provide a function that just
    returns x

    Args:
      x: input value, either a numerical value or a
      function
    """
    if callable(x):
        return x
    else:
        return lambda y: y*0 + x

def const_or_evo(x,t):
    """
    If x is callable, return x(t), else return x

    Args:
      x: input value, either a numerical value or a
      function
      t (numerical): values to evaluate x function
    """
    if callable(x):
        return x(t)
    else:
        return x

def decimals_for_range(span, steps=1000):
    """Decimal places that resolve a range into a number of steps.

    A quantity is worth reporting to about a thousandth of the range it
    covers, which is finer than any of it is heard. Spatial angles over
    360 degrees are then given to a tenth of a degree, and the same
    angles in cycles to a thousandth of a cycle.

    Args:
      span (:obj:`float`): the range the quantity covers
      steps (`optional`, :obj:`int`): steps to resolve it into

    Returns:
      decimals (:obj:`int`): decimal places to round to, never negative
    """
    if (not np.isfinite(span)) or (span <= 0):
        return 3

    return int(max(0, -np.floor(np.log10(span/steps))))

def amplitude_to_db(amplitude):
    """Express an amplitude in decibels.

    Amplitudes are fractions of the loudest signal, which is 0 dB, and
    silence is minus infinity decibels. Decibels of amplitude are used
    throughout, so a factor of 20 rather than the 10 used for power.

    Args:
      amplitude (:obj:`array-like` or :obj:`float`): amplitude, as a
        fraction of the loudest signal

    Returns:
      db (:obj:`array-like` or :obj:`float`): the amplitude in decibels
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        return 20*np.log10(np.asarray(amplitude, dtype=float))

def db_to_amplitude(db):
    """Express decibels as an amplitude.

    Inverse of :func:`amplitude_to_db`, giving the amplitude as a
    fraction of the loudest signal.

    Args:
      db (:obj:`array-like` or :obj:`float`): a level in decibels

    Returns:
      amplitude (:obj:`array-like` or :obj:`float`): the corresponding
      amplitude
    """
    return pow(10., np.asarray(db, dtype=float)/20.)

def parse_level(level):
    """Express a level as a linear amplitude.

    Accepts a level as an amplitude fraction, or as a string in
    decibels relative to full scale, e.g. :obj:`'-6 dB'`. :obj:`'-inf dB'`
    is silence.

    Args:
      level (:obj:`str` or :obj:`float`): the level, either a linear
        amplitude (typically 0-1) or a string ending in :obj:`'dB'`

    Returns:
      amplitude (:obj:`float`): the corresponding linear amplitude

    Raises:
      ValueError: if a string is neither a number nor a decibel value
      TypeError: if the level is not a string or a number
    """
    if isinstance(level, str):
        level_clean = level.strip().lower()
        if level_clean.endswith('db'):
            db_str = level_clean[:-2].strip()
            if db_str == '-inf':
                return 0.0
            try:
                return float(db_to_amplitude(float(db_str)))
            except ValueError:
                raise ValueError(f"Invalid dB format: {level}")
        # specific case for just a number in string format
        try:
            return float(level)
        except ValueError:
            raise ValueError(f"Unknown level format: {level}")
    elif isinstance(level, (int, float, np.number)):
        return float(level)
    else:
        raise TypeError(f"Level must be str or float, got {type(level)}")

def rescale_values(x, oldlims, newlims):
    """
    Rescale x values defined by limits oldlims to new limits newlims

    Values are clipped by `oldlims`. Where `oldlims` are equal,
    instead take the midpoint of the new range.

    Args:
      x (array-like): Array of input values
      oldlims (:obj:`tuple`): tuple representing the original limits
      of `x` (low, high)
      newlims (:obj:`tuple`): tuple representing the new limits

    Returns:
      x_rs (array-like): Rescaled array
    """
    olo, ohi = oldlims
    nlo, nhi = newlims
    if ohi == olo:
        # no extended range to rescale by (e.g. every value is the same)
        # so just take middle of new range
        return np.full(np.shape(x), 0.5*(nlo + nhi))
    descale = np.clip((x - olo) / (ohi-olo), 0 , 1)
    return (nhi-nlo)*descale + nlo
    
def resample(rate_in, samprate, wavobj):
    """
    Resample audio from original samplerate to required samplerate

    Args:
      rate_in (:obj:`int`) sample rate of input wave object
      samprate (:obj:`int`) desired sample rate for output
      wavobj (:obj:`tuple`) sample rate, sample array tuple, output
      by `scipy.io.wavfile` function

    Returns:
      new_wavobj (:obj:`tuple`) as `wavobj`, with new sample rate
      and resampled sample values
    """
    duration = wavobj.shape[0] / rate_in

    time_old  = np.linspace(0, duration, wavobj.shape[0])
    time_new  = np.linspace(0, duration,
                            int(wavobj.shape[0] * samprate / rate_in))

    interpolator = interp1d(time_old, wavobj.T)
    new_wavobj = np.round(interpolator(time_new).T).astype(wavobj.dtype)
    return(new_wavobj)

@contextmanager
def suppress_stdout_stderr():
    """
    A context manager that redirects stdout and stderr to devnull
    """
    with open(devnull, 'w') as fnull:
        with redirect_stderr(fnull) as err, redirect_stdout(fnull) as out:
            yield (err, out)


def merge_events_original(duration, max_rate, time, arglist):
    nevents = len(time)
    nbin = int(duration*max_rate)+1
    bins = np.linspace(0,1, nbin)
    newargs = []
    for i in range(len(arglist)):
        mean, _, _ = bs1d(time, arglist[i], statistic='mean', bins=bins)
        newargs.append(mean[~np.isnan(mean)])
    return newargs

def merge_events(duration, max_rate, time, arglist, mode='average',
                 time_index=None, cyclic=None, return_index=False):
    """ Thin events down to a maximum rate.

    Events are sorted by time and grouped into clusters no closer
    together than the maximum rate allows, each cluster then yielding a
    single event. Every cluster sounds at its mean time, which keeps
    events at least a gap apart and so holds the rate to `max_rate`.

    How the remaining properties are decided depends on `mode`:
    `'average'` takes the mean of the cluster, so the event represents
    all of its members but corresponds to no one input event, while
    `'central'` takes them from the member sounding closest to the mean
    time, so the event remains a real data point.

    Args:
      duration (:obj:`float`): sonification duration in seconds
      max_rate (:obj:`float`): maximum events per second
      time (:obj:`ndarray`): event times, as a fraction of the
        sonification length
      arglist (:obj:`list(ndarray)`): input data arrays, one value per
        event
      mode (`optional`, :obj:`str`): `'average'` to average each
        cluster, or `'central'` to take its most central event
      time_index (`optional`, :obj:`int`): index in `arglist` of the
        data mapped to time, which is always averaged so that events
        keep to `max_rate`
      cyclic (`optional`, :obj:`dict`): indices in `arglist` of data
        that wraps around, with entries giving the value it wraps at
        (e.g. 360, for an azimuth in degrees). These are averaged as
        directions rather than as numbers, so that a cluster straddling
        the wrap point does not average to the opposite direction.
      return_index (`optional`, :obj:`bool`): if True, also return how
        the input events fall into clusters. Values that cannot be
        averaged (e.g. names) can be carried through the thinning by
        indexing them with this.

    Returns:
      sort_args (:obj:`list(ndarray)`): merged data arrays, in time order
      clusters (:obj:`dict`, `optional`): describing the cluster behind
      each merged event, with `'central'`, `'first'` and `'last'`
      indexing the input events of its most central, earliest and latest
      members, and `'size'` giving the number of events merged
    """
    min_gap = 1./(max_rate*duration)
    sortdx = np.argsort(time)
    sort_time = time[sortdx]

    start_indices = [0]
    anchor = sort_time[0]

    for i in range(1, len(sort_time)):
        if (sort_time[i] - anchor) >= min_gap:
            start_indices.append(i)
            anchor = sort_time[i]

    start_indices = np.array(start_indices)
    end_indices = np.append(start_indices[1:], len(sort_time))
    cluster_sizes = end_indices - start_indices

    # the event of each cluster sounding closest to the cluster's mean
    # time best represents it, whether or not we take its properties
    mean_times = np.add.reduceat(sort_time, start_indices) / cluster_sizes
    repdx = np.empty(start_indices.size, dtype=int)
    for i in range(start_indices.size):
        lo, hi = start_indices[i], end_indices[i]
        repdx[i] = lo + np.argmin(abs(sort_time[lo:hi] - mean_times[i]))

    cyclic = cyclic or {}

    sort_args = []
    for i in range(len(arglist)):
        sortvals = np.array(arglist[i], dtype=float)[sortdx]

        # non-finite values are left out of the averages, so that one event
        # with missing data does not take its whole cluster with it. A
        # cluster averages to NaN only where none of its members has a value
        good = np.isfinite(sortvals)
        ngood = np.add.reduceat(good.astype(float), start_indices)
        with np.errstate(invalid='ignore', divide='ignore'):
            if (mode == 'central') and (i != time_index):
                merged_values = sortvals[repdx]
            elif i in cyclic:
                # average as a direction, so that a cluster straddling the wrap
                # point averages to the direction it lies in, rather than to the
                # opposite one (e.g. 359 and 1 degrees to 0, not to 180)
                period = cyclic[i]
                phase = 2*np.pi*np.where(good, sortvals, 0.)/period
                sines = np.add.reduceat(np.where(good, np.sin(phase), 0.), start_indices)
                cosines = np.add.reduceat(np.where(good, np.cos(phase), 0.), start_indices)
                merged_values = np.arctan2(sines, cosines) % (2*np.pi)
                merged_values *= period/(2*np.pi)
                merged_values = np.where(ngood > 0, merged_values, np.nan)
            else:
                # time is averaged whatever the mode, to hold the event rate
                merged_values = np.add.reduceat(np.where(good, sortvals, 0.),
                                                start_indices) / ngood
        sort_args.append(merged_values)

    if return_index:
        clusters = {'central': sortdx[repdx],
                    'first': sortdx[start_indices],
                    'last': sortdx[end_indices-1],
                    'size': cluster_sizes}
        return sort_args, clusters

    return sort_args
                
        
def nan_mute_envelope(mask, times, ramp):
    """ Build a gain curve muting the intervals where data is missing.

    Returns the knots of a piecewise-linear curve that sits at full
    volume where a source has data and at zero where it has none, with
    a short ramp between the two so that the transition does not click.

    The ramp down begins at the last sample before the gap, so that
    sample still sounds at full volume, and the ramp up finishes at the
    first sample after it, so that one does too. Where a gap is too
    short to fit both ramps, the curve dips to zero at its midpoint
    instead. A gap running to either end of the data has no sample on
    that side to ramp from, and so simply starts or stays muted.

    Args:
      mask (:obj:`ndarray`): boolean, True where a sample is missing
      times (:obj:`ndarray`): position of each sample on the axis the
        knots are returned in, in ascending order
      ramp (:obj:`float`): duration of the ramps, in the units of `times`

    Returns:
      knots (:obj:`tuple(ndarray)`): the `x` and `y` of the curve, or
        :obj:`None` where nothing is missing and so nothing is muted
    """
    mask = np.asarray(mask, dtype=bool)
    times = np.asarray(times, dtype=float)

    if not mask.any():
        return None

    if mask.all():
        return np.array([times[0], times[-1]]), np.zeros(2)

    # bracket each contiguous run of missing samples, as the padding makes
    # a run at either end of the data show up as a change like any other
    padded = np.concatenate(([False], mask, [False]))
    changes = np.flatnonzero(np.diff(padded.astype(int)))
    starts, ends = changes[0::2], changes[1::2] - 1

    xs = [times[0]]
    ys = [0. if mask[0] else 1.]

    for first, last in zip(starts, ends):
        has_pre, has_post = first > 0, last < mask.size - 1
        pre = times[first-1] if has_pre else None
        post = times[last+1] if has_post else None

        # ramp down from the last sample with data, and up to the next one
        down = min(pre + ramp, times[first]) if has_pre else None
        up = max(post - ramp, times[last]) if has_post else None

        # a gap too short for both ramps dips to zero at its midpoint
        if has_pre and has_post and (down > up):
            down = up = 0.5*(pre + post)

        if has_pre:
            xs += [pre, down]
            ys += [1., 0.]
        if has_post:
            xs += [up, post]
            ys += [0., 1.]

    xs.append(times[-1])
    ys.append(0. if mask[-1] else 1.)

    # knots must be strictly increasing to interpolate between. Sorting the
    # quieter of any pair sharing a position to the front keeps a mute from
    # being widened away by a ramp knot landing on top of it
    xs, ys = np.array(xs, dtype=float), np.array(ys, dtype=float)
    order = np.lexsort((ys, xs))
    xs, ys = xs[order], ys[order]
    unique = np.append(True, np.diff(xs) > 0)

    return xs[unique], ys[unique]


def apply_fades(samples, srate, fdur=0.03):
    """ Apply de-click fades to a sample array

    Args:
      samples (:obj:`ndarray`): array of input sample indices
      samprate (:obj:`int`): Samples per second of audio stream (Hz)
      fdur (`optional`, :obj:`float`): duration of fade in seconds

    Returns:
      out (:obj:`ndarray`): array of output samples
    """
    samps = samples.copy()
    nfade = int(srate*fdur)
    if nfade > 0:
        ramp = np.linspace(0,1,nfade)
        samps[:nfade] *= ramp
        samps[-nfade:] *= ramp[::-1]
    else:
        pass
    return samps


class Capturing(list):
    """
    Context manager for handling stdout (see https://stackoverflow.com/a/16571630)
    """
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = StringIO()
        return self
    def __exit__(self, *args):
        self.extend(self._stringio.getvalue().splitlines())
        del self._stringio    # free up some memory
        sys.stdout = self._stdout

def is_notebook() -> bool:
    """
    check if we are in a notebook environment or not
    """
    try:
        from IPython import get_ipython
        shell = get_ipython().__class__.__name__
        if shell == 'ZMQInteractiveShell':
            return True   # Jupyter notebook or qtconsole
        elif shell == 'google.colab._shell':
            return True   # Google Colab
        elif shell == 'TerminalInteractiveShell':
            return False  # Terminal running IPython
        else:
            return False  # Other type (?)
    except NameError:
        return False      # Probably standard Python interpreter
    except ImportError:
        return False      # IPython not installed


def ffmpeg_layout(setup):
    """Get the `ffmpeg` channel layout name for an audio setup, if it has one

    Args:
      setup (:obj:`str`): the `audio_channels` setup, e.g. `"5.1"`

    Returns:
      layout (:obj:`str`): the `ffmpeg` layout name, or :obj:`None`
    """
    return setup if setup in ('5.1', '7.1') else None


def peak_to_int32(samples):
    """Scale audio so highest amplitude hits `int32` max range

    Use this as a starting point for all generated sonifications
    to allow simpler renormalisation via `master_volume`.

    Args:
      samples (:obj:`numpy.ndarray`): audio samples of any scale, with
        shape (number of samples, number of channels)

    Returns:
      samples (:obj:`numpy.ndarray`): `int32` samples, whose largest
        absolute value is `2**31-1`, or all zero for silent input
    """
    samples = np.asarray(samples, dtype=float)
    peak = np.abs(samples).max() if samples.size else 0.
    if not peak > 0:
        return np.zeros(samples.shape, dtype=np.int32)
    return np.round(samples * (INTMAX32/peak)).astype(np.int32)

def write_audio(fname, samprate, samples, layout=None, master_volume=1.):
    """Write rendered audio samples out to a file

    Writes the samples as a WAV, converting to any other format asked
    for via `ffmpeg`. Where a channel `layout` is given, `ffmpeg` is
    optional to record metadata in the output, as `scipy` only writes a
    plain PCM header which can be ambiguous or incompatible with players.
    The surround pass also drops the samples to 24-bit for wider
    compatibility.

    Args:
      fname (:obj:`str`): filename or filepath. Any extension other
    	than `wav` is converted to by `ffmpeg`, which is then required
      samprate (:obj:`int`): sampling rate of the samples
      samples (:obj:`numpy.ndarray`): `int32` samples to write, with
    	shape (number of samples, number of channels)
      layout (:obj:`str`): optional `ffmpeg` channel layout name to
    	record in the output, e.g. `"5.1"`. Layouts are only named for
    	setups whose channel order already matches `ffmpeg`'s own
      master_volume (:obj:`str` or :obj:`float`): amplitude of the
    	largest volume peak as a fraction of full scale, from 0-1, or a
    	level in decibels below full scale as a string, e.g.
    	:obj:`'-6 dB'`. Samples are assumed peak-normalised to full
    	scale on input, so anything above 1 (or 0 dB) would clip

    Raises:
      ValueError: if `master_volume` is above full scale, or negative
      FileNotFoundError: if a non-WAV format is asked for but `ffmpeg`
        is unavailable to convert to it
      Exception: if `ffmpeg` fails to convert to a non-WAV format
    """
    amp = parse_level(master_volume)
    if not (0. <= amp <= 1.):
        raise ValueError(f"master_volume of {master_volume!r} is outside the "
                         "range 0-1 (-inf to 0 dB).")
    if amp != 1.:
        # scale in float, so that the int32 samples aren't truncated
        samples = (samples.astype(float) * amp).astype(np.int32)

    fsplit = str(fname).split('.')
    if len(fsplit) < 2:
        warnings.warn('No file extension in provided fname. Assuming WAV...')
    ext = fsplit[-1].lower()

    # declared ahead of the input, describing the channels ffmpeg is reading
    layout_args = ['-channel_layout', layout] if layout else []

    if (ext == 'wav') and not layout_args:
        # nothing for ffmpeg to add, so write it directly
        wavfile.write(fname, samprate, samples)
        print(f"Saved {fname}")
        return

    # check we can use ffmpeg binary
    try:
        sp.run(['ffmpeg','-h'],capture_output=1, check=1)
    except FileNotFoundError as e:
        if ext != 'wav':
            raise FileNotFoundError(f"""
            'ffmpeg' not available in the local environment for {ext}
            conversion. This may need to be installed manually. To
            install ffmpeg visit https://www.ffmpeg.org/download.html.
            {str(e)}
            """)
        # a WAV we can always write ourselves, just without the layout
        warnings.warn(f"'ffmpeg' not available in the local environment, "
                      f"so '{layout}' channel layout not explicitly "
                      "recorded in the output metadata, which can cause "
                      "compatability issues. To install ffmpeg visit "
                      "https://www.ffmpeg.org/download.html.")
        wavfile.write(fname, samprate, samples)
        print(f"Saved {fname}")
        return

    with tempfile.NamedTemporaryFile(suffix='.wav') as tmp:
        # now first write the wav to a temporary file
        wavfile.write(tmp.name, samprate, samples)
        # a bit depth only means anything for the uncompressed case
        depth_args = ['-c:a', 'pcm_s24le'] if ext == 'wav' else []
        try:
            # try (naive) convert with ffmpeg
            sp.run(['ffmpeg'] + layout_args + ['-i', f'{tmp.name}']
                   + depth_args + ['-y', f'{fname}'],
                   capture_output=1, check=1)
        except sp.CalledProcessError as e:
            if ext != 'wav':                # if ffmpeg can't do it for whatever reason, raise
                raise Exception(f"""
                'ffmpeg' failed to convert '.wav' to '.{ext}' succesfully:
                {str(e)}
                {e.stderr}""")
            # don't lose a long render over the layout, write it plainly
            warnings.warn(f"'ffmpeg' failed to record the '{layout}' channel "
                          f"layout in the output, writing it without:\n{e.stderr}")
            wavfile.write(fname, samprate, samples)

    print(f"Saved {fname}")


class MinPixelLocator(Locator):
    """Tick locator that thins ticks to a minimum separation on screen.

    A secondary axis converted from a primary one by a function has
    ticks placed evenly in its own values, which can land arbitrarily
    close together on the page where the function is steep, or run past
    the data it describes. 

    Args:
      base_locator (:obj:`matplotlib.ticker.Locator`): locator to take
        candidate ticks from. If `None`, candidates are placed at round
        values about twice as dense as `min_pixels` along the axis, so
        that a stretch of the axis the function compresses keeps as
        many ticks as will fit
      to_pixels (:obj:`callable`): takes tick values to their position
        along the axis in pixels
      min_pixels (:obj:`float`): minimum separation of kept ticks
      min_val (:obj:`float`, optional): lowest tick value to keep
      max_val (:obj:`float`, optional): highest tick value to keep
      log (:obj:`bool`, optional): place candidates by decade, as for
        a frequency in Hz, rather than evenly
      min_ticks (:obj:`int`, optional): fewest ticks to read a scale
        by. Where the usual ticks fall short, denser candidates are
        added wherever they fit, then even steps in place of decades,
        then ticks closer than `min_pixels` - but never closer than
        `0.6*min_pixels`, so fewer remain on an axis too short for them.
        Not applied with a `base_locator`, whose ticks are its own
    """
    def __init__(self, base_locator, to_pixels, min_pixels=40,
                 min_val=None, max_val=None, log=False, min_ticks=3):
        self.base_locator = base_locator
        self.to_pixels = to_pixels
        self.min_pixels = min_pixels
        self.min_val = min_val
        self.max_val = max_val
        self.log = log
        self.min_ticks = min_ticks

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        return self.tick_values(vmin, vmax)

    def _candidates(self, vmin, vmax, log):
        if self.base_locator is not None:
            return [self.base_locator.tick_values(vmin, vmax)]
        if log and vmax > 0:
            # round numbers at each decade - then in 2s and 5s, then
            # every step
            from matplotlib.ticker import LogLocator
            vmin = vmin if vmin > 0 else 1e-3*vmax
            return [LogLocator(subs=subs, numticks=100).tick_values(vmin, vmax)
                    for subs in ((1.,), (1., 2., 5.), tuple(range(1, 10)))]
        # from the usual density up to as dense as could ever fit
        length = abs(np.diff(self.to_pixels([vmin, vmax]))[0])
        nbins = max(int(length / (1.5*self.min_pixels)), 4)
        if self.axis is not None:
            # no axis is longer than its figure, whatever `to_pixels`
            # says - so a mismeasure can't ask for millions of ticks
            # (`.figure.figure`: the root, as the axes may sit in a subfigure)
            longest = 72.*max(self.axis.axes.figure.figure.get_size_inches())
            nbins = min(nbins, max(int(longest / (1.5*self.min_pixels)), 4))
        return [MaxNLocator(nbins=nbins*k, steps=[1, 2, 2.5, 5, 10]).tick_values(vmin, vmax)
                for k in (1, 2, 4, 8)]

    def tick_values(self, vmin, vmax):
        # start from the usual ticks, then fill any stretch of the axis
        # left with room from progressively denser sets - so an evenly
        # spread axis keeps its round steps
        if self.min_val is not None:
            vmin = max(vmin, self.min_val)
        if self.max_val is not None:
            vmax = min(vmax, self.max_val)
        sets = self._candidates(vmin, vmax, self.log)
        base = np.asarray(sets[0], dtype=float)
        kept = self._prune(base, self.min_pixels)
        # only fill to the spacing the usual ticks would have had, were
        # the axis evenly spread, so that one that is stays as it was
        length = abs(np.diff(self.to_pixels([vmin, vmax]))[0])
        nominal = length/max(base.size - 1, 1)
        spacing = max(self.min_pixels, 0.6*nominal)
        for candidates in sets[1:]:
            kept = self._fill(kept, np.asarray(candidates, dtype=float), spacing, nominal)
        if self.base_locator is not None or kept.size >= self.min_ticks:
            return kept

        # too few to read the scale by: take denser candidates wherever
        # they fit, then even steps where decades leave too few (a
        # frequency over less than a decade, say), then let them closer
        tries = [kept]
        for log, spacing in ((self.log, self.min_pixels),
                             (False, self.min_pixels),
                             (False, 0.6*self.min_pixels)):
            ticks = self._dense(self._candidates(vmin, vmax, log), spacing)
            if ticks.size >= self.min_ticks:
                return ticks
            tries.append(ticks)
        return max(tries, key=np.size)

    def _dense(self, sets, spacing):
        """The ticks of `sets` in turn, each kept where it sits `spacing`
        pixels clear of those already kept."""
        kept = self._prune(np.asarray(sets[0], dtype=float), spacing)
        pixels = list(np.asarray(self.to_pixels(kept), dtype=float))
        kept = list(kept)
        for candidates in sets[1:]:
            candidates = self._in_range(np.asarray(candidates, dtype=float))
            for tick, pixel in zip(candidates, np.asarray(self.to_pixels(candidates), dtype=float)):
                if not pixels or np.min(np.abs(np.asarray(pixels) - pixel)) >= spacing:
                    kept.append(tick)
                    pixels.append(pixel)
        return np.array(sorted(kept))

    def _in_range(self, ticks):
        if self.min_val is not None:
            ticks = ticks[ticks >= self.min_val]
        if self.max_val is not None:
            ticks = ticks[ticks <= self.max_val]
        return ticks

    def _fill(self, kept, candidates, spacing, nominal):
        """Add candidates that sit `spacing` pixels clear of every kept tick.

        Only between kept ticks - a finer step beyond the last of them
        reads as a change of step rather than a gap filled - and only
        into gaps well wider than the `nominal` step of the usual ticks.
        """
        candidates = self._in_range(candidates)
        if kept.size > 1:
            candidates = candidates[(candidates > kept.min()) & (candidates < kept.max())]
        if candidates.size == 0:
            return kept
        pixels = np.sort(np.asarray(self.to_pixels(kept), dtype=float))
        # only gaps the function stretches well past the usual take
        # finer ticks, so an evenly spread axis keeps its even steps
        gaps = np.diff(pixels)
        wide = gaps > 1.8*nominal
        edges = [(pixels[i], pixels[i+1]) for i in np.flatnonzero(wide)]
        pixels, kept = list(pixels), list(kept)
        for tick, pixel in zip(candidates, np.asarray(self.to_pixels(candidates), dtype=float)):
            if not any(lo < pixel < hi for lo, hi in edges):
                continue
            if np.min(np.abs(np.asarray(pixels) - pixel)) >= spacing:
                kept.append(tick)
                pixels.append(pixel)
        return np.array(sorted(kept))

    def _prune(self, ticks, spacing):
        ticks = self._in_range(ticks)
        if ticks.size < 2:
            return ticks

        # prune ticks that are too close in screen space
        pixels = np.asarray(self.to_pixels(ticks), dtype=float)
        kept = [ticks[0]]
        last = pixels[0]
        for tick, pixel in zip(ticks[1:], pixels[1:]):
            if abs(pixel - last) >= spacing:
                kept.append(tick)
                last = pixel

        return np.array(kept)


class EdgePrunedLocator(Locator):
    """Tick locator dropping ticks within a margin of the view's ends.

    Panels stacked end to end put the top tick label of one against
    the bottom label of the next. This wraps a locator, dropping any
    tick landing within a fraction of the axis of the end(s) asked for.

    Args:
      base_locator (:obj:`matplotlib.ticker.Locator`): locator to take
        ticks from
      upper (:obj:`float`): fraction of the view interval from its top
        within which ticks are dropped, 0 to keep them all
      lower (:obj:`float`): the same from its bottom
    """
    def __init__(self, base_locator, upper=0.1, lower=0.):
        self.base_locator = base_locator
        self.upper = upper
        self.lower = lower

    def set_axis(self, axis):
        super().set_axis(axis)
        self.base_locator.set_axis(axis)

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        return self.tick_values(vmin, vmax)

    def tick_values(self, vmin, vmax):
        ticks = np.asarray(self.base_locator.tick_values(vmin, vmax), dtype=float)
        lo, hi = min(vmin, vmax), max(vmin, vmax)
        span = hi - lo
        keep = (ticks <= hi - self.upper*span) & (ticks >= lo + self.lower*span)
        return ticks[keep]


def ring_out_length(audio, start, threshold=-60):
    """ Find how many samples after an index in the audio the PCM stream
    falls below a dB threshold.

    Args:
      audio (:obj:`ndarray`): audio of shape (number of samples,
        number of channels)
      start (:obj:`int`): sample the ring-out starts from
      threshold (`optional`, :obj:`float`): level, in dB relative to
        the peak of all the audio, below which it has died away

    Returns:
      length (:obj:`int`): samples after `start` up to and including
        the last above the threshold, 0 where none are
    """
    audio = np.abs(np.asarray(audio)).reshape(len(audio), -1)
    peak = audio.max() if audio.size else 0
    if peak == 0:
        return 0
    loud = np.nonzero(audio[start:].max(axis=1) > peak * 10**(threshold/20))[0]
    return int(loud[-1] + 1) if loud.size else 0


def tick_positions(lo, hi, increment=None, tz=False):
    """ Where ticks fall along a time axis, as for a plot's axis

    Args:
      lo, hi (:obj:`float`): the range ticked, in input time units
      increment (`optional`, :obj:`float` or iterable): step between
        ticks, placed at its round multiples, or (as matplotlib's
        `set_xticks`) the tick positions themselves. Chosen
        automatically where not given, as matplotlib chooses an axis'
        ticks, or for datetimes as a fixed length of time.
      tz (`optional`): timezone of a range of datetimes (see
        :mod:`strauss.datetimes`), :obj:`None` for those without one,
        or :obj:`False` for a range of numbers

    Returns:
      values (:obj:`ndarray`): ticks within [`lo`, `hi`], ascending
    """
    tol = 1e-9 * (hi - lo)
    if np.ndim(increment) > 0:
        values = np.unique(np.asarray(increment, dtype=float).ravel())
    elif tz is not False:
        values = datetimes.tick_dates(lo, hi, increment, tz)
    elif increment is None:
        values = MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    else:
        # with a little tolerance, so ticks on the ends of the range are
        # not lost to rounding
        values = increment * np.arange(np.ceil((lo - tol)/increment),
                                       np.floor((hi + tol)/increment) + 1)
    values = values[(values >= lo - tol) & (values <= hi + tol)]
    # no '-0.'
    return values + 0.


def check_tick_settings(increment, duration, tz=False, datetime_format=None):
    """ Validate :func:`tick_positions` settings, returning `increment`

    Datetimes and durations are converted to numbers, with datetimes having
    no timezone taken to be in `tz`, if any, and strings of them read by
    `datetime_format`, the keywords of :func:`strauss.datetimes.convert_one`.

    Raises:
      ValueError: for a non-positive step or duration, or non-finite
        tick positions
    """
    increment = datetimes.to_days(increment)
    if np.ndim(increment) > 0:
        given = dict(datetime_format or {})
        if not any(v is not None for v in given.values()):
            # go by all of the ticks together, where the data doesn't say
            found = datetimes.read(increment)
            given = {'day_first': found and found[2]}
        dates = [datetimes.convert_one(i, tz or None, **given) for i in increment]
        if any(d is not None for d in dates):
            if any(d is None for d in dates):
                raise ValueError("Tick positions mix datetimes with other values.")
            increment = dates
        increment = np.unique(np.asarray(increment, dtype=float).ravel())
        if not np.all(np.isfinite(increment)):
            raise ValueError("Tick positions must be finite.")
    elif (increment is not None) and not (increment > 0):
        raise ValueError(f"Tick increment must be positive, got {increment}.")
    if not (duration > 0):
        raise ValueError(f"Tick duration must be positive, got {duration}.")
    return increment


def tick_audio(times, duration, samprate, panenv, nsamp=0):
    """ Audio of ticks, short decaying bursts of noise

    The noise is the same each call, so audio remixed with ticks is
    reproducible.

    Args:
      times (:obj:`ndarray`): tick times in seconds
      duration (:obj:`float`): length of each tick in seconds
      samprate (:obj:`int`): sample rate
      panenv (:obj:`ndarray`): gain of the ticks in each channel
      nsamp (`optional`, :obj:`int`): least length of the audio, in
        samples

    Returns:
      audio (:obj:`ndarray`): (samples, channels), peaking at 1 (or
        silent, with no ticks), long enough for the last tick to sound
        in full
    """
    ntick = max(int(duration * samprate), 1)
    start = np.round(np.asarray(times) * samprate).astype(int)
    audio = np.zeros((max(start.max(initial=0) + ntick, nsamp), len(panenv)))
    rng = np.random.default_rng(0)
    burst = 2*(rng.random(ntick) - 0.5) * np.linspace(1, 0, ntick)
    burst /= np.abs(burst).max()
    for i in start:
        audio[i:i + ntick] += np.outer(burst, panenv)
    return audio
