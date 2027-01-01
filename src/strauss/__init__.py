"""STRAUSS (Sonification Tools and Resources for Analysis Using Sound Synthesis)

This module provides a toolkit for *sonification*, i.e. the representation of data using sound."""

from .audio_figure import AudioFigure, get_style
from .plotting import set_plot_theme
from contextvars import ContextVar

__version__ = "1.0.3"

_current_figure = ContextVar('current_figure', default=None)

def _get_current_figure(system='stereo', surround_mixing=None):
    """
    Get the current AudioFigure object, or create one if there isn't one.

    Returns:
        AudioFigure: The AudioFigure object.
    """

    fig = _current_figure.get()

    if fig is None:
        fig = AudioFigure(system=system, surround_mixing=surround_mixing)
        _current_figure.set(fig)

    return fig

def sonify(*args, channels='stereo', surround_mixing=None, **kwargs):
    fig = _get_current_figure(system=channels, surround_mixing=surround_mixing)
    return fig.sonify(*args, **kwargs)

def close():
    _current_figure.set(None)
    
def display():
    fig = _get_current_figure()
    fig.render()
    return fig.notebook_display(True)
    
def hear():
    """Play the current figure's mix directly to the sound device."""
    fig = _get_current_figure()
    fig.hear()

def set_caption(caption, voice=None, position='pre'):
    """Set a spoken caption for the current figure, see :meth:`AudioFigure.set_caption`."""
    _get_current_figure().set_caption(caption, voice, position)

def add_ticks(increment=None, duration=0.04, level=0.25):
    """Add ticks to the current figure, see :meth:`AudioFigure.add_ticks`."""
    fig = _get_current_figure()
    fig.add_ticks(increment, duration, level)

def mute_ticks(mute=True):
    """Mute (or unmute) the current figure's ticks, see :meth:`AudioFigure.mute_ticks`."""
    _get_current_figure().mute_ticks(mute)

def remove_ticks():
    """Remove the current figure's ticks, see :meth:`AudioFigure.remove_ticks`."""
    _get_current_figure().remove_ticks()

def set_play_range(lo=None, hi=None, auto=False):
    """Set the current figure's play range, see :meth:`AudioFigure.set_play_range`."""
    fig = _get_current_figure()
    fig.set_play_range(lo, hi, auto)

def get_play_range(as_numbers=False):
    """Get the current figure's play range, see :meth:`AudioFigure.get_play_range`."""
    fig = _get_current_figure()
    return fig.get_play_range(as_numbers)

def get_windows(as_numbers=False):
    """Get the current figure's sonification windows, see :meth:`AudioFigure.get_windows`."""
    return _get_current_figure().get_windows(as_numbers)

def print_timeline(width=80):
    """Print the current figure's timeline, see :meth:`AudioFigure.print_timeline`."""
    _get_current_figure().print_timeline(width)

def list_sonifications():
    fig = _get_current_figure()
    fig.list_sonifications()

def set_level(name, level):
    fig = _get_current_figure()
    fig.set_level(name, level)

def save(fname):
    fig = _get_current_figure()
    fig.save(fname)
    
def get_fixed_table(name=None, source=None):
    fig = _get_current_figure()
    return fig.get_fixed_table(name, source)
    
def get_table(name=None, source=None, include_input=False, include_unheard=False):
    fig = _get_current_figure()
    return fig.get_table(name, source, include_input, include_unheard)
    
def list_tables():
    fig = _get_current_figure()
    fig.list_tables()

def plot_mapping(name=None, **kwargs):
    fig = _get_current_figure()
    return fig.plot_mapping(name, **kwargs)

def animate_mapping(name=None, **kwargs):
    fig = _get_current_figure()
    return fig.animate_mapping(name, **kwargs)
