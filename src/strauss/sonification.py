""" :obj:`sonification`: generate sonification, combining submodules.

This Submodule handles the combining of all the constituent
subroutines into  a single :obj:`sonification` object that can then
render and output/save the resultant sonification. This handles
feeding of information between :obj:`strauss` modules, including
taking the :obj:`sources` mapping, applying any musical constraints
from :obj:`score` running the :obj:`generators` to make sound and
combining them into the output channels for the overall spatialised
sonificiation.

Todo:
  * Delegate more musical process to the :obj:`score` module
"""

from .stream import Stream
from .notes import notes_to_freqs, rank_notes, note_to_mkey
from .channels import audio_channels
from .score import is_alias
from .sources import (Events, Objects, spatial_angles, display_name, map_func_expression,
                      param_converters, param_lim_dict)
from .utilities import decimals_for_range
from .utilities import const_or_evo, nested_dict_idx_reassign, apply_fades, rescale_values, NoSoundDevice, is_notebook
from . import datetimes
from .utilities import ring_out_length, tick_positions, tick_audio, check_tick_settings
from .utilities import write_audio, ffmpeg_layout, parse_level, peak_to_int32, play_audio, mixdown_stereo
from . import plotting
from .tts_caption import caption_audio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os
import subprocess as sp
import wavio as wav
import IPython.display as ipd
from IPython.display import display
from scipy.interpolate import interp1d
import warnings
from pathlib import Path
import ffmpeg
try:
    if is_notebook:
        from tqdm.notebook import tqdm
    else:
        from tqdm import tqdm
except ModuleNotFoundError:
    tqdm = list



class Sonification:
    """Representing the overall sonification

    This class combines the data sources, musical score constraints
    and generator together to generate and render the ultimate
    sonification for saving or playing in the :obj:`jupyter-notebook`
    environment 


    Todo:
      * Support custom audio setups here too.
    """
    def __init__(self, score, sources, generator, audio_setup='stereo',
                 caption=None, samprate=48000, declick_time=0.03,
                 ttsmodel=None, handle_nans=None, surround_mixing=None,
                 ring_out=0):
        """
        Args:
         score (:class:`~strauss.score.Score`): Sonification :obj:`Score`
    	  object 
         sources (:class:`~strauss.sources.Source`): Sonification
    	  :obj:`Sources` child object (:class:`~strauss.sources.Events`
    	  or :class:`~strauss.sources.Objects`)  
         generator (:class:`~strauss.generator.Generator`): Sonification
    	  :obj:`Generator` child object
    	  (:class:`~strauss.generator.Synthesizer` or
    	  :class:`~strauss.generator.Sampler`)
         audio_setup (:obj:`str` or :obj:`dict`) The requested audio
          setup preset, or a dict of custom channels, to pass to
          :class:`~strauss.channels.audio_channels`
         samprate (:obj:`int`) Integer sample rate in samples per second
          (Hz), typically :obj:`44100` or :obj:`48000` for most audio
    	  applications
         declick_time (:obj:`float`) duration of start and end fades applied
          on save and dispolay to remove audible clicks from sample
          discontinuity
         ttsmodel (:obj:`str`, :obj:`PosixPath` or :obj:`dict`) the
          text-to-speech voice used for captions, in the form the current
          engine expects (see :obj:`tts_caption.getVoices`). Defaults to
          the engine's default voice at render time.
         handle_nans (:obj:`str`) how to treat the audio any source's
          non-finite data corresponds to, either :obj:`'silent'` or
          :obj:`'interpolate'`. Taken from the :obj:`Sources` where not
          given, which is where the data itself is handled - see the
          `handle_nans` argument of
          :meth:`~strauss.sources.Source.__init__`.
         surround_mixing (:obj:`str`) how sources are mixed between the
          channels of a surround or custom setup, :obj:`'vbap'` (the
          default) or :obj:`'cardioid'`, as for
          :class:`~strauss.channels.audio_channels`
         ring_out (:obj:`float`) the longest the audio may run on past
          the end of the score, in seconds, so that sounds still playing
          there (e.g. the release of the final notes) can ring out
          rather than be cut off.  :obj:`0` (the default) cuts the audio
          at the end of the score.
        """

        # sampling rate in Hz
        self.samprate = samprate
        
        # tts model name
        self.ttsmodel = ttsmodel

        # fade duration to de-click audio
        self.declick_time = declick_time
        # longest time sounds may ring out past the end of the score
        self.ring_out = ring_out
        # ticks marking steps of the time data (see add_ticks)
        self.ticks = None
        
        # caption, and its audio once spoken (see caption_channels)
        self.caption = caption
        self._caption_channels = None

        # has this sonification been rendered?
        self._rendered = False
        
        # sonification owns an instance of the Score
        self.score = score
        
        # sonification owns an instance of the Sources
        self.sources = sources

        # sonification owns an instance of the Generator
        self.generator = generator

        # where the the sound is named per source via 'call', 
        # the score's chord is not read
        calls = [str(c) for c in
                 getattr(self.sources, 'mapping', {}).get('call', [])]
        labels = list(dict.fromkeys(calls))
        # whether the source calls the sound, rather than the Score
        self._called = 'call' in getattr(self.sources, 'mapping', {})
        if labels and not self.generator.supports_aliases:
            raise ValueError(f"Sources map 'call' to name the sound they "
                             f"make, but the '{self.generator.gtype}' "
                             "generator does not name its sounds. Use a "
                             "'sampler' or 'speech' generator, or map "
                             "'pitch' to choose from the Score instead.")

        # any sample aliases named in the score must be sounds the
        # generator has, or every source would fail at render
        aliases = getattr(self.score, 'aliases', [])
        if aliases and not self.generator.supports_aliases:
            raise ValueError(f"Score names samples by alias {aliases}, "
                             f"but the '{self.generator.gtype}' generator "
                             "does not support aliases.")

        # a generator that can make a sound to order does so
        if (labels or aliases) and self.generator.makes_aliases:
            self.generator.make_aliases(labels + list(aliases))

        if aliases:
            known = set(self.generator.aliases.values())
            unknown = [a for a in aliases if a not in known]
            if unknown:
                raise ValueError(f"Score uses sample aliases {unknown} that "
                                 "aren't loaded, choose from: "
                                 f"{sorted(known)}")

        # resolve each label, so an unknown one is caught
        # here rather than mid-render. 
        self._call_notes = {}
        if labels:
            unknown = []
            for label in labels:
                try:
                    self._call_notes[label] = self.generator.resolve_alias(label)
                except ValueError:
                    unknown.append(label)
            if unknown:
                raise ValueError(f"Sources 'call' sounds the generator "
                                 f"doesn't have: {unknown}, choose from: "
                                 f"{sorted(self.generator.aliases.values())}")

        # the Sources handle the data, and so decide what is
        # interpolated and which events sound - from here these
        # instructions are taken to part-mute or drop sources.
        self.handle_nans = handle_nans or self.sources.handle_nans
        if handle_nans and (handle_nans != self.sources.handle_nans):
            warnings.warn(f"handle_nans='{handle_nans}' disagrees with the "
                          f"Sources value of '{self.sources.handle_nans}', "
                          "which has already been applied to the data. Pass " 
                          "to the Sources too for correct behaviour.")

        # set up the audio channel routing for the sonification
        self.channels = audio_channels(setup=audio_setup, surround_mixing=surround_mixing)

        # check Generator and Sonification sampling rates match...
        if self.samprate != self.generator.samprate:
            # if not, revert to Generator sampling rate.
            warnings.warn("warning: global and generator sampling rates disagree, " \
            f"reverting to generator value of {self.generator.samprate} Hz")
            self.samprate = self.generator.samprate
        
        # ...and the corresponding Stream objects 
        self.out_channels = {}
        for c in range(self.channels.Nmics):
            self.out_channels[str(c)] = Stream(self.score.length, self.samprate)

    def clear(self):
        """
        Clears the audio buffers in all output channels by setting values to 0.
        This prevents audio from accumulating if render() is called multiple times.
        """
        # Iterate over the dictionary of channels (usually '0', '1', etc.)
        for chan in self.out_channels:
            if hasattr(self.out_channels[chan], 'values'):
                self.out_channels[chan].values[:] = 0.
            # Fallback if the channel is a raw numpy array
            elif isinstance(self.out_channels[chan], np.ndarray):
                self.out_channels[chan][:] = 0.
            
    def _assign_notes(self):
        """Determine the note played by each source, and when.

        Combines the :obj:`Sources` `time` and `pitch` mappings with the
        :obj:`Score` chord sequence to decide which note each source
        sounds, and at what point in the sonification. Used by
        :meth:`render`, and by the table methods so that a table can be
        produced without rendering any audio.

        Note:
          As in :meth:`render`, sources with no `time` mapping are all
          assumed to start at zero and last the full sonification.

        Note:
          Where the score names a sample by alias, the note returned is
          the root note of that sample (see
          :meth:`~strauss.generator.Sampler.resolve_alias`).

        Returns:
          notes (:obj:`list(str)`): note played by each source, in
            scientific pitch notation (e.g. :obj:`'A4'`)
          times (:obj:`ndarray`): start time of each source in seconds
        """
        # determine if time is provided, if not assume all start at zero
        # and last the duration of sonification
        if "time" not in self.sources.mapping:
            self.sources.mapping['time'] = [0.] * self.sources.n_sources
            self.sources.mapping['note_length'] = [self.score.length] * self.sources.n_sources

        # mapped time is a fraction of the sonification length
        times = np.array(self.sources.mapping['time']) * self.score.length

        if 'call' in self.sources.mapping:
            # skip Score specification for call
            notes = [self._call_notes[str(c)]
                     for c in self.sources.mapping['call']]
            return notes, times

        # index each chord
        cbin = np.digitize(self.sources.mapping['time'], self.score.fracbins, 0)
        cbin = np.clip(cbin-1, 0, self.score.nchords-1)

        # pitch rank of each source divided by the number of sources
        # without a pitch mapping, every source plays the lowest note
        pitch = np.asarray(self.sources.mapping.get(
            'pitch', np.zeros(self.sources.n_sources)), dtype=float)
        pitchfrac = np.empty_like(pitch)
        if self.score.pitch_binning == 'adaptive' and np.unique(pitch).size > 1:
            idxs = np.argsort(pitch)
            pitchfrac[idxs] = np.arange(self.sources.n_sources)/self.sources.n_sources
        else:
            # a single pitch value has no ranking to adapt to - ranking it
            # would spread sources over the chord in whatever order they
            # arrived in, so bin it as a fixed pitch, as uniform binning does
            pitchfrac = np.clip(pitch, 0, 9.999999e-1)

        notes = []
        for source in range(self.sources.n_sources):
            chord = self.score.note_sequence[cbin[source]]
            nints = self.score.nintervals[cbin[source]]
            entry = chord[int(pitchfrac[source] * nints)]
            if is_alias(entry):
                # a sample named by alias plays at its home note
                entry = self.generator.resolve_alias(entry)
            notes.append(entry)

        return notes, times

    @property
    def is_rendered(self):
        """:obj:`bool`: whether :meth:`render` has been run yet"""
        return self._rendered

    def render(self, downsamp=1, progress=True):
        """Render the sonification.
        
        Generates the sonification by running the  Synthesizer
        :func:`~strauss.generator.Synthesizer.play` or Sampler
        :func:`~strauss.generator.Sampler.play` functions, and
        combining these into the output channel streams using any
        spatialisation for the specified
        :class:`~strauss.channels.audio_channels`. 

        Args:
          downsamp (optional, :obj:`int`): Optionally downsample
           sources for multi-source sonifications for a quicker test
           render by some integer factor.
        """

        # first, set up empty audio channels, long enough for the score
        # and any ring-out period
        Nsamp = int(self.samprate * self.score.length)
        lastsamp = Nsamp - 1
        Nbuff = Nsamp + int(self.samprate * (self.ring_out or 0))
        Nchan = self.channels.Nmics
        self.out_channels = {str(c): Stream(Nbuff, self.samprate, ltype='samples')
                             for c in range(Nchan)}
        
        # determine the note played by each source and when it starts
        # (this also defaults the time mapping, if none was provided)
        notes, _ = self._assign_notes()

        # get some relevant numbers before iterating through sources
        indices = range(0,self.sources.n_sources, downsamp)

        if progress:
            print('Processing sonification..')
        mute_nans = (self.handle_nans == 'silent')

        for source in tqdm(indices) if progress else indices:

            # a source with no data at all has nothing to sound, so skip
            if mute_nans and self.sources.all_missing(source):
                continue

            # index note properties
            t = self.sources.mapping['time'][source]
            tsamp = int((Nsamp-1) * t)
            if not (0 <= tsamp <= lastsamp):
                # starts outside the audio, skip!
                continue
            note = notes[source]

            # make dictionary for feeding to play function with each notes properties
            sourcemap = {}
            # for k in self.sources.mapping.keys():
            #     sourcemap[k] = self.soures.mapping[k][source]
            nested_dict_idx_reassign(self.sources.mapping, sourcemap, source)

            # the label naming the sound has done its job in choosing the
            # note - it is not a parameter the generator plays with
            sourcemap.pop('call', None)

            sourcemap['note'] = note

            # run generator to play each note
            sstream = self.generator.play(sourcemap)
            playlen = sstream.values.size

            # silence the stretches the source has no data for, ramping in
            # and out so the gaps don't click. Applied before spatialisation
            # so that it costs one multiply rather than one per channel
            if mute_nans:
                nlength = sourcemap.get('note_length',
                                        self.generator.preset.get('note_length'))
                if not isinstance(nlength, (int, float, np.number)) or (nlength <= 0):
                    # the sampler's 'sample' length runs as long as the sample
                    nlength = playlen/self.samprate
                knots = self.sources.mute_envelope(source,
                                                   self.declick_time/nlength)
                if knots is not None:
                    x, y = knots
                    # as with the evolving parameters, the curve is read at
                    # the sample fractions of the note, holding its end value
                    # through the release tail
                    mutenv = interp1d(x, y, bounds_error=False,
                                      fill_value=(y[0], y[-1]))
                    sstream.values = sstream.values * mutenv(sstream.sampfracs)

            # gate an object to the stretch of time it is heard, if not all
            # of it, ramping so the edges don't click. Read at the sample
            # fractions of the note, as its evolving parameters are
            gate = getattr(self.sources, 'gate', None)
            if gate is not None:
                gate_env = self._gate_envelope(gate, sstream.sampfracs, playlen)
                if gate_env is None:
                    continue
                sstream.values = sstream.values * gate_env

            # place source on listener plane (quarter rotation) by default
            polar = 0.5 * np.pi
            if 'pan' in sourcemap:
                # in pan mode, put everything on the 
                azi     = (const_or_evo(sourcemap['pan'], sstream.sampfracs) + 0.5) * np.pi
            else:
                # TODO: generic handling of alias parameters (beyond 3D angles)
                if 'phi' in sourcemap:
                    azi     = const_or_evo(sourcemap['phi'], sstream.sampfracs) * 2 * np.pi
                elif 'azimuth' in sourcemap:
                    azi     = const_or_evo(sourcemap['azimuth'], sstream.sampfracs) * 2 * np.pi
                else:
                    azi     = const_or_evo(self.generator.preset['azimuth'], sstream.sampfracs) * 2 * np.pi
                if 'theta' in sourcemap:
                    polar   = const_or_evo(sourcemap['theta'], sstream.sampfracs) * np.pi
                elif 'polar' in sourcemap:
                    polar   = const_or_evo(sourcemap['polar'], sstream.sampfracs) * np.pi                

            # compute sample indices for truncating notes overshooting the buffer
            trunc_note = min(playlen, Nbuff-tsamp)
            trunc_soni   = trunc_note + tsamp

            # spatialise audio by computing relative volume in each speaker
            for i in range(Nchan):
                panenv = self.channels.mics[i].antenna(azi,polar)
                self.out_channels[str(i)].values[tsamp:trunc_soni] += (sstream.values*panenv)[:trunc_note]

        if Nbuff > Nsamp:
            self._trim_ring_out(Nsamp)

        # any caption is generated when first needed (see caption_channels)
        self._caption_channels = None
        self._rendered = True

    @property
    def caption_channels(self):
        """:obj:`dict`: the spoken caption's :obj:`Stream` for each channel,
        empty if there is no caption.

        Spoken when first needed, rather than on :meth:`render`, as an
        :class:`~strauss.audio_figure.AudioFigure` can use its own
        caption instead.
        """
        key = (self.caption, repr(self.ttsmodel))
        if self._caption_channels is not None and self._caption_channels[0] == key:
            return self._caption_channels[1]
        streams = {}
        if str(self.caption or '').strip():
            speech = caption_audio(self.caption, self.samprate, self.ttsmodel)
            caption_norm = speech.max() or 1.
            for c in range(self.channels.Nmics):
                streams[str(c)] = Stream(speech.shape[0], self.samprate, ltype='samples')

                # place caption straight ahead spatially
                panenv = self.channels.mics[c].antenna(0, 0.5*np.pi)

                cnorm = abs(self.out_channels[str(c)].values).max()/caption_norm
                streams[str(c)].values += (speech*cnorm*panenv)
        else:
            for c in range(self.channels.Nmics):
                streams[str(c)] = Stream(0, self.samprate)
        self._caption_channels = (key, streams)
        return streams

    def _trim_ring_out(self, Nsamp, threshold=-60):
        """ Truncate the period where the audio dies away

        Args:
          Nsamp (:obj:`int`): samples in the score, before the ring-out
          threshold (`optional`, :obj:`float`): level, in dB relative to
            the peak, below which the audio is taken to have died away
        """
        values = np.column_stack([c.values for c in self.out_channels.values()])
        end = Nsamp + ring_out_length(values, Nsamp, threshold)
        for c in self.out_channels:
            trimmed = Stream(end, self.samprate, ltype='samples')
            trimmed.values[:] = self.out_channels[c].values[:end]
            self.out_channels[c] = trimmed

    def _gate_envelope(self, gate, sampfracs, playlen):
        """ Gain curve gating an object to the period in the play range

        Args:
          gate (:obj:`tuple`): (start, end) of the stretch heard, as
            fractions of the object's lifetime. An edge at or beyond the
            lifetime is left open, so the object starts or rings out as
            it would ungated.
          sampfracs (:obj:`ndarray`): sample fractions of the note
          playlen (:obj:`int`): length of the note in samples

        Returns:
          env (:obj:`ndarray` or :obj:`None`): the gain at each sample,
            or :obj:`None` where nothing is heard
        """
        f0, f1 = gate
        if f0 >= f1:
            return None
        ramp = self.declick_time * self.samprate / max(playlen, 1)
        # ramps sit inside the stretch heard, shortened to fit it
        ramp = min(ramp, 0.5*(f1 - f0))
        x, y = [], []
        if f0 > 0:
            x += [f0, f0 + ramp]
            y += [0., 1.]
        if f1 < 1:
            x += [f1 - ramp, f1]
            y += [1., 0.]
        if not x:
            return np.ones_like(sampfracs)
        return np.interp(sampfracs, x, y, left=y[0], right=y[-1])

    def _check_can_tabulate(self):
        """Check the sources carry the mapped values a table needs."""
        if not getattr(self.sources, 'mapped_samples', {}):
            raise Exception("Sources have no mapped values to tabulate - run "
                            "'apply_mapping_functions' on the sources first.")

    def _param_unit(self, key):
        """The unit a mapped parameter is reported in.

        Units come from three places, in order: the table columns that
        replace a mapped parameter with what is heard (`time` in
        seconds, `note` in place of `pitch`), the units spatial angles
        are reported in, and otherwise the `<parameter>_unit` entries of
        the :obj:`Generator` ranges. Anything else, and anything the
        ranges call `unitless`, has no unit to report.

        Args:
          key (:obj:`str`): name of the mapped parameter, or of a table
            column

        Returns:
          unit (:obj:`str`): the unit, or an empty string where the
          quantity has none
        """
        if key in param_converters:
            # the value is converted for reporting, so takes the unit of
            # whatever it is converted into
            return param_converters[key][1]

        if key in spatial_angles:
            return self.sources.table_angle_unit or 'degrees'

        # otherwise ask the generator what it calls this parameter's units
        node = self.generator.preset.get('ranges', {})
        parts = key.split('/')
        for part in parts[:-1]:
            node = node.get(part, {})
            if not isinstance(node, dict):
                return ''
        unit = node.get(f'{parts[-1]}_unit', '')

        return '' if unit == 'unitless' else unit

    def _display_values(self, key, values):
        """Put mapped values into the terms they are reported in.

        A mapped value is not always the quantity worth reporting - a
        spatial angle is a fraction of a turn rather than an angle, and
        `pan` a fraction rather than a share of the output. Parameters
        with an entry in `param_converters` are converted by it, and
        spatial angles by the units angles are reported in. Anything
        else is already in the terms it is reported in.

        Args:
          key (:obj:`str`): name of the mapped parameter
          values (:obj:`array-like` or :obj:`float`): mapped values

        Returns:
          values (:obj:`array-like` or :obj:`float`): the values as they
          are reported
        """
        if key in param_converters:
            convert, _ = param_converters[key]
            return convert(values)

        return self.sources.in_angle_unit(key, values)

    def _display_range(self, key):
        """The range a parameter covers, as it is reported.

        Args:
          key (:obj:`str`): name of the mapped parameter

        Returns:
          span (:obj:`float`): the range it covers, or `None` where the
          parameter has no known limits
        """
        if key in ('time', 'time_evo'):
            return float(self.score.length)

        lims = self.sources.plims.get(key, param_lim_dict.get(key))
        if lims is None:
            return None

        lims = np.asarray(self._display_values(key, np.asarray(lims)),
                          dtype=float)

        return float(abs(np.diff(lims)[0]))

    def _round_numbers(self, table):
        """Round a table's numbers for readability.

        Each column is rounded to the decimal places that resolve its
        range into a thousand steps, so that a column of angles in
        degrees is given to a tenth of a degree and the same angles in
        cycles to a thousandth. Columns whose range is unknown, input
        data among them, are resolved by the values they hold. Times are
        never coarser than 10 ms, however long the sonification.

        Args:
          table (:obj:`pandas.DataFrame`): table to round

        Returns:
          table (:obj:`pandas.DataFrame`): the same table, rounded
        """
        for name in table.columns:
            # Avoid rounding booleans or counts to e.g. 1.0
            if (pd.api.types.is_bool_dtype(table[name])
                    or pd.api.types.is_integer_dtype(table[name])):
                continue
            if not pd.api.types.is_numeric_dtype(table[name]):
                continue

            values = table[name].to_numpy(dtype=float)

            span = self._display_range(name)
            if span is None:
                # no declared range, as for input data in the user's own
                # units, so resolve what the column holds
                finite = values[np.isfinite(values)]
                span = float(finite.max() - finite.min()) if finite.size else 0.

            decimals = decimals_for_range(span)
            if name in ('time', 'time_evo'):
                # times keep to the nearest 10 ms however long the
                # sonification, rather than coarsening with its length
                decimals = max(decimals, 2)

            table[name] = np.round(values, decimals)

        return table

    def _with_units(self, table):
        """Label a table's columns with the units of their contents.

        Columns are a two-level :obj:`pandas.MultiIndex` of name and
        unit, so that units are stored per column rather than formatting
        every entry. This persists with `to_csv`, and is read back with
        `header=[0,1]`.

        Note:
          Columns holding no numerical quantity (e.g. `source`, `note`)
          and input data columns, whose units are the user's own, are
          labelled with an empty unit. Where a mapping function is
          applied to give an input column's values, its unit shows the
          function instead, e.g. `[-log10(input)]`, so the column keeps
          its name.

        Args:
          table (:obj:`pandas.DataFrame`): table with plain columns

        Returns:
          table (:obj:`pandas.DataFrame`): the same table, with name and
          unit columns
        """
        names, units = [], []
        for column in table.columns:
            if column.endswith('_input'):
                # input values are the data as given, in the user's own
                # units, after any mapping function (e.g. '-log10(input)')
                key = column[:-len('_input')]
                expr = map_func_expression(
                    getattr(self.sources, 'map_funcs', {}).get(key), var='input')
                names.append(f'{display_name(key)} (input)')
                units.append('' if expr is None else f'[{expr}]')
            else:
                names.append(display_name(column))
                unit = self._param_unit(column)
                # bracket it, to read as a unit rather than as a second name
                units.append(f'[{unit}]' if unit else '')

        table.columns = pd.MultiIndex.from_arrays([names, units])

        return table

    def event_table(self, include_input=False, include_unheard=False):
        """Tabulate the events of the sonification.

        Produces a table with a row per event, giving the name of the
        source it represents, the time at which it sounds, the note
        played, and the value of each user-specified mapped parameter.
        Parameters added automatically or held at fixed values are
        excluded, and are instead listed by :meth:`fixed_table`.

        Note:
          Rows are ordered in time, whatever order the data was given in.
          The `time` and `note` columns replace any mapped `time` and
          `pitch` parameters, which are internal fractions rather than
          what is heard - `time` is the time of the event in the
          sonification in seconds, and `note` the note it ultimately
          sounds. Spatial angles are given in degrees, or in the
          sonification's `angle_unit` where one was asked for, rather
          than as mapped fractions. The `note` column is ordered by
          pitch, so sorting or ranking it puts low notes before high
          ones whatever their names, and the frequency of each row's
          note in Hz is kept in the table's `attrs['note_frequency']`.
          For a :class:`~strauss.generator.Sampler`, a `sample` column
          names the sample each row sounds, by its alias. A `missing`
          column flags events using interpolated values (see
          `handle_nans`), and a `merged` column gives the number of
          input events each row was merged from by `max_notes_per_sec`,
          its values then aggregated over them (see `merge_mode`). Each
          appears only where some event needs it.

        Args:
          include_input (`optional`, :obj:`bool`): if True, also give the
            input data value of each parameter, before mapping, in a
            column suffixed `'_input'`. Time is given after any mapping
            function, in the units of an :class:`AudioFigure`'s play
            range.
          include_unheard (`optional`, :obj:`bool`): if True, also give
            the events outside the time an :class:`AudioFigure` plays,
            which are not heard, flagged in an `Unheard` column. These
            have no time or mapped values, only names and input values.

        Returns:
          table (:obj:`pandas.DataFrame`): one row per event
        """
        self._check_can_tabulate()
        if not isinstance(self.sources, Events):
            raise TypeError(f"'event_table' is for Events sources, but these "
                            f"sources are {type(self.sources).__name__}.")

        notes, times = self._assign_notes()

        # each event is a source, so is named by it
        table = {'source': self.sources.names,
                 'time': self._display_values('time', times)}

        # a spoken phrase, say, has no meaningful pitch - the note it
        # is stored under dropped from user-facing table
        report_notes = self.generator.sounds_have_pitch
        if report_notes:
            table['note'] = notes

        # sampler's sounds can be named, so say which is used. Where the
        # data named it, that column says it already
        samples = self._sample_names(notes)
        if samples is not None:
            table['call' if self._called else 'sample'] = samples

        # flag the events sounding using interpolated values
        if (self.sources.nan_mask is not None) and np.any(self.sources.nan_mask):
            table['missing'] = np.asarray(self.sources.nan_mask, dtype=bool)

        # flag events standing for several input events, whose values are
        # aggregated over them (see `merge_mode`)
        if getattr(self.sources, 'merged', None) is not None:
            table['merged'] = np.asarray(self.sources.merged, dtype=int)

        for key in self.sources.mapped_quantities:
            if self.sources.origin.get(key, 'mapped') != 'mapped':
                continue
            if key not in ('time', 'time_evo', 'pitch', 'call'):
                # time, pitch and call are already given by the time, note
                # and sound of each row, in the terms actually heard
                table[key] = self._display_values(
                    key, np.asarray(self.sources.mapped_samples[key]))
            if include_input:
                table[f'{key}_input'] = self._input_values(
                    key, self.sources.raw_mapping[key])

        table = pd.DataFrame(table)
        if include_unheard:
            table = self._with_unheard(table, include_input,
                                       self.sources.outside.get('names')
                                       if getattr(self.sources, 'outside', None) else None)
        table = table.sort_values('time', kind='stable', ignore_index=True)
        # order by frequency not alphabetically, as octave starts at C!
        if report_notes:
            table['note'] = pd.Categorical(table['note'],
                                           categories=rank_notes(notes), ordered=True)
        table = self._with_units(self._round_numbers(table))
        if report_notes:
            heard = table['Note'].notna().to_numpy().ravel()
            freqs = np.full(heard.size, np.nan)
            freqs[heard] = notes_to_freqs(table['Note'].to_numpy().ravel()[heard])
            table.attrs['note_frequency'] = freqs

        return table

    def _input_values(self, key, values):
        """ Input values of a parameter, as reported in tables

        Given after any mapping function, as the values actually mapped
        (for time, the units it is placed in, e.g. on an
        :class:`AudioFigure`'s play range). Datetimes are given as such.
        """
        values = np.asarray(values)
        if key in getattr(self.sources, 'map_funcs', {}):
            values = np.asarray(self.sources._apply_map_funcs(key, values.astype(float)))
        if self.sources.datetime_input(key):
            values = datetimes.restore(values, self.sources.datetimes[key])
        return values

    def _with_unheard(self, table, include_input, names=None):
        """ Add rows for the data outside the play time to the table

        Rows have no time or mapped values, as they are not heard:
        only input values any name and obj:`True` in an `Unheard`
        column to distinguish them.

        Args:
          table (:obj:`pandas.DataFrame`): the table of what is heard
          include_input (:obj:`bool`): whether to give input values
          names (`optional`, :obj:`list`): name of each unheard row

        Returns:
          table (:obj:`pandas.DataFrame`): with the unheard rows added
        """
        table['unheard'] = False
        outside = getattr(self.sources, 'outside', None) or {'data': {}}
        data = outside['data']
        n = len(next(iter(data.values()))) if data else 0
        if not n:
            return table

        rows = {'time': np.full(n, np.nan), 'unheard': np.ones(n, dtype=bool)}
        if (names is not None) and ('source' in table):
            rows['source'] = names
        if include_input:
            for key, values in data.items():
                column = f'{key}_input'
                if column in table:
                    rows[column] = self._input_values(key, values)
        rows = pd.DataFrame(rows)

        # keep flags and counts as such, now some rows have none
        for column, dtype in (('missing', 'boolean'), ('merged', 'Int64')):
            if column in table:
                table[column] = table[column].astype(dtype)
        return pd.concat([table, rows], ignore_index=True)

    def _resolve_source(self, source=None):
        """Resolve a source name or index, defaulting to a lone source.

        Args:
          source (`optional`, :obj:`str` or :obj:`int`): name or index of
            the source. Can be omitted where there is only one.

        Returns:
          index (:obj:`int`): index of the source

        Raises:
          KeyError: if omitted where there is more than one source.
        """
        if source is None:
            # one source may be played by several voices of a chord
            if self.sources.n_sources > self.sources.voices:
                raise KeyError("Sonification has more than one source, so a "
                               "'source' is needed. Choose from: "
                               f"{self.sources.names}")
            return 0

        return self.sources.source_index(source)

    def object_table(self, source=None, include_input=False, include_unheard=False):
        """Tabulate the evolution of one object of the sonification.

        Produces a table for a single source, with a row per point in
        its continuous evolution, giving the time and the value of each
        user-specified mapped parameter at that point. Parameters that
        do not evolve hold the same value down their column. Those the
        user did not map are excluded, and are instead listed by
        :meth:`fixed_table`.

        Note:
          Rows are ordered in time, whatever order the data was given in.
          As for :meth:`event_table`, `time` is given in seconds, and
          replaces the mapped `time_evo` parameter, and spatial angles
          are given in degrees, or in the sonification's `angle_unit`
          where one was asked for. The note the
          object plays, its frequency in Hz, and its name, are given by
          the `note`, `note_frequency` and `source` entries of the
          table's `attrs`. A source played as a chord, by a voice per
          note, gives a list of notes and frequencies.

        Args:
          source (`optional`, :obj:`str` or :obj:`int`): name or index
            of the source, as in :attr:`Source.names`. Can be omitted
            where the sonification has only one source.
          include_input (`optional`, :obj:`bool`): if True, also give the
            input data value of each parameter, before mapping, in a
            column suffixed `'_input'`. Time is given after any mapping
            function, in the units of an :class:`AudioFigure`'s play
            range.
          include_unheard (`optional`, :obj:`bool`): if True, also give
            the points outside the time an :class:`AudioFigure` plays,
            which are not heard, flagged in an `Unheard` column. These
            have no time or mapped values, only input values.

        Returns:
          table (:obj:`pandas.DataFrame`): one row per point in the
          object's evolution
        """
        self._check_can_tabulate()
        if not isinstance(self.sources, Objects):
            raise TypeError(f"'object_table' is for Objects sources, but these "
                            f"sources are {type(self.sources).__name__}.")

        index = self._resolve_source(source)

        # objects with nothing evolving have no time base, and so are a
        # single unchanging state
        if 'time_evo' in self.sources.mapped_samples:
            times = np.asarray(self.sources.mapped_samples['time_evo'][index])
            times = self._display_values('time', times * self.score.length)
        else:
            times = np.zeros(1)

        def _down_column(values):
            """Broadcast an unevolving value down the time column."""
            values = np.asarray(values)
            if values.ndim == 0:
                return np.broadcast_to(values, times.shape)
            return values

        table = {'time': times}

        # flag the points sounding at interpolated values
        if (self.sources.nan_mask is not None) and np.any(self.sources.nan_mask[index]):
            table['missing'] = _down_column(
                np.asarray(self.sources.nan_mask[index], dtype=bool))

        for key in self.sources.mapped_quantities:
            if self.sources.origin.get(key, 'mapped') != 'mapped':
                continue
            if key not in ('time', 'time_evo', 'pitch', 'call'):
                # time, pitch and call are already given by the time column
                # and the sound of the object, in the terms actually heard
                table[key] = self._display_values(
                    key, _down_column(self.sources.mapped_samples[key][index]))
            if include_input:
                table[f'{key}_input'] = self._input_values(
                    key, _down_column(self.sources.raw_mapping[key][index]))

        table = pd.DataFrame(table)
        if include_unheard:
            table = self._with_unheard(table, include_input)
        table = table.sort_values('time', kind='stable', ignore_index=True)
        table = self._with_units(self._round_numbers(table))

        notes, _ = self._assign_notes()
        table.attrs['source'] = self.sources.names[index]
        # a source voicing a chord sounds every note 
        voices = self.sources.voices
        if voices > 1:
            first = index - index % voices
            notes = notes[first:first + voices]
        else:
            notes = [notes[index]]
        def one_or_all(values):
            return values[0] if len(values) == 1 else list(values)
        # a spoken phrase has no meaningful pitch
        if self.generator.sounds_have_pitch:
            table.attrs['note'] = one_or_all(notes)
            table.attrs['note_frequency'] = one_or_all(
                [float(f) for f in notes_to_freqs(notes)])
        samples = self._sample_names(notes)
        if samples is not None:
            table.attrs['call' if self._called else 'sample'] = one_or_all(samples)

        return table

    def _sample_names(self, notes):
        """Name the alias for each note, given a generator has them.

        Args:
          notes (:obj:`list(str)`): notes in scientific pitch notation

        Returns:
          samples (:obj:`list(str)` or :obj:`None`): the alias of the
          sample each note plays, or None where the generator does not
          play aliased samples
        """
        if not self.generator.supports_aliases:
            return None
        aliases = self.generator.aliases
        if not aliases:
            return list(notes)
        # a note between the samples' root notes plays the nearest sample
        # (as assigned by the sampler's fill_midi), compared by midi number
        # so sharps and flats agree
        root_notes = list(aliases.keys())
        root_mkeys = np.array([note_to_mkey(n) for n in root_notes])
        samples = []
        for note in notes:
            nearest = np.abs(root_mkeys - note_to_mkey(note)).argmin()
            samples.append(aliases[root_notes[nearest]])
        return samples

    def fixed_table(self, source=None):
        """Tabulate parameters the user did not map.

        Companion to :meth:`event_table`, listing the parameters the
        user did not map - those held at a fixed value, and those
        STRAUSS assigned itself where no mapping was given (`'fixed'`
        and `'auto'` in the `origin` column, respectively) - alongside
        the value each takes.

        Note:
          Across the whole sonification, parameters varying from source
          to source (e.g. the `pitch` assigned to each Object of a
          chord) have no one value to report, and are left out. Given a
          `source`, they take their value for that source, so are
          listed. A source voicing a chord (see :attr:`Source.voices`)
          reports its `note` as the chord's notes, and needs no `source`
          where it is the only one. Spatial angles are given in degrees, or in the
          sonification's `angle_unit` where one was asked for. A `pitch`
          is reported as the `note` it resolves to, being what is
          ultimately heard.

        Args:
          source (`optional`, :obj:`str` or :obj:`int`): name or index
            of a source, as in :attr:`Source.names`, to report values
            for. If omitted, values are reported for the sonification as
            a whole.

        Returns:
          table (:obj:`pandas.DataFrame`): one row per unmapped parameter
        """
        self._check_can_tabulate()

        index = None if source is None else self._resolve_source(source)
        voices = self.sources.voices
        if (index is None) and (self.sources.n_sources == voices):
            # a lone source, though perhaps voiced as a chord
            index = 0
        # the sources sounding the given one: its voices, if a chord
        group = (None if index is None else
                 slice(index - index % voices, index - index % voices + voices))

        rows = []
        for key in self.sources.mapped_quantities:
            origin = self.sources.origin.get(key, 'mapped')
            if origin == 'mapped':
                continue

            if key == 'pitch':
                if self._called or not self.generator.sounds_have_pitch:
                    # single pitch meaningless in this case
                    continue
                # pitch as mapped is meaningless to the user - report note
                notes, _ = self._assign_notes()
                if group is None:
                    values = np.unique(notes).astype(str).tolist()
                else:
                    # a chord's notes are one value, as played together
                    values = [' '.join(np.asarray(notes[group]).astype(str))]
                name = 'note'
            else:
                values = self.sources.mapped_samples[key]
                if group is not None:
                    values = values[group]
                values = np.unique(np.concatenate([np.ravel(v) for v in values]))
                name = key

            if len(values) != 1:
                # not held at one value, so don't claim it is
                continue

            value = self._display_values(key, values[0])

            rows.append({'parameter': display_name(name),
                         'value': value if isinstance(value, str) else
                                  round(float(value),
                                        decimals_for_range(
                                            self._display_range(key) or 0.)),
                         # a row per parameter, so the unit is a column of its
                         # own rather than a second level of the column names
                         'unit': self._param_unit(name),
                         'origin': origin})

        return pd.DataFrame(rows, columns=['parameter', 'value', 'unit',
                                           'origin'])


    def plot_mapping(self, show=True, panel_size=plotting.PANEL_SIZE, min_tick_points=20,
                     title=None, per_source=False, group_gap=0.35, theme=None,
                     waveform=False):
        """Plot each mapped parameter against the input data it came from.

        .. note::
            Provisional: this feature is new, and it may change in a
            future release.

        See :func:`strauss.plotting.plot_mapping`, which draws it.

        One panel per parameter mapped, showing the mapped input data
        against the input data for time. The counterpart to the input
        data axes show the expressed parameter: the time in the
        sonification in seconds along the top, and the parameter along
        the right in relevant units. 

        Events plotted as points, and objects as lines, coloured
        in turn and named in a legend by the sources' `names`. With
        `per_source`, each object instead takes a panel of its own: the
        panels of a parameter stacked end to end, sharing its axes, with
        a gap between one parameter's stack and the next.

        Where a mapping acts on the data as a whole rather than on each
        value (ranking it, say) the far axis is read off the tables
        instead. Where a parameter can't be shown that way at all - its
        mapping folds back on itself over the data (a polar angle over
        more than half a turn, say) - the panel instead shows what
        sounded, from the tables, in place of the input.

        Note:
          Plotting comes from the timing tables, so the plot shows
          the events after any merging of events and handling of missing
          data. Parameters that don't change over the sonification are 
          left out, and listed instead. Out of bound values that are 
          clipped plotted using an indicative arrow.

        Args:
          show (`optional`, :obj:`bool`): display the figure once made
          panel_size (`optional`, :obj:`tuple`): width and height of each
            panel in inches
          min_tick_points (`optional`, :obj:`float`): closest two ticks
            of a converted axis may sit, in points on the page
          title (`optional`, :obj:`str`): title for the figure - the
            name of the sonification, when plotted from an
            :class:`~strauss.audio_figure.AudioFigure`
          per_source (`optional`, :obj:`bool`): for objects, give each
            source its own panel of every parameter
          group_gap (`optional`, :obj:`float`): vertical gap between the
            panels of one parameter and the next, as a fraction of a
            panel's height
          theme (`optional`, :obj:`str` or :obj:`dict`): the theme
            used to plot: `'dark'` or `'light'`, or a theme of its own -
            see :func:`strauss.plotting.plot_theme`. If `None`, the
            default is set by :func:`strauss.set_plot_theme`
          waveform (`optional`, :obj:`bool`): add a bare panel below
            showing the rendered audio's waveform, its channels summed
            and scaled to peak at the panel's edges

        Returns:
          fig (:obj:`matplotlib.figure.Figure`): the figure
        """
        return plotting.plot_mapping(self, show, panel_size, min_tick_points,
                                     title, per_source, group_gap, theme,
                                     waveform)

    def animate_mapping(self, fname=None, fps=30, dpi=100, highlight=0.5,
                        preview_fps=15, max_panels=6, ffmpeg_output=False,
                        waveform=True, audio_codec='aac', **kwargs):
        """Animate the mapping plot along with the sonification.

        .. note::
            Provisional: this feature is new, and may change in a
            future release.

        See :func:`strauss.plotting.animate_mapping`, which draws it.

        Draws the figure of :meth:`plot_mapping`, and runs a playhead
        across it following the sonification. Events emphasised as they
        pass, while each object uses a marker to indicate the 
        instantaneous values.

        Provided a filename, the frames are streamed straight to `ffmpeg`
        and written as a video with the rendered audio - nothing is saved
        in between, so this needs `ffmpeg`. The sonification is rendered
        first if needed.
        Otherwise a preview animation is returned, and shown if run in a
        notebook environment.

        Args:
          fname (`optional`, :obj:`str`): the video file to write, e.g.
            `'mapping.mp4'`. Otherwise, the animation is returned and
            displayed if we are in a notebook environment. The video is
            encoded as H.264, with the audio as `audio_codec`
          fps (`optional`, :obj:`float`): frames per second of the video
          dpi (`optional`, :obj:`float`): dots per inch the frames are
            drawn at, setting the video's size from the figure
          highlight (`optional`, :obj:`float`): time in seconds an event
            takes to fade back after it sounds
          preview_fps (`optional`, :obj:`float`): frames per second of
            the preview
          max_panels (`optional`, :obj:`int`): most panels to animate,
            beyond which their text is too small to read in a frame. A
            panel per source asking for more falls back to a panel per
            parameter, with a warning
          ffmpeg_output (`optional`, :obj:`bool`): print `ffmpeg`'s
            output to screen
          waveform (`optional`, :obj:`bool`): add a bare panel below
            showing the waveform of the audio playing over each frame,
            the channels summed and scaled to peak at the panel's edges
          audio_codec (`optional`, :obj:`str`): the video's audio codec,
            `'aac'` (the default, most widely supported) or `'mp3'`,
            for players without AAC, such as VS Code's notebooks
          **kwargs: passed on to :meth:`plot_mapping`

        Returns:
          anim (:obj:`matplotlib.animation.FuncAnimation`): the preview
          animation, when no `fname` is given
        """
        return plotting.animate_mapping(self, fname, fps, dpi, highlight,
                                        preview_fps, max_panels, ffmpeg_output,
                                        waveform, audio_codec, **kwargs)

    def add_ticks(self, increment=None, duration=0.04, level=0.25, tick_vol=None):
        """ Add ticks marking prescribed steps along the time axis

        .. note::
            Provisional: this feature is new, and it may change in a
            future release.

        Ticks are transient sounds, analogous to ticks on a visual axis,
        and mixed into the sonification's audio on output (:meth:`save`,
        :meth:`hear`, :meth:`notebook_display`), at multiples of
        `increment` across the range of the input time data, or at
        given positions. Calling this again replaces ticks. As for
        :meth:`AudioFigure.add_ticks`.

        Args:
          increment (`optional`, :obj:`float` or iterable): step between
            ticks, in units of the time-mapped input data :obj:`'time'`
            (or :obj:`'time_evo'`), after any mapping function, or the
            tick positions themselves, with those outside the time range
            dropped. For datetimes, a :obj:`datetime.timedelta` or number
            of days, or datetimes. Chosen automatically if unspecified,
            always as a fixed length of time
          duration (`optional`, :obj:`float`): length of each tick in
            seconds
          level (`optional`, :obj:`float` or :obj:`str`): tick volume
            relative to the loudest peak of the sonification, as an
            amplitude from 0 to 1 or a string in decibels, e.g.
            :obj:`'-12 dB'`
          tick_vol (`optional`, :obj:`float`): deprecated alias of
            `level`

        Raises:
          ValueError: if `increment` or `duration` is not positive
        """
        if tick_vol is not None:
            warnings.warn("'tick_vol' is deprecated, use 'level'.",
                          DeprecationWarning, stacklevel=2)
            level = tick_vol
        increment = check_tick_settings(increment, duration, self._time_zone(),
                                        self._datetime_format())
        self.ticks = {'increment': increment, 'duration': duration,
                      'level': level, 'muted': False}

    def _time_zone(self):
        """ The timezone of time data given as datetimes, :obj:`None` for
        those without one, or :obj:`False` where not datetimes """
        key = next((k for k in ('time', 'time_evo')
                    if self.sources.datetime_input(k)), None)
        return False if key is None else self.sources.datetimes[key]

    def _datetime_format(self):
        """ How time data given as strings of datetimes was interpreted, as
        the keywords of :func:`strauss.datetimes.convert_one` """
        formats = self.sources.datetime_formats
        return next((formats[k] for k in ('time', 'time_evo') if k in formats), {})

    def mute_ticks(self, mute=True):
        """ Mute (or unmute) the ticks, keeping their settings

        Args:
          mute (`optional`, :obj:`bool`): :obj:`False` to unmute
        """
        if not getattr(self, 'ticks', None):
            raise ValueError("The sonification has no ticks, see add_ticks.")
        self.ticks['muted'] = bool(mute)

    def remove_ticks(self):
        """ Remove the ticks and their settings (see :meth:`add_ticks`) """
        self.ticks = None

    def get_tick_times(self):
        """ Get where the ticks fall

        Returns:
          :obj:`tuple`: `(values, times)`, the :obj:`ndarray` of each
          tick in the input time units (a :obj:`pandas.DatetimeIndex`
          for datetimes), and in seconds of the audio (after any caption)

        Raises:
          ValueError: if there are no ticks, no time mapping to place
            them on, or they would fall closer together than their
            duration
        """
        if not getattr(self, 'ticks', None):
            raise ValueError("The sonification has no ticks, see add_ticks.")
        lims = getattr(self.sources, 'lims', {})
        k = next((k for k in ('time', 'time_evo') if k in lims), None)
        if k is None:
            raise ValueError("Sonification doesn't have a time base! Only "
                             "sonifications with a 'time' or 'time_evo' "
                             "mapping can have ticks.")
        lo, hi = sorted(lims[k])
        inc = self.ticks['increment']
        values = tick_positions(lo, hi, inc, self._time_zone())
        times = self.score.length * np.asarray(
            rescale_values(values, lims[k], self.sources.plims[k]), dtype=float)
        if (values.size > 1) and (np.diff(np.sort(times)).min() < self.ticks['duration']):
            spacing = "at those positions" if np.ndim(inc) > 0 else f"every {inc}"
            raise ValueError(f"Ticks {spacing} would fall closer together "
                             f"than their {self.ticks['duration']} s duration. "
                             "Use a larger increment.")
        if self._time_zone() is not False:
            values = datetimes.restore(values, self._time_zone())
        return values, times

    def _make_ticks(self):
        """ Make the tick audio, as (samples, channels), peaking at 1 """
        _, times = self.get_tick_times()
        # ticks sound from the front centre
        panenv = np.array([self.channels.mics[i].antenna(0, 0.5*np.pi)
                           for i in range(len(self.out_channels))])
        return tick_audio(times, self.ticks['duration'], self.samprate, panenv)

    def save_stereo(self, fname, master_volume=1.):
        """ Save stereo or mono sonifications
        
        Can use this function to save :obj:`"stereo"` or :obj:`"mono"`
        sonifications while avoiding ffmpeg processing.

        Args:
          fname (:obj:`str`) Filename or filepath
          master_volume (:obj:`str` or :obj:`float`) Amplitude of the
            largest volume peak, from 0-1, or a level in decibels as a
            string, e.g. :obj:`'-6 dB'`
        """
        master_volume = parse_level(master_volume)

        if len(self.out_channels) > 2:
            print("Warning: sonification has > 2 channels, only first 2 will be used. Use the 'save' method instead.")

            
        # first pass - find max amplitude value to normalise output
        # and concatenate channels to list
        vmax = 0.
        channels = []
        for c in range(min(len(self.out_channels), 2)):
            vmax = max(
                abs(self.out_channels[str(c)].values.max()),
                abs(self.out_channels[str(c)].values.min()),
                vmax
            )
            
            # combine caption + sonification streams at display time
            channel_values = np.concatenate([self.caption_channels[str(c)].values,
                                             self.out_channels[str(c)].values])
            
            channels.append(channel_values)

        # master_volume applies once, to the loudest peak of all channels
        vmax /= master_volume
        wav.write(fname,
                  np.column_stack(channels),
                  self.samprate, 
                  # one scale for all, as wavio reads a tuple as one per channel
                  scale = vmax or 1.,
                  sampwidth=3)

        print("Saved.")


    def save_combined(self, fname, ffmpeg_output=False, master_volume=1.):
        """ Save render as a combined multi-channel wav file 

        .. deprecated:: 1.5
           Use :meth:`save`, which handles all audio setups, converting
           file types and surround formats with ffmpeg where available.

        Can use this function to save sonification of any audio_setup,
        using ffmpeg processing, and unscrampling to the correct
        channel order.

        Args:
          fname (:obj:`str`) Filename or filepath
          ffmpeg_output (:obj:`bool`) If True, print :obj:`ffmpeg`
            output to screen 
          master_volume (:obj:`str` or :obj:`float`) Amplitude of the
            largest volume peak, from 0-1, or a level in decibels as a
            string, e.g. :obj:`'-6 dB'`
        """
        warnings.warn("Sonification.save_combined is deprecated and will be "
                      "removed in a future release. Use Sonification.save, "
                      "which handles every audio setup.",
                      DeprecationWarning, stacklevel=2)
        master_volume = parse_level(master_volume)

        # setup list to house wav stream data 
        inputs = [None]*len(self.out_channels)

        # first pass - find max amplitude value to normalise output
        vmax = 0.
        for c in range(len(self.out_channels)):
            vmax = max(
                abs(self.out_channels[str(c)].values.max()),
                abs(self.out_channels[str(c)].values.min()),
                vmax
            )
        # master_volume applies once, to the loudest peak of all channels
        vmax /= master_volume

        print("Creating temporary .wav files...")

        # combine caption + sonification streams at display time
        for c in range(len(self.out_channels)):
            tempfname = Path('.', f'.TEMP_{c}.wav')
            self.out_channels[str(c)].values += self.caption_channels[str(c)].values
            wav.write(tempfname, 
                      self.out_channels[str(c)].values,
                      self.samprate, 
                      scale = (-vmax,vmax),
                      sampwidth=3)
            inputs[self.channels.forder[c]] = ff.input(tempfname)
            
        print("Joining temporary .wav files...")
        (
            ff.filter(inputs, 'join', inputs=len(inputs), channel_layout=self.channels.setup)
            .output(fname)
            .overwrite_output()
            .run(quiet=~ffmpeg_output)
        )
        
        print("Cleaning up...")
        for c in range(len(self.out_channels)):
            Path('.', f'.TEMP_{c}.wav').unlink()
            
        print("Saved.")

    def save(self, fname, master_volume=1., embed_caption=True):
        """ Save render as a combined multi-channel wav file 
        
        Can use this function to save sonification of any audio_setup
        to a file. This first creates a 32-bit depth WAV using
        `scipy.io.wavfile`. If fname has a non-WAV extension, it then attempts
        conversion via ffmpeg, provided ffmpeg is available. Surround setups
        are additionally passed through ffmpeg where it is available, to
        record their channel layout in the output - which `scipy` cannot -
        and are 24-bit as a result.
        
        formats

        Args:
          fname (:obj:`str`) Filename or filepath
          master_volume (:obj:`str` or :obj:`float`) Amplitude of the
            largest volume peak, from 0-1, or a level in decibels below
            full scale as a string, e.g. :obj:`'-6 dB'`
          embed_caption (:obj:`bool`) Whether or not to embed caption
            at the start of the output audio

        Todo:
          * Raise `scipy` issue if common 24-bit WAV can be supported
        """

        # the loudest peak, over all channels and ticks, sits at full
        # scale, and master_volume then sets it below that on writing
        chans = peak_to_int32(self._make_out_array(embed_caption=embed_caption))

        # finally combine and write out file
        write_audio(fname, self.samprate, chans,
                    layout=ffmpeg_layout(self.channels.setup),
                    master_volume=master_volume)

        
    def notebook_display(self, show_waveform=True):
        """ plot the waveforms and embed player in the notebook

        Show waveforms and embed an audio player in the python
        notebook for direct playback. The notebook player only
        supports up to stereo, so more channels are mixed down (see
        :obj:`utilities.mixdown_stereo`).
        """

        time = self.out_channels['0'].samples / self.out_channels['0'].samprate

        channels = []
        fig = plt.figure(figsize=(18,12))
        vmax = 0.
        
        # combine caption + sonification streams at display time
        for c in range(len(self.out_channels)):
            # apply fades at display time
            channel_values = np.concatenate([self.caption_channels[str(c)].values,
                                             apply_fades(self.out_channels[str(c)].values,
                                                         self.out_channels['0'].samprate,
                                                         fdur=self.declick_time)])   
            channels.append(channel_values)
            vmax = max(
                abs(channels[c].max()),
                abs(channels[c].min()),
                vmax
            )
        vmax *= 1.05
        
        if show_waveform:
            for i in range(len(self.out_channels)):
                plt.plot(time[::20], self.out_channels[str(i)].values[::20]+2*i*vmax, label=self.channels.labels[i])
            plt.xlabel('Time (s)')
            plt.ylabel('Relative Amplitude')
            plt.legend(frameon=False, loc=5)
            plt.xlim(-time[-1]*0.05,time[-1]*1.2)
            for s in plt.gca().spines.values():
                s.set_visible(False)
                plt.gca().get_yaxis().set_visible(False)
            plt.show()
        
        # the same mix as save, with fades and any ticks
        outfmt = mixdown_stereo(self._make_out_array(), self.channels.setup).T
        display(ipd.Audio(outfmt,rate=self.out_channels['0'].samprate, autoplay=False))
        
    def hear(self):
        """ Play audio directly to the sound device, for command-line playback.

        If available, use the ``sounddevice`` module to stream the
        sonification, with any caption and ticks, to the sound device
        directly (speakers, headphones, etc.) via the underlying
        ``PortAudio`` C-library, with every channel where the device has
        enough outputs, else mixed down (see :obj:`utilities.play_audio`).
        The sonification is rendered first if needed.
        """
        if not self.is_rendered:
            self.render()
        play_audio(self._make_out_array(), self.samprate, self.channels.setup)

    def _make_seamless(self, overlap_dur=0.05):
        """ Make a seamlessly looping audio signal.

        Audio signal is made seamless by cross-fading end of signal back into start
        over a duration (in seconds) defined by ``overlap_dur``

        Args:
          overlap_dur (:obj:`float`): cross-fade duration in seconds.        
        """
        self.loop_channels = {}
        buffsize = int(overlap_dur*self.samprate)
        ramp = np.linspace(0,1, buffsize+1)
        for c in range(len(self.out_channels)):
            self.loop_channels[str(c)] = Stream(self.out_channels[str(c)].values.size - buffsize,
                                                self.samprate, ltype='samples')
            self.loop_channels[str(c)].values = self.out_channels[str(c)].values[:-buffsize]
            self.loop_channels[str(c)].values[:buffsize] *= ramp[:-1]
            self.loop_channels[str(c)].values[:buffsize] += ramp[::-1][:-1] * self.out_channels[str(c)].values[-buffsize:]
            
    def _make_out_array(self, embed_caption=True):
        """Mix the rendered channels into one array for output

        Joins the caption (if embedded) to the faded sonification
        audio, and adds any ticks, at their `level` relative to the loudest
        peak of the amplitude.

        Args:
          embed_caption (:obj:`bool`) Whether or not to embed caption
            at the start of the output audio

        Returns:
          chans (:obj:`numpy.ndarray`): float audio of shape (number of
            samples, number of channels), its loudest peak at 1, or all
            zero if silent
        """
        channels = []
        for c in range(len(self.out_channels)):
            # a caption is only spoken if it is requested
            parts = [self.caption_channels[str(c)].values] if embed_caption else []
            parts.append(apply_fades(self.out_channels[str(c)].values,
                                     self.out_channels['0'].samprate,
                                     fdur=self.declick_time))
            channels.append(np.concatenate(parts))
        chans = np.column_stack(channels).astype(float)

        # highest peak across channels
        vmax = np.abs(chans).max()
        if vmax > 0:
            chans /= vmax

        ticks = getattr(self, 'ticks', None)
        if ticks and not ticks['muted']:
            # ticks follow any caption
            audio = self._make_ticks() * parse_level(ticks['level'])
            offset = chans.shape[0] - self.out_channels['0'].values.size
            end = offset + audio.shape[0]
            if end > chans.shape[0]:
                # a tick at the very end sounds in full
                chans = np.pad(chans, ((0, end - chans.shape[0]), (0, 0)))
            chans[offset:end] += audio

        # ticks can add to the peak, so bring it back to 1
        vmax = np.abs(chans).max()
        if vmax > 0:
            chans /= vmax
        return chans
