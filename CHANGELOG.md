# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

Entries marked *(provisional)* are new features which may change in a future release,
including before `2.0.0`.

### Added

- A `notes` keyword for `AudioFigure.sonify()`, overriding the style's notes for one call,
  so a style can be reused at a different pitch (e.g. `notes=['C3']`).
- Cross-fade looping for the `Sampler`: with `looping: "forward"`, `loop_xfade` (seconds)
  cross-fades the end of the loop into its start (equal-power), removing the click at
  each repeat. Defaults to `0`, a hard loop as before.
- *(provisional)* `Sampler` samples can be named in a `Score` by *alias* rather than note, e.g.
  `Score([['kick', 'snare', 'hat']], 10)`, with `pitch` then binning sources onto
  the named samples as for notes. Notes and aliases can be mixed: notes are
  ordered low to high while aliases keep their position in the chord (e.g.
  `['E3', 'snare', 'C3']` becomes `['C3', 'snare', 'E3']`).
  Untagged sample files (e.g. `kick.wav`) are given consecutive home notes from `C3`
  in filename order (`assign_notes='sequential'`, or `'detect'` to place them by
  their strongest frequency), are aliased by their filename stem, listed
  by `Sampler.info()`, and renamed with `Sampler.set_aliases({'kick': 'C1'})`;
  `Sampler.resolve_alias()` gives the root note an alias refer to. Scores using
  aliases the sampler lacks, or used with a non-`Sampler` generator, raise on
  `Sonification` construction. `Generator.supports_aliases` marks which generators
  can play aliases, groundwork for a `Speech` generator.
- `event_table()` gains a `sample` column, and `object_table()` an `attrs['sample']`,
  naming the sample each source sounds when using a `Sampler`.
- `examples/Percussion.py` demonstrating alias-based sampling with synthesised drum hits.

- *(provisional)* `plot_mapping()` methods introduced to plot mappped parameters for sonifications. This
  applies to `Sonification` and `AudioFigure` objects, with `strauss.plot_mapping()` to
  refer to the active `AudioFigure`. For a sonification, one panel is included per mapped
  parameter (or per `Object` and mapped parameter if requested), and stacked vertically.  
  A twin y axis is used to show the mapping, with the left showing the input data values, 
  and the right the mapped parameters. Where a mapping is "non-monotonic", so cannot be 
  shown solely a rescaling of the input axis, the parameter values are additionally 
  plotted as a dashed line against its own axis. Similarly the lower and upper x axes 
  show the `time` or `time_evo` mappings.
- Plotted values are linked to the timing tables, so these correspond exactly. Each 
  `Object` is coloured separately and named in a legend.
- *(provisional)* Mapping plots are drawn in the STRAUSS colours, via `theme='dark'` (default) or
  `theme='light'`, or a dict giving the theme's own `bg`, `fg` and `series` colours
  (`strauss.plotting.PLOT_THEMES`). `strauss.set_plot_theme('light')` changes the default
  for plots and animations not given a `theme`, e.g. at the top of a notebook. Text is set in a sans serif, titles in bold italic and
  tick numbers monospaced, using Lato and Sometype Mono where installed.
- Mapping plot panels default to 6 x 3.5 inches (`strauss.plotting.PANEL_SIZE`), and every
  axis with a scale keeps at least 3 ticks (`MIN_TICKS`) where they fit - a frequency over
  less than a decade, say, is ticked in even steps rather than by a lone round decade.
- Table `note` columns are ordered by pitch, and tracks a new `attrs['note_frequency']` 
  to make this simple. 
- `Sources.input_to_param(key)` stores the function converting input data to expressive
  sound parameter.
- Plotting uses new `utilities.MinPixelLocator` to decide on where to put ticks, useful
  given axes can be significantly distorted. 

- *(provisional)* `Speech` generator, speaking a list of phrases, e.g.
  `Speech(['a red giant', 'a white dwarf'])` with the phrases named in the `Score`
  (`Score([['a red giant', 'a white dwarf']], '0m 10s')`), so `pitch` chooses which
  phrase each source speaks. Phrases are rendered with text-to-speech up front and
  cached under `~/.cache/strauss/speech` (`cache_dir` to change, `clear_cache()` to
  drop), then played through the `Sampler` machinery it subclasses, so envelopes,
  filters, LFOs and spatialisation all apply. Phrases are never bent by note - each
  key plays the nearest phrase as rendered - though `pitch_shift` still works if a
  deliberate shift is wanted. Pick the voice with `Speech(..., voice=...)`. Not yet
  available via a `Style`.
- *(provisional)* `call`, a *categorical* source mapping: input specifies the sound each source
  makes, e.g. `{'call': ['a red giant', 'a white dwarf', ...]}` for a `Speech`
  generator or `{'call': ['kick', 'snare', ...]}` for a `Sampler`. Labels are
 requested from the generator's sounds rather than rescaled, so the `Score`'s
  chord is not read at all (a `pitch` mapping alongside is ignored, with a
  warning), and a source with no label is silent. Reported in `event_table()`
  and `object_table()` as the `Sound` column, with the label as typed under
  `include_input=True`. Not yet supported from a file, by `AudioFigure`, or in
  `plot_mapping()`.
- *(provisional)* `Speech()` can be constructed with no phrases: a sonification requests
  whatever its sources and score want, via the new `Speech.make_aliases()`
  and `Generator.make_aliases` flag and stored aribtrarily in scientific
  note notation (e.g. C#4).
- `Generator.sounds_have_pitch` flags generators for which a single 'pitch'
  is meaningful (`Speech`), whose tables now leave out the `note` column and
  `note_frequency`, both of which were meaningless there.
- Point to where `kokoro` voice names documented (the model's own voice
  list, with sample audio and quality grades, at
  https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) in the
  `tts_caption` module docs, `getVoices()`, `Speech(voice=...)`, the README and
  `docs/start.rst`.
- `Speech` always trims the silence around each phrase, to improve source timing
  (`kokoro` pads ~0.23s in front of every phrase). A phrase starts where it first
  rises above -50 dBFS and ends where it last falls below it. Cached audio is kept as the engine rendered it and the trim applied on load.
- `Speech` skips empty phrases rather than raising.
- `kokoro` text-to-speech engine for captions, alongside `pyttsx3`. The best
  installed engine is used (in that order), or pick one with `tts_caption.set_engine()`.
  Engines load on first caption render rather than at import. `pip install strauss[speech]`
  installs `kokoro`. `tts_caption.getVoices()` lists the current engine's voices.
- `kokoro-onnx` text-to-speech engine, running the same model and voices as `kokoro`
  without `torch`, preferred after `kokoro` and before `pyttsx3`. Its model files download
  on first render. Japanese and Mandarin voices aren't available, and pronunciation can
  differ slightly as it uses `espeak-ng`. Also available as `pip install strauss[kokoro-onnx]`.
- `AudioFigure.hear()` and top-level `strauss.hear()` play the mixed figure directly to the
  sound device, rendering first if needed, so the mix can be heard outside a notebook.
- Event tables gain a `merged` column where `max_notes_per_sec` merged events, giving
  the number of input events behind each row, whose values are aggregated over them.
- *(provisional)* `AudioFigure` now defaults to a shared time axis, ***assuming common time units across
  sonifications***. Each sonification now holds a 'window' representing the time extent of
  sonified data, within a global sonification window. The *play range* is mapped onto the
  figure's duration, by default scaling to capture all sonifications (as for `matplotlib`
  axis ranges), unless set explicitly with `AudioFigure.set_play_range(lo=None, hi=None,
  auto=False)` (or top-level `strauss.set_play_range`). Limits can be provided separately
  or as a tuple `(lo, hi)`. These are in data units, or percentage strings of the
  sonifications' total time range (e.g. `'120%'` to add a 20% buffer at the end), or
  the name of a sonification, following the start (`lo`) or end (`hi`) of its window
  (e.g. `('survey', 'flares')` from pre-merge notebook), and left where it was if that
  sonification is removed. `auto='overlap'` scales both ends to where every window
  overlaps (the last to start to the first to end), while `auto=True` returns to
  covering them all. Whatever sets an end last is represented in the figure's play range.
  `get_play_range()` gives the current range in data units. Data outside its window or the
  play range is dropped, and doesn't contribute to merged sources. Objects are clipped at
  the range limits and silenced outside them. `sonify(..., time_scaling='fit')` stretches
  a sonification over the whole duration, replicating the old behaviour. Its window doesn't
  dictate the play range, unless all sonifications are `'fit'`: then the first sets it. A
  sonification of a single data array maps the array index to time and is `'fit'`, unless
  it's the first. Changing the play range usually requires regenerating sonifications, done
  lazily (on the next render, save, hear, table or plot).
- `AudioFigure.sonify` warns where a sonification sharing the time axis maps time with a
  different function from the first (e.g. `log10` against none), as its times are then in
  different units. Transforming time data before sonifying is preferred over mapping
  functions, and transformation functions may be deprecated in future (as a bit of a
  maintenance nightmare, where the set supported will always be relatively arbitrary).
- Ring-out: `AudioFigure(ring_out=10)` (the default) lets sounds still playing at the end
  of the play range (e.g. the release of the last notes) run on for up to `ring_out`
  seconds, until the mix falls below threshold (currently -60 dB of its peak), so an event
  triggered towards the end can sound out. `0` is a hard stop at the requested
  duration, as before. Also `Sonification(ring_out=...)` for individual sonifications, off
  (`0`) by default.
- *(provisional)* `AudioFigure.set_caption(caption, voice=None, position='pre')` and top-level
  `strauss.set_caption`, adding a spoken caption before sonifications are heard, after them
  (`position='post'`), or one of each. Captions
  are included by `save` (unless `embed_caption=False`), `hear`, `notebook_display` and `animate_mapping` videos. In videos, the playhead waits for each caption to finish. Without a
  `'pre'` caption, any captions of the figure's sonifications are spoken in the order added
  (previously these were dropped). A warning is given if the figure's caption overrides
  any of these.
- *(provisional)* `AudioFigure.add_ticks(increment=None, duration=0.04, level=0.25)` and top-level
  `strauss.add_ticks`, marking values of the input data mapped to time across the play
  range, chosen automatically (as for a matplotlib axis) where not given, in regular
  `increment`s, or at custom positions given as an iterable (analogous to
  `plt.set_xticks`). `get_tick_times()` lists these tick values, `mute_ticks(mute=True)`
  mutes or unmutes them, and `remove_ticks()` removes the ticks outright. Once present,
  ticks are mixed into the figure on render, with `save`, `hear` and `notebook_display`
  including them, at a `level` (amplitude or dB string) relative to the loudest peak of
  the sonifications. `Sonification` has like tick methods, with the time range of its data
  in place of the play range.
- `include_unheard=True` option for event and object tables (and the `AudioFigure` table
  getters and top-level `strauss.get_table`) also adds data outside the time played, with
  no time or mapped values, flagged in an `Unheard` column.
- Input data columns (`include_input`) note any mapping function transforming their
  values in a unit header, e.g. `Pitch (input)` over `[-log10(input)]` for
  `['log10', 'invert']`, letting the column keep its primary name. Mapping plots label
  their input axes the same way, e.g. `-log10(Pitch input)`.
- *(provisional)* Figure mapping plots share an x axis spanning all sonifications, with the play range
  highlighted (what is outside it is faded). Animations run on through the ring-out, the
  playhead stopping at the end of the play range.
- *(provisional)* Datetimes added as a valid input, with `datetime`, `numpy` or `pandas` datetimes, or
  strings formatted as such (a full date, e.g. `'2024-03-01 12:30'`), for any parameter but
  `call`. These are converted to numbers of days (matplotlib's "date numbers") to be sonified,
  and reported as datetimes in plot axes, `get_play_range`, `get_tick_times` and 
  `print_timeline`. `set_play_range` and `add_ticks` take datetimes (or strings of them), 
  and `add_ticks` a `timedelta` step. Steps are always fixed lengths of time, including those
  chosen automatically, so never calendar months or years. Strings of numbers (e.g. `'2024'`) stay numbers, and
  ambiguous dates (`'03/04/2024'`) are read day first, with a warning. The `sonify` keywords
  `day_first` or `datetime_format` (a `strftime` format, which also allows strings of digits,
  e.g. `'20240301'`) demonstrate the expected format, raising an error if the data doesn't fit.
  Strings given to `set_play_range` and `add_ticks` are read in the same format as the time data.
  Where any sonification on the shared time axis has datetimes, the whole axis does, with a
  warning if others have numbers. `print_timeline` gives the numbers of days too, as does
  `get_play_range(as_numbers=True)`.
  New `strauss.datetimes` module.
- *(provisional)* `AudioFigure.get_windows()` (and top-level `strauss.get_windows`) gives the
  (start, end) of each sonification's window on the time axis, by name.
- *(provisional)* `AudioFigure.print_timeline(width=80)` (and top-level `strauss.print_timeline`) prints
  a text block diagram of the timeline: a row per sonification, filled from its first time
  to its last, `█` inside the play range and `░` outside it, with the play range
  bracketed above and below. Sonifications fitted to the play range are marked `(fit)`.
- A custom channel layout can be given as a dict in place of the setup name, to `audio_channels`
  (`setup`), `Sonification` (`audio_setup`), `AudioFigure` (`system`) and `strauss.sonify`
  (`channels`). `setup='custom'` with `custom_setup` still works for `audio_channels`.
- `surround_mixing` on `audio_channels`, `AudioFigure`, `Sonification` and `strauss.sonify`,
  choosing how sources are mixed between the channels of `'5.1'`, `'7.1'` and custom setups:
  `'vbap'` (pairwise panning, the default) or `'cardioid'` (as before v1.5). Other setups
  ignore it, with a warning.

### Changed

- Evolving parameters of a note span the note duration (`note_length`), holding their last
  value once released, where they were stretched over the note and release. Object tracks
  are held for the whole duration and now end at the correct time, with any additional
  ring-out at the end.
- Table input columns (`include_input`) and mapping plot input axes give data after any
  mapping function, the values actually mapped (and for time, in the units of the play
  range), where they gave it as input. This also fixes a time function being applied twice
  in plots, which lost the seconds axis. This function mapping should probably be
  deprecated (just pre-process your data).
- `AudioFigure.sonify()` without `duration` will use the existing figure's duration, set by the first sonification (where it defaults to 10 s). before just always assumed the default, so would need to enter exact duration each time. Only a `duration` given explicitly that differs from the figure's raises an error.
- `AudioFigure.render()` only renders sonifications that are new or re-run since (e.g. for
  a new play range), reusing the rest, so changing levels or ticks just changes the mix.
- `Sonification.add_ticks` matches `AudioFigure.add_ticks`: `increment` is optional, ticks
  fall on its round multiples rather than steps from the lowest time value, and tick
  volume is `level`. Ticks are made on output rather than when added, so no longer render
  first, and `notebook_display` mixes them into every channel.
- `Sonification.hear()` plays the same mix as `save`, with fades and any ticks, rendering
  first if needed.
- `hear()` plays every channel if the output device has capacity (e.g. `"5.1"` to a
  6-channel device, in the standard FL FR FC LFE SL SR order), rather than only the first
  two. Otherwise, e.g. in notebook players, `"5.1"`/`"7.1"` plays a stereo downmix, and
  ambisonic setups play the W channel as mono (ambisonic device output isn't supported
  yet, with a warning). New `utilities.mixdown_stereo`; `play_audio` takes the audio
  `setup`.
- `animate_mapping` and waveform panels render the sonification first if needed, so a video
  can be written, or a waveform drawn, straight after `sonify`. `Sonification.is_rendered`
  says whether it has been.
- *(provisional)* `animate_mapping` takes `audio_codec='mp3'` to encode the video's audio as MP3, for
  players without AAC support (e.g. VS Code's notebooks). The default `'aac'` is the
  most widely playable, so is used as before. Video formatting options could expand
  later.
- An object with no pitch mapping, played as a chord by a copy per note (e.g. the
  `flute_section` style), is now treated as one source with several `voices`
  (`Source.voices`): plotted and animated as one line, and just listed once by `list_tables`,
  where table `attrs` list the chord's notes, as does `get_fixed_table`'s `Note`.

- The text-to-speech extra is now `pip install strauss[speech]`, with `[TTS]` and
  `[AI-TTS]` kept as aliases installing exactly the same engines. On Python 3.13 they
  install `kokoro-onnx` in place of `kokoro`, whose PyPI releases stop at 3.12. On 3.14 they
  install no engine, as `kokoro-onnx` doesn't yet allow it; the README gives an override.
- `Sonification(ttsmodel=...)` defaults to `None`, resolved to the current engine's default
  voice at render time, so `set_engine()` after import takes effect. The default voice
  for `kokoro` and `kokoro-onnx` is `bf_emma`.

- Captions are generated when first needed for output rather than by `render`, and kept in
  memory, so aren't repeated as the rest of the audio changes.
- `AudioFigure.sonify()` re-run when only a `caption` differs updates the caption, rather
  than adding a second copy of the sonification.
- `AudioFigure.animate_mapping` now always uses the figure for a video's audio.

### Deprecated

- `Sonification.save_combined`, superseded by `save`, which handles all setups.
- `Sonification.add_ticks(tick_vol=...)`, superseded by `level`.

### Removed

- The `coqui-tts` text-to-speech engine, its `[coqui]` extra and
  `utilities.get_supported_coqui_voices()`. `kokoro` replaces it as the neural engine.

### Fixes

- `Sonification.save_stereo()` puts the caption before the sonification, as `save` does,
  rather than after it. This also cut the caption from `Sonification.animate_mapping`
  videos, which now open with it.
- `Sonification.save_stereo()` inverted the left channel with recent versions of `wavio`, so
  files (and `Sonification.animate_mapping` videos) fell silent if mixed down to mono, and
  mono sonifications were saved with two channels.
- `AudioFigure.rename()` failed on its table of sonification hashes, and `remove()` left
  the hashes behind, so re-sonifying or re-rendering tripped over the missing
  sonification.
- `max_notes_per_sec` merging used time input before any time mapping function, rather
  than after, and raised a `NameError` for a style with no time mapping.
- Events starting later than the sonification's end (e.g. past the window) no longer wrap
  around to the start of the buffer.
- Bug in normalisation for ambiX, now obey correct convention to avoid clipping in some scenarios
- Headroom no longer grows with the number of channels. Now loudest peak normed to
  `master_volume` (full scale by default). Ticks also count towards the peak.
- A single mapped or fixed value now respects its limits. It was read as a fraction
  of the parameter's range whatever its `map_lims`, so e.g. a `fix_pitch_lfo/freq` of
  `2` gave 12 Hz with one source but 2 Hz with three. A mapped quantity with
  zero range (a constant column, or a lone source) now maps to the middle of the
  parameter's range rather than the bottom, with a warning. Without a `pitch`
  mapping, every source plays the lowest note of the chord.
- filter `Speech` to avoid DC-term-like offsets on `kokoro-onnx`.`kokoro`-like audio is now high-pass filtered at 30 Hz, and `Speech` applies 5 ms fades at sample ends.
- `Sonification.hear()` plays to a mono output device (e.g. 'Microsoft Teams Audio', the
  default output during a Teams call) by mixing down, where it raised PortAudio's
  `Invalid number of channels`. Other playback errors are reported rather than raised.
- `pydantic` (used by styles) is now an install requirement, so `import strauss` works on a
  fresh install.
- `loop_end` is now clipped to the end of the sample, as documented. 
- Notes played by pitch-shifting the nearest sample had their `'sample'` note length
  inverted.
- The `sci_fi` and `twinkle` styles now work, as they lacked a `time_evo` mapping and `notes`,
  and naming samples that weren't registered. `Space Strings` and `Bright Mallets` are now
  downloaded on first use from the Sonification Suite's `sound-assets-v1.0` release.
- A style with no `notes` raises a clearer error from `AudioFigure.sonify()`.
- `AudioFigure.sonify()` now accepts pandas `Series`.
- `AudioFigure.sonify()` warns about unrecognised keywords rather than ignoring,
  and only reads keywords *starting* with `fix_` as fixed values (so `prefix_volume` no
  longer fixes `volume`!)
- `strauss.animate_mapping()` added alongside `strauss.plot_mapping()`, for the active figure.
- The `AudioFigure.sonify()` docstring described `style` as a dict, where it takes a built-in
  style name or a path to a style file. Mapping function examples in `Style` schema used
  names that failed validation (`log(x)`, `-x`) renamed (`log10` and `invert`).

## v1.5

### Added

- Timing tables, describing what sounded and when. `Events` sonifications have a single
  table of events, `Objects` sonifications one per source, via `Sonification.event_table()`
  and `.object_table(source)`, or `AudioFigure.get_table()` which picks the right one.
  `.fixed_table()` lists the parameters the user didn't map and the value each took.
  `AudioFigure.list_tables()` shows what's tabulated. Tables are built from the mapping,
  prior to render, and report what's heard: notes rather than pitch fractions, seconds
  rather than fractions of the duration and degrees rather than cycles.
- Sources can be named, via `sonify(source_names=[...])` or `Sources.names`, and their
  tables looked up by name. For `Events` give one name per input event, and they are
  thinned along with the data.
- `merge_mode`, a `Style` field also settable per `sonify` call, choosing how events
  merged by `max_notes_per_sec` take their values (see **Changed**).
- Table columns now have a nicely formatted name and can also carry a (square-bracketed)
  unit, which uses pandas 'multi-index' functionality to display nicely - e.g.
  `Cutoff Frequency`, `[Hz]`. These survive export to CSV, read back with
  `header=[0,1]`.
- Fixed table adds a `unit` column.
- Units are drawn from the generator `ranges` files if not specified elsewhere, then
  nothing for `pitch` (becomes `Note`). Haven't figured out spectraliser `spectrum` yet
  (unitless for now).
- Converters give the most intuitive representation of each parameter - `pan` as % right,
  `volume` as dB with `-inf` below -100 dB, `cutoff` in Hz, `time` in seconds. The cutoff
  conversion shares its frequency limits with `Stream.filt_sweep`, so the two can't drift.
- Custom rounding per parameter for table display, resolving each column's range into
  about a thousand steps - a tenth of a degree for angles, a thousandth of a cycle for the
  same angles in cycles. Times are never coarser than 10 ms, for syncing to video.
- `handle_nans`, a `Style` field also settable per `sonify` call and as a keyword on
  `Sources` and `Sonification`, deciding what becomes of missing (`NaN` or infinite)
  input data. Both modes record what was missing in `Sources.nan_mask` and linearly
  interpolate it in time, so it can no longer propagate through the mapping.
  `'interpolate'` then sounds the interpolated data as it is; `'silent'` (the default)
  additionally silences the audio it would have made, so a gap in the data is heard as
  a gap in the sound. `Events` missing a value are skipped outright, being discrete in
  time, with their names thinned alongside them; `Objects` are muted over the interval
  they are missing, ramping down over `declick_time` from the last point with data and
  back up to the next one, so the gap doesn't click. A missing `spectrum` bin is the
  exception, meaning no power at that frequency rather than a gap in the data, so it is
  zeroed rather than interpolated and doesn't mute the time it sits at. Tables gain a
  `Missing` column flagging what sounds at an interpolated value.

### Changed

- Events merged by `max_notes_per_sec` now take the values of the event closest to the
  middle of those merged, rather than the mean of them, so each remains a real data point.
  Merged events still sound at the mean time, so the maximum rate still holds. Use
  `merge_mode: 'average'` for the previous behaviour.
- Azimuthal angles are merged as directions rather than numbers, so that a cluster of
  events straddling the wrap point no longer merges to the opposite direction.
- `angle_unit` defaults to `'cycles'` rather than `'degrees'`, matching the mapped
  parameters themselves. Spatial angles are still reported in degrees in tables unless
  an `angle_unit` is asked for.
- Adaptive pitch binning no longer spreads a constant pitch across the chord in input
  order, instead binning it as `'uniform'` does. Affects `Events` sonifications with no
  `pitch` mapping.
- Generator `ranges` file fixes - `pan` had no entry at all and `volume_lfo/amount` no
  unit, the envelope segments declared limits of 20 s where mapping uses 10, `1e-2`
  parsed as a string rather than a float (YAML needs `1.0e-2`), and the `theta`/`phi`
  units were the wrong way round.
- dB conversion now lives in `utilities`, as `amplitude_to_db` and `db_to_amplitude`, and
  is shared with `AudioFigure._parse_level` - so mixing levels and reported volumes use
  one definition of the convention.
- Mapping limits ignore non-finite values, so one `NaN` in a column no longer returns
  `NaN` from the percentiles and sets the limits every source is descaled by. Data with
  no non-finite values renders bit-identically to before.
- Events merged by `max_notes_per_sec` no longer let one missing value take its whole
  cluster with it - a cluster averages to `NaN` only where none of its members has a
  value. Events with a non-finite `time` are dropped before merging, having no point in
  the sonification to be placed at.
- `Events.fromdict` and `Objects.fromdict` now raise on a mapped property missing from
  the data, rather than constructing an unraised `Exception` and failing later, and take
  `n_sources` from the first mapped quantity rather than from whichever the loop left
  behind.

## v1.3

### Added

- Added `CHANGELOG.md`!
- `apply_fades` function in utilities to apply arbitrary fade in and fade out length to "de-click"
  (see **Changed**) a sample array, using a simple linear ramp in time.
- Added `.add_ticks(increment, duration=0.04, tick_vol=0.5)` method to the sonification. 
  This can be run after `.render()` and generates regular ticks in `'time'` or `'time_evo'`. 
  `increment` is specified in the input units, while duration is in seconds of the sonification
  (usually 0.01-0.1s), and `tick_vol` is a linear fraction of the peak sonification amplitude (remember,
  our hearing is generally logarithmic).

### Changed

- Fade in and out sonifications at display- or save-time to avoid clicks owing to sample discontinuity.
  Assumes a default 30ms, set via the new optional arg to `Sonification`, the `declick_time=0.03`.
- `Sonification.save` can now accept non-WAV file extensions, simply handing off the conversion to 
  `ffmpeg`. Requires `ffmpeg` installed - could add more specific directives for certain file types
  **Warning**: format conversions may not preserve channels! Surround formats may require more work.
- Sampler Improvements:
  - Some groundwork for sample `aliases` which will be used to call samples without an assigned pitch
  - `Sampler.info()` method giving a run down of how the `Sampler` is loaded with samples and aliases
  - a new `Sampler.fill_midi()` which is on by default, and fills all note keys in the midi-key pitch range
	(`C-1 - G9`)  with pitch-shifted equivalents of nearest samples
  - Allow loading of samples without needing specifically formatted note name in title - instead analyse pitch
	of sample and assign to nearest available note (TBC)

## To do (this version)
