# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- A `notes` keyword for `AudioFigure.sonify()`, overriding the style's notes for one call,
  so a style can be reused at a different pitch (e.g. `notes=['C3']`).
- Cross-fade looping for the `Sampler`: with `looping: "forward"`, `loop_xfade` (seconds)
  cross-fades the end of the loop into its start (equal-power), removing the click at
  each repeat. Defaults to `0`, a hard loop as before.
- `Sampler` samples can be named in a `Score` by *alias* rather than note, e.g.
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

- `plot_mapping()` methods introduced to plot mappped parameters for sonifications. This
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
- Mapping plots are drawn in the STRAUSS colours, via `theme='dark'` (default) or
  `theme='light'`, or a dict giving the theme's own `bg`, `fg` and `series` colours
  (`strauss.plotting.PLOT_THEMES`). Text is set in a sans serif, titles in bold italic and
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

- `Speech` generator, speaking a list of phrases, e.g.
  `Speech(['a red giant', 'a white dwarf'])` with the phrases named in the `Score`
  (`Score([['a red giant', 'a white dwarf']], '0m 10s')`), so `pitch` chooses which
  phrase each source speaks. Phrases are rendered with text-to-speech up front and
  cached under `~/.cache/strauss/speech` (`cache_dir` to change, `clear_cache()` to
  drop), then played through the `Sampler` machinery it subclasses, so envelopes,
  filters, LFOs and spatialisation all apply. Phrases are never bent by note - each
  key plays the nearest phrase as rendered - though `pitch_shift` still works if a
  deliberate shift is wanted. Pick the voice with `Speech(..., voice=...)`. Not yet
  available via a `Style`.
- `call`, a *categorical* source mapping: input specifies the sound each source
  makes, e.g. `{'call': ['a red giant', 'a white dwarf', ...]}` for a `Speech`
  generator or `{'call': ['kick', 'snare', ...]}` for a `Sampler`. Labels are
 requested from the generator's sounds rather than rescaled, so the `Score`'s
  chord is not read at all (a `pitch` mapping alongside is ignored, with a
  warning), and a source with no label is silent. Reported in `event_table()`
  and `object_table()` as the `Sound` column, with the label as typed under
  `include_input=True`. Not yet supported from a file, by `AudioFigure`, or in
  `plot_mapping()`.
- `Speech()` can be constructed with no phrases: a sonification requests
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
- A custom channel layout can be given as a dict in place of the setup name, to `audio_channels`
  (`setup`), `Sonification` (`audio_setup`), `AudioFigure` (`system`) and `strauss.sonify`
  (`channels`). `setup='custom'` with `custom_setup` still works for `audio_channels`.
- `surround_mixing` on `audio_channels`, `AudioFigure`, `Sonification` and `strauss.sonify`,
  choosing how sources are mixed between the channels of `'5.1'`, `'7.1'` and custom setups:
  `'vbap'` (pairwise panning, the default) or `'cardioid'` (as before v1.5). Other setups
  ignore it, with a warning.

### Changed

- `Sonification.hear()` plays the same mix as `save`, with fades and any ticks, rendering
  first if needed.
- `animate_mapping` and waveform panels render the sonification first if needed, so a video
  can be written, or a waveform drawn, straight after `sonify`. `Sonification.is_rendered`
  says whether it has been.

- The text-to-speech extra is now `pip install strauss[speech]`, with `[TTS]` and
  `[AI-TTS]` kept as aliases installing exactly the same engines. On Python 3.13 they
  install `kokoro-onnx` in place of `kokoro`, whose PyPI releases stop at 3.12. On 3.14 they
  install no engine, as `kokoro-onnx` doesn't yet allow it; the README gives an override.
- `Sonification(ttsmodel=...)` defaults to `None`, resolved to the current engine's default
  voice at render time, so `set_engine()` after import takes effect. The default voice
  for `kokoro` and `kokoro-onnx` is `bf_emma`.

### Deprecated

- `Sonification.save_combined`, superseded by `save`, which handles all setups.

### Removed

- The `coqui-tts` text-to-speech engine, its `[coqui]` extra and
  `utilities.get_supported_coqui_voices()`. `kokoro` replaces it as the neural engine.

### Fixes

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
  `Cutoff Frequency`, `[Hz]`. These survive export to CSV, read back with `header=[0,1]`.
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
