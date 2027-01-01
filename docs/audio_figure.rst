.. _audio_figure:

Audio Figures
#############

.. versionadded:: 1.5
   Audio figures, combining several sonifications in one mix.

An *audio figure* allows multiple sonifications to be combined for richer sonic representations of data. The audio figure has (in-development) audio display features, such as axis ticks, spoken captions or an audio legend. Each sonification is added to an *audio figure* as a named component with its own level or "track", which is mixed together as a single piece of audio.

A useful analogy could be a plotting library like `matplotlib <https://matplotlib.org/>`_, where a figure can contain multiple plots, each with its own data and plotting styles.

Ways to work with figures
*************************

The top-level functions used in :doc:`quickstart` (``strauss.sonify``, ``strauss.display``, ``strauss.save``, etc) use audio figures implicitly. If no audio figure currently exists, calling  ``strauss.sonify`` creates one. Further calls of the top-level functions then apply to the last active figure. The active figure  persists until  ``strauss.close()``:

.. code-block:: python

   import numpy as np
   import strauss

   x = np.linspace(0, 90, 400)
   y = np.sin(x/2) * np.exp(-x/60)

   strauss.sonify(x, y, name='tone', level='-10 dB')
   strauss.sonify(x, -y, style='windy', name='wind')
   strauss.save('mix.wav')
   strauss.close()

You can also create audio figures explicitly, allowing multiple figures to be maintained at once, or passed around as a variable. This uses the same methods as the top-level functions:

.. code-block:: python

   fig = strauss.AudioFigure()
   fig.sonify(x, y, name='tone', level='-10 dB')
   fig.sonify(x, -y, style='windy', name='wind')
   fig.save('mix.wav')

Both produce the same output. Below we'll use ``AudioFigure`` methods explicitly. Most of these have a top-level equivalent (i.e. of the form ``strauss.<method>``) for acting on the current active figure.

Channels and duration
*********************

A figure's audio system, e.g. ``'mono'``, ``'stereo'`` or ``'5.1'``, is set on creation, as ``AudioFigure(system=...)``, or with ``channels=`` when calling the ``strauss.sonify`` function that creates a new figure implicitly. For surround systems, ``surround_mixing=`` can be given in the same way (see :doc:`output`).

All sonifications in a figure use the same audio system and ``duration``, set by the initial sonification. Later sonifications take the figure's duration unless given a different one explicitly, which raises an error.
The ``AudioFigure`` defaults to allowing any note or transient triggered towards the end of the sonification to *ring-out* beyond the duration of the combined figure.  Sounds still playing when the figure's duration ends (e.g. the release of the final notes) can *ring out* past it. ``AudioFigure(ring_out=10)`` (the default) lets the mix run for up to 10 seconds beyond the figures, requested duration, ending once it has fallen below -60 dB of the peak. You can use ``ring_out=0`` to stop the audio at exactly the duration, replicating original STRAUSS behaviour.

Shared time axis (provisional)
******************************

Sonifications in a figure exist on a *common time axis* by default, analogous to visual plots sharing an *x*-axis. This assumes that data mapped to time is in the same units for every sonification (e.g. *days* or *seconds*).

.. note::
   Strauss does not currently support explicit unit handling (using e.g. `unyt <https://unyt.readthedocs.io>`_), but we are considering adding this option in the future - contact us if this would be useful for you.

Each sonification on this axis has a time *window* - i.e. the range of data values lying within the sonified time range. This can be scaled or shifted with respect to the overall *play range*  covered by the ``AudioFigure``, auto scaled to cover all data values by default (or set my the time ``map_lims`` specified in a style). The *play range* is the stretch of the axis that gets heard, scaled across the figure's requested ``duration``. By default, it stretches to cover all sonification windows (again, analgous to how e.g. ``matplotlib`` scales axes for multiple plotted series), so a sonification whose data only covers part of the play range is only heard over that part:

.. code-block:: python

   fig = strauss.AudioFigure()
   fig.sonify(x, y, name='tone')                       # x runs 0 to 90
   fig.sonify(x[x > 45], -y[x > 45], style='windy', name='wind')
   fig.get_play_range()                                # (0.0, 90.0)

Here, ``'wind'`` is heard over the second half of the audio only. The play range is set explicitly with ``set_play_range``, taking limits individually or as a tuple (in the input data units), as percentage strings of the overall extent of the windows comprising it, or as the name of a sonification, following the start (lower limit) or end (upper) of its window. Limits that aren't explicitly set stay the same, while ``auto=True`` restores automatic scaling, and ``auto='overlap'`` scales to where all the sonifications overlap. Whatever sets a limit last represents the current play range, and a limit following a sonification that's removed stays put:

.. code-block:: python

   fig.set_play_range(30, 60)          # zoom in on part of the data
   fig.set_play_range(0, '120%')       # add a 20% silent buffer at the end
   fig.set_play_range('tone', 'wind')  # start of 'tone' to the end of 'wind'
   fig.set_play_range(auto='overlap')  # only where both play
   fig.set_play_range(auto=True)       # back to covering all windows

``print_timeline`` sketches the timeline as text, with a row per sonification filled from first time to last: ``█`` where it falls inside the play range (bracketed above and below) and ``░`` outside it. Zoomed in on the middle third:

.. code-block:: python

   fig.set_play_range(30, 60)
   fig.print_timeline(width=50)

.. code-block:: text

   play range 30 - 60 over 10 s, of 0 - 90 shown
                         ┌────────────────┐
   tone  ░░░░░░░░░░░░░░░░██████████████████░░░░░░░░░░░░░░░░
   wind                           █████████░░░░░░░░░░░░░░░░
                         └────────────────┘

Sonifications stretched over the play range (see ``time_scaling`` below) are indicated with ``(fit)``.

Data outside a sonification's window or the play range goes unheard: events are dropped and objects are clipped (with very transient de-clicking fades) at the edges. Dropped data doesn't contribute merged events when ``max_notes_per_sec`` is used, but can still optionally be listed in tables (see :doc:`inspecting`). Sonifications are regenerated for a new play range when needed, when the figure is next rendered, saved, played, tabulated or plotted.

To stretch each sonification across the whole duration, regardless of time units, use ``time_scaling='fit'`` as a keyword argument  when calling ``sonify``. This reproduces the original behaviour of previous ``strauss`` versions. A sonification of a single data array, which uses the index of each point as its time, is ``'fit'`` unless it's the first added to the figure.

A warning is given where sonifications sharing the axis map time with different mapping functions (e.g. ``log10`` for one and none for another), as their times are then in different units. Transforming time data before sonifying is preferred to using mapping functions for time.

.. warning::
   Support for mapping functions (e.g. ``log10``, ``invert``) may be dropped in a future version, at least for the time axis. To be safe, apply any transformation to your data before sonifying, and sonify everything in the same units (e.g. seconds, years, weeks, etc.).

Datetimes (provisional)
***********************

Data can be given as datetimes, usually mapped to time (``time``, ``time_evo``) itself: ``datetime``, ``numpy`` or ``pandas`` datetimes, or strings with a full date (e.g. ``'2024-03-01 12:30'``), in arrays, data frames or CSV files. The play range, ticks, tables, plots and timeline are then formatted as datetimes too:

.. code-block:: python

   fig = strauss.AudioFigure()
   fig.sonify(dates, y)                             # from 1 to 30 March 2024
   fig.set_play_range('2024-03-10', '2024-03-20')   # or datetime objects
   fig.add_ticks(datetime.timedelta(days=1))
   fig.get_play_range()                             # (Timestamp('2024-03-10 00:00:00'), ...)

The format of strings is guessed from the data where possible. Dates that could be read either way, due to e.g. mixed conventions of starting date strings with days (UK) or months (US), such as ``'03/04/2024'``, are read day first by default with a warning. To say how they should be read, use one of:

.. code-block:: python

   y     = [0,1,2]
   dates = ['03/04/2024', '03/05/2024', '03/06/2024']         # in US format
   fig.sonify(dates, y, day_first=False)                      # 4 March
   fig.sonify(dates, y, datetime_format='%m/%d/%Y %H:%M')     # the full format

An error is raised if data don't fit. A ``datetime_format`` (see Python's `format codes <https://docs.python.org/3/library/datetime.html#format-codes>`_) also allows strings of digits such as ``'20240301'``, which are otherwise taken as numbers. Both apply to every array of datetime strings in the call, so if these differ, convert them with ``pandas.to_datetime`` first. Strings given to ``set_play_range`` and ``add_ticks`` follow the format set/guessed for the time data, while ISO dates (``'2024-03-01'``) can always be used.

Datetimes can also carry a timezone, and play range limits and ticks without one are taken to be in the same zone as the data. Datetimes without a timezone are treated as UTC if they share an axis with others that do have one, with a warning.

Internally, datetimes are numbers of days since 1970-01-01 UTC ('the epoch'). These are shown by ``print_timeline``, and given by ``get_play_range(as_numbers=True)`` and ``get_windows(as_numbers=True)``, where ``get_windows`` gives the start and end of each sonification's window. If a sonification with numbers input for times shares the axis with datetimes, its numbers are read as days since the epoch, with a warning. Convert them to datetimes to line them up, e.g. for days since 1 March 2024:

.. code-block:: python

   import pandas as pd
   times = pd.to_datetime(times, unit='D', origin='2024-03-01')

Sonify keywords
***************

Along with the data, ``sonify`` takes these optional keywords:

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Keyword
     - Default
     - Description
   * - ``style``
     - ``'default'``
     - A built-in style name, or the path to a style file. See :doc:`styles`.
   * - ``name``
     - ``'sonification_<N>'``
     - Name to give the sonification, used to reference it later.
   * - ``level``
     - ``1``
     - Relative volume level, either as a linear amplitude (e.g. ``0.5``) or a string in decibels (e.g. ``'-6 dB'``).
   * - ``duration``
     - a figure's (``10`` for the first)
     - Length of the sonification in seconds, shared by the whole figure.
   * - ``time_scaling``
     - ``'shared'``
     - ``'shared'`` places the sonification on the figure's shared time axis, ``'fit'`` stretches it over the whole duration (see `Shared time axis <Shared time axis (provisional)_>`_).
   * - ``day_first``, ``datetime_format``
     - inferred
     - How to read datetimes given as strings, by whether the day is before the month, or their full format (see `Datetimes <Datetimes (provisional)_>`_).
   * - ``notes``
     - from the style
     - Notes to play overriding any specified in the style, using e.g. a chord name or a list of notes.
   * - ``fix_<parameter>``
     - Depends on the chosen parameter, style, presets, etc.
     - Fix a sound parameter at a value for the sonification, e.g. ``fix_pan=0.25``, in the set units (see the units note in :doc:`params`).
   * - ``handle_nans``, ``merge_mode``, ``angle_unit``
     - from the style
     - Override style behaviour options (described in :doc:`styles`).
   * - ``source_names``
     - ``'source_0'``, ...
     - Set of names referencing each source, used in tables and plots. See :doc:`inspecting`.

Unrecognised keywords are ignored with a warning. A ``fix_`` keyword for a parameter mapped by the style overrides the mapping, providing a warning.

Calling ``sonify`` again with identical data and options avoids making a copy. If only the ``level`` differs, the existing sonification's volume is updated instead.

Managing the audio mix
**********************

You can list the sonifications in a figure, change their levels, or drop one altogether:

.. code-block:: python

   fig.list_sonifications()
   fig.set_level('wind', '-3 dB')
   fig.remove('tone')

``add`` can be used to add a new ``Sonification`` that was built with the lower-level interface (see :doc:`elements`) to a figure, along with a ``name`` and ``level``:

.. code-block:: python

   fig.add(my_sonification, name='custom', level=0.5)

Rendering, playing and saving audio
***********************************

A figure renders sonifications and produces the overall audio mix when it is displayed or saved, or re-renders it if a sonification or its volume level has changed relative to a previous render. Only new or regenerated sonifications are re-rendered, so changing levels or ticks just re-balances the existing audio. The volume mix is scaled by default with the loudest amplitude peak at 100% volume, to maximise volume contrast. When saving, ``master_volume`` can be set to lower this - either as an amplitude from 0 to 1, or a string in decibels:

.. code-block:: python

   fig.save('mix.wav', master_volume='-3 dB')
   fig.notebook_display()
   fig.hear()

``fig.hear()`` plays the mix directly to your system's sound output, outside a notebook. ``fig.render()`` can render the mix without saving, displaying or playing it. Formats other than ``.wav`` attempt conversion based on the file extension via ``ffmpeg``, as described in :doc:`quickstart`.

Data input
**********

``sonify`` takes data in the same forms as in :doc:`quickstart`: numpy arrays, pandas Series, a DataFrame or a CSV file.
