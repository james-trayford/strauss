.. _formatting:

Formatting Audio
################

This page covers ways in which you can format the audio output by Strauss. This includes the audio system that governs spatialisation effects (such as stereo or surround-sound formats). It also covers figure and sonification auditory display features, such as spoken captions, spoken annotations and tick-marks, which are added to a figure to aid communication of the data.

Audio systems
*************

.. versionchanged:: 1.5
   ``'ambiX<N>'`` channels with ``m=0`` are now normalised to SN3D. Earlier versions made them 0.84 dB too loud.

A figure's audio system needs to be consistent for all sonifications, and is set when the figure is created (see :doc:`audio_figure`):

.. code-block:: python

   import strauss

   fig = strauss.AudioFigure(system='5.1')

   # or, for the current figure
   fig.close()
   strauss.sonify(x, y, channels='5.1')

The output channel format is chosen by the ``system`` keyword, and can be one of the following:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - System
     - Channels
   * - ``'mono'``
     - A single channel (no spatial effects).
   * - ``'stereo'``
     - Left and right.
   * - ``'5.1'``
     - Front left and right, centre, low-frequency (LFE), and left and right surround. The centre and LFE channels are silent, as sources are panned between the other four.
   * - ``'7.1'``
     - As ``'5.1'``, with two more channels directly left and right.
   * - ``'ambiX<N>'``
     - Ambisonics of order ``N`` (e.g. ``'ambiX1'``, ``'ambiX3'``), with (N+1)² channels in ACN order and SN3D normalisation. Ambisonic files describe the whole sound field, and need decoding for a particular set of speakers or for headphones.
   * - ``'custom'``
     - A custom set of channels, given as a dict in place of a string representing a standard system name.

A custom setup lists the azimuthal position (in radians, counter-clockwise from the front), type and label of each channel, in order. This one would be the same as ``'stereo'``:

.. code-block:: python

   import numpy as np

   fig = strauss.AudioFigure(system={'azimuths': [0.5*np.pi, 1.5*np.pi],
                                     'types': ['directional', 'directional'],
                                     'labels': ['L', 'R']})

The same dict can be given as ``channels`` to ``strauss.sonify``.

Note: for custom setups strauss will not check that the channels are valid, or that they are in a sensible order. It is up to you to ensure that your custom setup is correct, and you have a system capable of reproducing them! It may also be the case that additional metadata is required for your custom setup to be correctly interpreted by other software, such as a DAW. Again this can be handled with external tools.

Placing sources in space
************************

.. versionchanged:: 1.5
   ``'5.1'`` and ``'7.1'`` now pan pairwise (``'vbap'``) by default. Use ``surround_mixing='cardioid'`` for the old behaviour.

Sources are placed spatially for spatialisation by the audio system using the simple, left-right ``pan`` parameter, or fully specified using spatial angles (e.g. setting``azimuth`` and ``polar`` parameters). See :doc:`params` for more on parameter units.

This spatial information determines how a source's sound gets split between channels. For surround-sound, ``<N>.1`` systems, and custom setups, the ``surround_mixing`` option also controls the algorithm used to localise sources, choosing from one of the following:

* ``'vbap'``: pairwise panning, so each source's azimuthal component is interpolated between one or two channels, with remainder split between all spatial channels. This is the default for ``'5.1'`` and ``'7.1'``.
* ``'cardioid'``: each channel picks up sound over a broad, 'cardioid' antenna pattern, so a source's sound is reproduced in any channel that isn't at 180° to it's angular position. This was the behaviour of strauss surround channels prior to v1.5, and is the default for ``'stereo'``.

.. code-block:: python

   fig = strauss.AudioFigure(system='5.1', surround_mixing='cardioid')

   # or, for the current figure
   strauss.sonify(x, y, channels='5.1', surround_mixing='cardioid')

Other systems ignore ``surround_mixing``, with a warning.

Saving
******

.. versionchanged:: 1.5
   One ``save`` for every audio system, recording surround channel layouts. The loudest peak now sits exactly at ``master_volume``, where earlier headroom grew with the number of channels.

``save`` writes the figure's audio to a file. The type of file is specified by its extension:

.. code-block:: python

   fig.save('mix.wav')
   fig.save('mix.mp3')

* ``.wav`` files are written directly by Strauss, as 32-bit audio for mono and stereo.
* Other formats attempt conversion with ``ffmpeg``, which needs to be installed locally if not there already (see `ffmpeg.org <https://ffmpeg.org/download.html>`_). Strauss should raise an error if ``ffmpeg`` is required but not found, with further instructions.
* Surround format outputs are also passed through ``ffmpeg`` where it is available, applying extra metadata and using a 24-bit rate to maximise compatibility .

The master audio is scaled so that its loudest peak is at the value specified ``master_volume``, with maximum amplitude (``1``) by default. Give a lower amplitude, or a level in decibels, to leave some headroom:

.. code-block:: python

   fig.save('mix.wav', master_volume='-3 dB')

Captions (provisional)
**********************

.. versionchanged:: 1.5
   Captions belong to the audio figure, and can use the ``kokoro`` TTS engines.

A *caption* is a phrase spoken using text-to-speech before (or after) the audio, used to provide helpful context for understanding the sonification. A caption describes the whole audio figure, and is set using ``set_caption``:

.. code-block:: python

   fig.set_caption('The brightness of a pulsating star over ten days.')

or ``strauss.set_caption`` for the active figure. By default, the captions play before the content. Use ``position='post'`` for a caption that is heard afterwards, for example to summarise what was heard. A figure can have both:

.. code-block:: python

   fig.set_caption('The star pulsed five times.', position='post')

Setting a caption again replaces the one at that position, and a ``voice`` can be chosen (see :doc:`start`), with the later caption using the same voice as the first by default. Captions are included by ``save``, ``hear`` and ``notebook_display``, and in videos made by ``animate_mapping``, where the playhead waits for each caption to finish. Use ``fig.save('mix.wav', embed_caption=False)`` to leave them out of a file.

.. _sonification-captions:

Individual sonifications can also be given a ``caption``:

.. code-block:: python

   strauss.sonify(x, y, caption='The brightness of a pulsating star over ten days.')

These are only used if the figure has no ``'pre'`` caption of its own, when they are spoken before the sonifications, one after another, in the order the sonifications were added. ``fig.set_caption('')`` corresponds to no caption, and can be used to remove an existing one, while ``fig.set_caption(None)`` can be invoked to revert to using sonification-level captions if any have been set. A warning is given when the figure's caption overrides any set for constituent sonifications.

The text-to-speech engines used are described in :doc:`aliases`, with captioning needing one to be installed.

Ticks (provisional)
*******************

.. versionadded:: 1.5

"Ticks" are short (0.04s default), transient sounds marking values of the input data along the time axis, like the tick marks on a plot's axis. ``add_ticks`` places them across the figure's play range (see :doc:`audio_figure`), in the units of any data getting mapped to time:

.. code-block:: python

   fig.add_ticks()        # steps chosen automatically
   fig.add_ticks(10)      # a tick at every multiple of 10
   fig.add_ticks([0, 10, 20, 40, 80])

Without an ``increment``, ``strauss`` attempts to choose sensible steps automatically. Datetime steps are always fixed lengths of time by default (not calendar months or years, as these vary in length). If you'd prefer, say, the first of each month, you can can pass in an explicit list to ``add_ticks``, e.g. ``pd.date_range('2024-01-01', '2024-12-01', freq='MS')``). Steps of several days are counted from 1970, so can fall on arbitrary-looking dates, and daily ticks can move (e.g. from midnight to 01:00) once clocks change. Bear in mind that where valid datetimes are input, plot axes are labelled using calendar dates, so may not line up exactlywith the audible ticks! An increment places ticks at its multiples, and a list (as for ``matplotlib``'s ``set_xticks``) places them at the given positions. Calling ``add_ticks`` again replaces the ticks.

``duration`` is the length of each tick in seconds (``0.04`` by default), and ``level`` is their volume, as an amplitude or a string in decibels relative to the loudest peak across the sonifications (``0.25`` by default).

Once added, ticks are mixed into the figure audio whenever it is rendered, so are included by ``save``, ``hear`` and ``notebook_display``. ``get_tick_times`` returns the tick values and their times in seconds, ``mute_ticks`` mutes them (or unmutes, with ``mute=False``) keeping their settings, and ``remove_ticks`` removes them. Each has a top-level equivalent, e.g. ``strauss.add_ticks()``.

A ``Sonification`` made with the low level interface (see :doc:`elements`) has similar tick functionality. A standalone sonification puts ticks across the time range of its own data, while one in a figure ticks across the figure's set *play range*, such that ticks span the overall figure.
