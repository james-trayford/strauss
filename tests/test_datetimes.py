"""Datetimes given as input data are sonified as numbers, and given back as
datetimes in tables, plots and the figure's time axis."""
import datetime as dt
import warnings

import matplotlib
matplotlib.use('agg')
import numpy as np
import pandas as pd
import pytest

from strauss import datetimes
from strauss.audio_figure import AudioFigure
from strauss.sources import Events, Objects

N = 30
DAYS = pd.date_range('2024-03-01', periods=N, freq='D')
VALS = np.sin(np.arange(N)/5) + 2


@pytest.mark.parametrize('data', [
    DAYS, DAYS.to_series(), DAYS.to_numpy(), list(DAYS), tuple(DAYS.date),
    DAYS.to_pydatetime(), list(DAYS.to_numpy()),
    list(DAYS.strftime('%Y-%m-%d')), np.array(DAYS.strftime('%Y-%m-%dT%H:%M:%S')),
    pd.Series(DAYS.strftime('%d/%m/%Y')[15:].append(DAYS.strftime('%d/%m/%Y')[:15])),
    list(DAYS.strftime('%d %b %Y'))])
def test_forms_agree(data):
    numbers, tz = datetimes.convert(data)
    assert tz is None
    assert list(datetimes.restore(np.sort(numbers))) == list(DAYS)


@pytest.mark.parametrize('data', [
    [1, 2], np.arange(3.), ['2023', '2024'], ['1.5', '2'], ['kick', 'snare'],
    ['C4', 'E4'], ['now', 'today'], ['12:30', '12:45'], [None, np.nan], [], 'a.csv',
    [np.arange(3.), np.arange(2.)], np.array([1, 2], 'timedelta64[s]')])
def test_others_left_alone(data):
    assert datetimes.convert(data) is None


def test_missing_mixed_and_ambiguous():
    for data in (['2024-01-01', '', '2024-01-02 06:00'],
                 [dt.datetime(2024, 1, 1), None, dt.datetime(2024, 1, 2, 6)]):
        numbers, _ = datetimes.convert(data)
        assert list(np.isnan(numbers)) == [False, True, False]
        assert numbers[2] - numbers[0] == 1.25
    with pytest.raises(ValueError, match='not all'):
        datetimes.convert(['2024-01-01', 'kick'])
    with pytest.raises(ValueError, match='mixes'):
        datetimes.convert([dt.date(2024, 1, 1), 3.])
    with pytest.warns(UserWarning, match='read day first'):
        numbers, _ = datetimes.convert(['01/02/2024', '03/02/2024'])
    assert list(datetimes.restore(numbers).strftime('%m-%d')) == ['02-01', '02-03']
    # only one order fits all of these, so there's nothing to warn of
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for data in (['03/04/2024', '25/04/2024'], ['04/03/2024', '04/25/2024'],
                     ['25/04/2024', '03/04/2024'], ['04/25/2024', '04/03/2024']):
            numbers, _ = datetimes.convert(data)
            assert sorted(datetimes.restore(numbers).strftime('%m-%d')) == ['04-03', '04-25']


def test_microseconds_and_offsets_survive():
    times = pd.DatetimeIndex(['2024-03-01 04:05:06.789012', '1969-12-31 23:59:59.999999'])
    assert list(datetimes.restore(datetimes.convert(times)[0])) == list(times)
    numbers, tz = datetimes.convert(['2024-03-30T12:00+00:00', '2024-03-31T12:00+01:00'])
    assert str(tz) == 'UTC'
    assert numbers[1] - numbers[0] == pytest.approx(23/24)


@pytest.mark.parametrize('style', ['mallets', 'default'])
@pytest.mark.parametrize('tz', [None, 'Europe/London'])
def test_table_gives_datetimes(style, tz):
    days = DAYS.tz_localize(tz)
    fig = AudioFigure()
    fig.sonify(days, VALS, style=style)
    table = fig.get_table(include_input=True)
    assert list(table['Time (input)']) == list(days)
    assert isinstance(fig.get_play_range()[0], pd.Timestamp)
    assert fig.get_play_range()[0] == days[0]


def test_matches_numbers():
    """Datetimes sound just as the equivalent numbers do."""
    times = []
    for x in (list(DAYS.strftime('%Y-%m-%d')), np.arange(N, dtype=float)):
        fig = AudioFigure()
        fig.sonify(x, VALS, style='mallets')
        times.append(fig.get_table()['Time'].to_numpy())
    assert np.allclose(*times)


def test_frame_and_csv(tmp_path):
    frame = pd.DataFrame({'when': DAYS, 'value': VALS})
    frame.to_csv(tmp_path / 'data.csv', index=False)
    for data in (frame, str(tmp_path / 'data.csv')):
        fig = AudioFigure()
        fig.sonify(data, style='mallets')
        assert list(fig.get_table(include_input=True)['Time (input)']) == list(DAYS)


def test_play_range_and_rerun():
    fig = AudioFigure()
    fig.sonify(DAYS.tz_localize('America/New_York'), VALS, style='mallets', name='a')
    # taken in the axis' timezone
    fig.set_play_range('2024-03-05', dt.date(2024, 3, 20))
    lo, hi = fig.get_play_range()
    assert str(lo) == '2024-03-05 00:00:00-05:00'
    assert str(hi) == '2024-03-20 00:00:00-04:00'
    table = fig.get_table(include_input=True)
    assert table['Time (input)'].min() == lo
    with pytest.raises(ValueError, match='2024-04-01'):
        fig.set_play_range('2024-04-01', '2024-03-01')
    with pytest.raises(ValueError):
        fig.set_play_range('flares')


def test_datetime_limit_on_numbers_raises():
    fig = AudioFigure()
    fig.sonify(np.arange(N), VALS, style='mallets')
    with pytest.raises(ValueError, match='are numbers'):
        fig.set_play_range('2024-03-05')


def test_ticks():
    fig = AudioFigure()
    fig.sonify(DAYS.tz_localize('Asia/Kolkata'), VALS, style='mallets')
    fig.add_ticks(dt.timedelta(days=7))
    values, times = fig.get_tick_times()
    assert (values == values.normalize()).all()     # local midnight
    assert np.allclose(np.diff(values) / pd.Timedelta(days=1), 7)
    fig.add_ticks(['2024-03-10', '2024-03-20'])
    assert [str(v) for v in fig.get_tick_times()[0].date] == ['2024-03-10', '2024-03-20']
    fig.add_ticks()
    assert 3 <= len(fig.get_tick_times()[0]) <= 9


def test_mismatched_axes_warn():
    fig = AudioFigure()
    fig.sonify(DAYS, VALS, style='mallets', name='dates')
    with pytest.warns(UserWarning, match="don't share"):
        fig.sonify(np.arange(N), VALS + 1, style='mallets', name='numbers')
    with pytest.warns(UserWarning, match='taken to be in UTC'):
        fig.sonify(DAYS.tz_localize('UTC'), VALS + 2, style='mallets', name='utc')


def test_print_timeline(capsys):
    fig = AudioFigure()
    fig.sonify(DAYS, VALS, style='default')
    fig.print_timeline()
    assert 'play range 2024-03-01 00:00:00 - 2024-03-30 00:00:00' in capsys.readouterr().out


def test_sources_convert_but_not_labels():
    events = Events(['time', 'call'])
    labels = ['2024-01-01', '2024-01-02']
    events.fromdict({'time': labels, 'call': labels})
    assert events.datetimes == {'time': None}
    assert events.raw_mapping['call'] == labels
    objects = Objects(['time_evo', 'pitch'])
    objects.fromdict({'time_evo': [DAYS, list(DAYS[:5])], 'pitch': [0, 1]})
    assert [len(t) for t in objects.raw_mapping['time_evo']] == [N, 5]
    objects.apply_mapping_functions(map_lims={'time_evo': ('2024-03-01', dt.date(2024, 4, 1))})
    assert np.diff(objects.lims['time_evo']) == 31


@pytest.mark.parametrize('span', ['900D', '60D', '3D', '5h', '40s'])
def test_plot_axes(span):
    x = pd.date_range('2024-03-30 21:00', periods=N, freq=pd.Timedelta(span)/N, tz='Europe/London')
    fig = AudioFigure()
    fig.sonify(x, x[::-1], style='mallets')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        plot = fig.plot_mapping(show=False)
    ax = plot.axes[0]
    for axis in (ax.xaxis, ax.yaxis):
        labels = [t.get_text() for t in axis.get_ticklabels()]
        assert '2024' in ' '.join(labels)
    assert 'Europe/London' in ax.get_xlabel()
    matplotlib.pyplot.close(plot)


def test_animates():
    fig = AudioFigure()
    fig.sonify(DAYS, VALS, style='default', duration=1)
    anim = fig.animate_mapping(preview_fps=2, waveform=False)
    anim._draw_frame(0.5)
    anim._draw_was_started = True
