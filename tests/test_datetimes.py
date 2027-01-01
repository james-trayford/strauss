"""Datetimes given as input data are sonified as numbers, and given back as
datetimes in tables, plots and the figure's time axis."""
import datetime as dt
import warnings

import matplotlib
matplotlib.use('agg')
import numpy as np
import pandas as pd
import pytest

from strauss import datetimes, utilities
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
    with pytest.warns(UserWarning, match=r"'numbers' has numbers for times \(0 to 29\).*"
                      r"2024-03-01 00:00 to 2024-03-30 00:00, or days 19783 to 19812.*"
                      "origin='2024-03-01'"):
        fig.sonify(np.arange(N), VALS + 1, style='mallets', name='numbers')
    with pytest.warns(UserWarning, match='taken to be in UTC'):
        fig.sonify(DAYS.tz_localize('UTC'), VALS + 2, style='mallets', name='utc')


def test_print_timeline(capsys):
    fig = AudioFigure()
    fig.sonify(DAYS, VALS, style='default')
    fig.print_timeline()
    out = capsys.readouterr().out
    assert 'play range 2024-03-01 00:00 - 2024-03-30 00:00 over 10 s' in out
    assert '(days, used internally: 19783 - 19812, of 19783 - 19812)' in out
    fig.set_play_range('2024-03-10 06:00', '2024-03-12 00:00:30')
    fig.print_timeline()
    out = capsys.readouterr().out
    assert '2024-03-10 06:00:00 - 2024-03-12 00:00:30' in out
    assert '19792.25 - 19794.00035' in out


def test_timeline_numbers_told_apart(capsys):
    fig = AudioFigure()
    fig.sonify(np.arange(N) + 1e6, VALS, style='default')
    fig.print_timeline()
    assert 'play range 1000000 - 1000029 over' in capsys.readouterr().out


US = list(DAYS.strftime('%m/%d/%Y'))
AMBIGUOUS = US[:12]     # 1 to 12 March, month first


def quiet_figure(*args, **kwargs):
    """ A figure of one sonification, raising on any warning """
    fig = AudioFigure()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.sonify(*args, style='default', **kwargs)
    return fig


@pytest.mark.parametrize('kwargs', [{'day_first': False}, {'datetime_format': '%m/%d/%Y'}])
def test_given_format(kwargs, tmp_path):
    frame = pd.DataFrame({'when': AMBIGUOUS, 'value': VALS[:12]})
    frame.to_csv(tmp_path / 'data.csv', index=False)
    for data in ((AMBIGUOUS, VALS[:12]), (frame,), (str(tmp_path / 'data.csv'),)):
        fig = quiet_figure(*data, **kwargs)
        assert fig.get_play_range() == (DAYS[0], DAYS[11])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            # read as the data is, and ISO as ever
            fig.set_play_range('03/04/2024', '2024-03-08')
            fig.add_ticks(['03/05/2024', '2024-03-06'])
        assert fig.get_play_range() == (DAYS[3], DAYS[7])
        assert list(fig.get_tick_times()[0]) == [DAYS[4], DAYS[5]]
        # still so once re-run
        assert list(fig.get_table(include_input=True)['Time (input)']) == list(DAYS[3:8])


def test_day_first_given_and_inferred():
    fig = quiet_figure(AMBIGUOUS, VALS[:12], day_first=True)
    assert fig.get_play_range()[1] == pd.Timestamp('2024-12-03')
    # month first, as inferred from the rest of the data
    fig = quiet_figure(US, VALS)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.set_play_range('03/04/2024')
    assert fig.get_play_range()[0] == DAYS[3]
    with pytest.raises(ValueError, match="can't be read month first"):
        fig.set_play_range('25/03/2024')


def test_strict_formats():
    fig = AudioFigure()
    for times in (US, US[::-1]):
        with pytest.raises(ValueError, match='day first'):
            fig.sonify(times, VALS, day_first=True)
    with pytest.raises(ValueError, match="can't all be read"):
        fig.sonify(US, VALS, datetime_format='%d/%m/%Y')
    with pytest.raises(ValueError, match='not both'):
        fig.sonify(US, VALS, day_first=False, datetime_format='%m/%d/%Y')
    with pytest.raises(ValueError, match='not True or False'):
        fig.sonify(US, VALS, day_first='yes')
    with pytest.raises(ValueError, match='no data are datetimes'):
        fig.sonify(np.arange(N), VALS, datetime_format='%Y%m%d')
    assert not fig.sonifications


def test_strings_of_digits():
    digits = list(DAYS.strftime('%Y%m%d'))
    assert datetimes.convert(digits) is None
    fig = quiet_figure(digits, VALS, datetime_format='%Y%m%d')
    fig.set_play_range('20240305', '50%')
    assert fig.get_play_range()[0] == DAYS[4]


def test_differing_orders_fall_back():
    fig = quiet_figure(US, VALS)
    fig.sonify(list(DAYS.strftime('%d/%m/%Y')), VALS + 1, style='mallets')
    with pytest.warns(UserWarning, match='read day first'):
        fig.set_play_range(hi='04/03/2024')
    assert fig.get_play_range()[1] == DAYS[3]


@pytest.mark.parametrize('numbers_first', [True, False])
def test_datetimes_take_precedence(numbers_first):
    dates, numbers = DAYS.tz_localize('Europe/London'), np.arange(N) + 19780.
    given = [(dates, VALS, 'dates'), (numbers, VALS + 1, 'numbers')]
    fig = AudioFigure()
    with pytest.warns(UserWarning, match=r"'numbers' has numbers for times \(19780 to 19809\)"):
        for x, y, name in given[::-1] if numbers_first else given:
            fig.sonify(x, y, style='default', name=name)
    lo, hi = fig.get_play_range()
    assert (str(lo), hi) == ('2024-02-27 00:00:00+00:00', dates[-1])
    assert fig.get_play_range(as_numbers=True) == (19780., 19812.)
    windows = fig.get_windows()
    assert windows['dates'] == (dates[0], dates[-1])
    assert windows['numbers'][0] == lo
    assert fig.get_windows(as_numbers=True)['numbers'] == (19780., 19809.)
    fig.set_play_range('2024-03-05')
    fig.add_ticks(['2024-03-10'])
    assert fig.get_play_range()[0] == fig.get_windows()['dates'][0] + dt.timedelta(days=4)
    assert len(fig.get_tick_times()[0]) == 1
    # tables give inputs as they were
    table = fig.get_table('numbers', include_input=True)
    assert table['Time (input)'].to_numpy().dtype == float
    # and columns of plots match
    plot = fig.plot_mapping(show=False)
    plot.canvas.draw()
    labels = [ax.get_xlabel() for ax in plot.axes if 'input' in ax.get_xlabel()]
    assert labels == ['Time input [Europe/London]']*2
    matplotlib.pyplot.close(plot)


def test_windows_of_fit_and_untimed():
    fig = quiet_figure(DAYS, VALS, name='dates')
    fig.sonify(np.arange(N), VALS + 1, style='default', name='fit', time_scaling='fit')
    assert fig.get_windows() == {'dates': (DAYS[0], DAYS[-1]), 'fit': (0., N - 1.)}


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
    fig.sonify(x, x[::-1], style='default')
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


@pytest.mark.parametrize('span', [1e-3, 0.7, 5, 45, 600, 5400, 86400, 3*86400, 5*86400,
                                  20*86400, 182*86400, 366*86400, 4000*86400])
def test_automatic_ticks_evenly_spaced(span):
    # across the change to British Summer Time, months and leap years
    tz = 'Europe/London'
    lo = datetimes.convert_one('2024-03-31 00:30', tz)
    values = utilities.tick_positions(lo, lo + span/86400, tz=tz)
    assert 3 <= len(values) <= 9
    gaps = np.diff(values)*86400
    # date numbers resolve about a microsecond
    np.testing.assert_allclose(gaps, gaps[0], rtol=1e-9, atol=5e-6)
