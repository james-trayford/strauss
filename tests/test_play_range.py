"""Play range ends set by a sonification's window, or by the overlap of
every window."""
import numpy as np
import pytest

from strauss.audio_figure import AudioFigure


@pytest.fixture
def fig():
    """A survey over days 0 - 20 and flares over days 8 - 14."""
    days = np.linspace(0, 20, 50)
    flare_days = np.linspace(8, 14, 6)
    fig = AudioFigure()
    fig.sonify(days, np.sin(days) + 2, name='survey')
    fig.sonify(flare_days, np.ones(6), style='mallets', name='flares')
    return fig


def test_overlap(fig):
    fig.set_play_range(auto='overlap')
    lo = fig.windows['flares'][0]
    hi = min(fig.windows['survey'][1], fig.windows['flares'][1])
    assert fig.get_play_range() == pytest.approx((lo, hi))


def test_last_set_wins(fig):
    fig.set_play_range(auto='overlap')
    fig.set_play_range(hi=18)
    assert fig.get_play_range() == pytest.approx((fig.windows['flares'][0], 18))
    fig.set_play_range(auto=True)
    assert fig.get_play_range() == pytest.approx(fig._windows_extent())


def test_names(fig):
    fig.set_play_range('survey', 'flares')
    assert fig.get_play_range() == pytest.approx(
        (fig.windows['survey'][0], fig.windows['flares'][1]))


def test_rename_and_remove(fig):
    fig.set_play_range('survey', 'flares')
    fig.rename('flares', 'follow-up')
    assert fig.play_range == ['survey', 'follow-up']
    end = fig.windows['follow-up'][1]
    fig.remove('follow-up')
    # the end stays where the removed sonification's window ended
    assert fig.play_range == ['survey', pytest.approx(end)]
    assert fig.get_play_range()[1] == pytest.approx(end)


@pytest.mark.parametrize('kwargs', [dict(lo='nope'), dict(auto='x'),
                                    dict(hi='abc%')])
def test_bad_ends_raise(fig, kwargs):
    before = list(fig.play_range)
    with pytest.raises(ValueError):
        fig.set_play_range(**kwargs)
    assert fig.play_range == before


@pytest.fixture
def fit_first():
    """A fitted layer timed by row number, then one sharing days 1472 - 1558."""
    rows = np.arange(1625.)
    days = np.linspace(1472, 1558, 20)
    fig = AudioFigure()
    fig.sonify(rows, np.sin(rows/50) + 2, name='rows', time_scaling='fit')
    fig.sonify(days, np.linspace(1, 2, 20), style='mallets', name='days')
    return fig


@pytest.mark.parametrize('auto', [True, 'overlap'])
def test_fit_first_leaves_axis_to_shared(fit_first, auto):
    fit_first.set_play_range(auto=auto)
    assert fit_first.get_play_range() == pytest.approx(fit_first.windows['days'])
    # so the shared layer is heard over the whole duration
    fit_first._refresh()
    assert fit_first.time_lims['days'] == pytest.approx(fit_first.windows['days'])
    assert fit_first.time_lims['rows'] == pytest.approx(fit_first.windows['rows'])


def test_all_fit_uses_first():
    fig = AudioFigure()
    for name, end in (('a', 10), ('b', 50)):
        t = np.linspace(0, end, 20)
        fig.sonify(t, np.sin(t) + 2, name=name, time_scaling='fit')
    assert fig.get_play_range() == pytest.approx(fig.windows['a'])
