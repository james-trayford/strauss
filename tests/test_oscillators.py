"""Checks of the synthesizer's waveforms.

Run with ``pytest tests/test_oscillators.py``. The last test compares the
waveforms with the exact ones of another package, and is skipped without it:
``pip install music`` (https://github.com/ttm/music).
"""
import numpy as np
import pytest

from strauss.generator import Synthesizer

RATE = 48000
WAVES = {'saw': 'sawtooth', 'square': 'square', 'tri': 'triangle'}


def oscillator(form, freq, seconds=1, phase=0.1234):
    """One plain oscillator, at a whole number of Hz."""
    synth = Synthesizer(samprate=RATE)
    synth.modify_preset({'oscillators': {
        'osc1': {'form': form, 'level': 1., 'detune': 0., 'phase': phase}}})
    return synth.combine_oscs(np.arange(seconds*RATE), freq)


def levels(values, freq):
    """Levels of the harmonics, and of everything that is not one.

    In one second of sound, a whole number of Hz falls on its own bin.
    """
    spectrum = np.abs(np.fft.rfft(values))/(RATE/2)
    harmonics = np.arange(freq, RATE//2, freq)
    level = spectrum[harmonics]
    spectrum[harmonics] = 0
    spectrum[0] = 0
    return level, spectrum


@pytest.mark.parametrize('freq', [221, 523, 1047, 2093, 4187])
@pytest.mark.parametrize('form, limit', [('saw', -50), ('square', -50), ('tri', -75)])
def test_no_loud_tones_between_the_harmonics(form, limit, freq):
    level, other = levels(oscillator(form, freq), freq)
    loudest = other[:10000].max()/level[0]
    assert 20*np.log10(loudest) < limit


@pytest.mark.parametrize('form, scale, power', [
    ('saw', 2/np.pi, 1), ('square', 4/np.pi, 1), ('tri', 8/np.pi**2, 2)])
def test_harmonics_follow_the_fourier_series(form, scale, power):
    level, _ = levels(oscillator(form, 220), 220)
    k = np.arange(1, 21)
    expected = scale/k**power*((form == 'saw') | (k % 2 == 1))
    np.testing.assert_allclose(level[:20], expected, atol=0.01*scale)


@pytest.mark.parametrize('form', WAVES)
def test_shape_away_from_the_jumps_is_unchanged(form):
    c = 100*np.arange(RATE)/RATE + 0.1234
    plain = {'saw': (2*c + 1) % 2 - 1,
             'square': np.sign((2*c + 1) % 2 - 1),
             'tri': 1 - abs((4*c + 1) % 4 - 2)}[form]
    away = np.abs((4*c + 0.5) % 1 - 0.5) > 4*100/RATE  # from every quarter cycle
    np.testing.assert_allclose(oscillator(form, 100)[away], plain[away], atol=1e-9)


@pytest.mark.parametrize('form', WAVES)
def test_against_an_exact_waveform(form):
    path = pytest.importorskip('music.core.synths.frequency_path')
    freq = 1047
    exact = path.bandlimited_frequency_path(
        np.full(RATE, float(freq)), sample_rate=RATE,
        waveform=WAVES[form], transition=0)
    level, _ = levels(oscillator(form, freq), freq)
    reference, _ = levels(exact, freq)
    audible = np.flatnonzero(reference[:9] > 1e-3)  # up to 9.4 kHz
    difference = 20*np.log10(level[audible]/reference[audible])
    assert np.abs(difference).max() < 1.5
