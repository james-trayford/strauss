"""Captions spoken before a figure's mix (the figure's own, or else those of
its sonifications) and after it. Text-to-speech is faked by a tone, lasting 0.1 s a word."""
import warnings

import numpy as np
import pytest
from scipy.io import wavfile

import strauss
from strauss import tts_caption
from strauss.audio_figure import AudioFigure, _caption_pause

RATE = 48000
PAUSE = int(_caption_pause * RATE)
x = np.linspace(0, 10, 50)
y = np.sin(x) + 2


@pytest.fixture(autouse=True)
def spoken(monkeypatch):
    """The (text, voice) of each text-to-speech call made."""
    calls = []

    def fake(caption, samprate, model, caption_path):
        calls.append((caption, model))
        t = np.arange(speech_length(caption)) / samprate
        tone = 0.5 * 32767 * np.sin(2*np.pi*440*t)
        wavfile.write(caption_path, samprate, tone.astype(np.int16))

    monkeypatch.setattr(tts_caption, 'render_caption', fake)
    monkeypatch.setattr(tts_caption, '_caption_cache', {})
    monkeypatch.setattr(tts_caption, 'default_tts_voice', 'default')
    return calls


def speech_length(text):
    return int(0.1 * RATE) * len(text.split())


def make_fig(captions=(None,), **kwargs):
    fig = AudioFigure(**kwargs)
    for i, caption in enumerate(captions):
        fig.sonify(x, y + i, name=f's{i}', duration=1, caption=caption)
    return fig


def test_figure_caption_takes_precedence(spoken):
    fig = make_fig(['One.', 'Two.'])
    with pytest.warns(UserWarning, match=r"\['s0', 's1'\]"):
        fig.set_caption('The whole figure.', voice='v')
    fig.render()
    # nothing is spoken until output, and then not the unused captions
    assert spoken == []
    out = fig._output_audio()
    assert spoken == [('The whole figure.', 'v')]
    lead = speech_length('The whole figure.') + PAUSE
    assert out.shape[0] == lead + fig.master_audio.shape[0]
    np.testing.assert_array_equal(out[lead:], fig.master_audio)
    assert not out[lead - PAUSE:lead].any()
    assert np.abs(out[:lead]).max() == np.abs(fig.master_audio).max()


def test_sonification_captions_joined_in_order():
    fig = make_fig(['One', None, 'Is it two?', 'He said "three."'])
    assert fig._resolve_caption() == ('One.\nIs it two?\nHe said "three."', None)


def test_empty_and_none():
    fig = make_fig(['One.'])
    fig.render()
    fig.set_caption('')
    assert fig._output_audio() is fig.master_audio
    fig.set_caption('  ')
    assert fig._output_audio() is fig.master_audio
    fig.set_caption(None)
    assert fig._resolve_caption() == ('One.', None)
    with pytest.raises(TypeError):
        fig.set_caption(3)


def test_warns_of_overridden_captions():
    fig = make_fig([None])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # nothing to override, or no caption chosen
        fig.set_caption('Figure.')
        fig.sonify(x, y + 1, name='plain', duration=1)
        fig.set_caption('')
        fig.sonify(x, y + 2, name='late', duration=1, caption='Late.')
        fig.set_caption(None)
    with pytest.warns(UserWarning, match=r"\['late'\]"):
        fig.set_caption('Figure.')
    # adding a captioned sonification after, or captioning one
    with pytest.warns(UserWarning, match=r"\['later'\]"):
        fig.sonify(x, y + 3, name='later', duration=1, caption='Later.')
    with pytest.warns(UserWarning, match=r"\['plain'\]"):
        fig.sonify(x, y + 1, name='plain', duration=1, caption='Now.')
    # output, and re-running for a new play range, don't repeat it
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message="The figure's caption")
        fig.set_play_range(2, 8)
        fig.render()
        fig._output_audio()


def test_removed_sonification_drops_its_caption():
    fig = make_fig(['One.', 'Two.'])
    fig.remove('s0')
    assert fig._resolve_caption()[0] == 'Two.'


def test_voice():
    fig = make_fig(['One.', 'Two.'])
    first, second = fig.sonifications.values()
    second.ttsmodel = 'b'
    assert fig._resolve_caption()[1] == 'b'
    first.ttsmodel = 'a'
    with pytest.warns(UserWarning, match='different voices'):
        assert fig._resolve_caption()[1] == 'a'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fig.set_caption(None, voice='c')
        assert fig._resolve_caption()[1] == 'c'


def test_no_caption_is_just_the_mix(spoken):
    fig = make_fig()
    fig.render()
    assert fig._output_audio() is fig.master_audio
    assert spoken == []


def test_spoken_once_as_the_mix_changes(spoken):
    fig = make_fig(['One.', 'Two.'])
    fig.set_caption('Figure.')
    for change in (lambda: None,
                   lambda: fig.set_play_range(2, 8),
                   lambda: fig.set_level('s0', '-6 dB'),
                   lambda: fig.add_ticks(2)):
        change()
        fig.render()
        fig._output_audio()
    assert len(spoken) == 1


def test_ticks_unmoved_by_caption():
    fig = make_fig()
    fig.add_ticks(2)
    fig.render()
    before, times = fig.master_audio.copy(), fig.get_tick_times()[1]
    fig.set_caption('Figure.')
    fig.render()
    np.testing.assert_array_equal(fig.master_audio, before)
    np.testing.assert_array_equal(fig.get_tick_times()[1], times)


def test_repeat_call_updates_caption():
    fig = make_fig(['Old.'])
    fig.sonify(x, y, name='s0', duration=1, caption='New.')
    assert list(fig.sonifications) == ['s0']
    assert fig._resolve_caption()[0] == 'New.'
    # and is kept when the sonification is re-run
    fig.set_play_range(2, 8)
    fig.render()
    assert fig._resolve_caption()[0] == 'New.'


@pytest.mark.parametrize('system', ['mono', 'stereo', '5.1', 'ambiX1'])
def test_save(system, tmp_path):
    fig = make_fig(system=system)
    fig.set_caption('Figure.')
    sizes = {}
    for embed in (True, False):
        path = tmp_path / f'{embed}.wav'
        fig.save(str(path), embed_caption=embed)
        sizes[embed] = wavfile.read(path)[1].shape[0]
    assert sizes[False] == fig.master_audio.shape[0]
    assert sizes[True] - sizes[False] == speech_length('Figure.') + PAUSE


def test_hear_plays_caption(monkeypatch):
    played = []
    monkeypatch.setattr('strauss.audio_figure.play_audio',
                        lambda audio, *args, **kwargs: played.append(audio))
    fig = make_fig()
    fig.set_caption('Figure.')
    fig.hear()
    assert played[0].shape[0] == fig._output_audio().shape[0]
    assert np.abs(played[0]).max() <= 1


def test_top_level():
    strauss.close()
    strauss.sonify(x, y, duration=1)
    strauss.set_caption('Figure.', voice='v')
    strauss.set_caption('After.', position='post')
    fig = strauss._get_current_figure()
    assert fig._resolve_caption() == ('Figure.', 'v')
    assert fig._resolve_caption('post') == ('After.', 'v')
    strauss.close()


def test_standalone_sonification(spoken, tmp_path):
    soni = make_fig(['One.']).sonifications['s0']
    assert not soni.is_rendered
    soni.render(progress=False)
    assert soni.is_rendered and spoken == []
    soni._make_out_array(embed_caption=False)
    assert spoken == []
    n = speech_length('One.')
    out = soni._make_out_array()
    assert out.shape[0] == n + soni.out_channels['0'].values.size
    # a new caption is picked up without rendering again
    soni.caption = 'One two.'
    assert soni.caption_channels['0'].values.size == 2*n


@pytest.mark.parametrize('pre', [None, 'Before this.'])
def test_post_caption(pre):
    fig = make_fig()
    fig.set_caption(pre)
    fig.set_caption('After.', position='post')
    fig.render()
    out, n = fig._output_audio(), fig.master_audio.shape[0]
    lead = speech_length(pre) + PAUSE if pre else 0
    assert out.shape[0] == lead + n + PAUSE + speech_length('After.')
    np.testing.assert_array_equal(out[lead:lead + n], fig.master_audio)
    # the pause comes between the content and the caption
    assert not out[lead + n:lead + n + PAUSE].any()
    assert np.abs(out[lead + n + PAUSE:]).max() == np.abs(fig.master_audio).max()
    assert fig._output_audio(embed_caption=False) is fig.master_audio


def test_positions_are_independent():
    fig = make_fig(['One.'])
    with warnings.catch_warnings():
        # the sonifications' captions are still spoken before
        warnings.simplefilter('error')
        fig.set_caption('After.', position='post')
    assert fig._resolve_caption('pre')[0] == 'One.'
    assert fig._resolve_caption('post')[0] == 'After.'
    fig.set_caption('')
    assert fig._resolve_caption('pre')[0] == ''
    assert fig._resolve_caption('post')[0] == 'After.'
    fig.set_caption(None)
    for nothing in ('', None):
        fig.set_caption('After.', position='post')
        fig.set_caption(nothing, position='post')
        assert fig._resolve_caption('post')[0] == ''
        assert fig._resolve_caption('pre')[0] == 'One.'
    with pytest.raises(ValueError, match='middle'):
        fig.set_caption('Where?', position='middle')


def test_post_voice_follows_pre():
    fig = make_fig(['One.', 'Two.'])
    fig.set_caption('After.', position='post')
    assert fig._resolve_caption('post')[1] is None
    first, second = fig.sonifications.values()
    first.ttsmodel, second.ttsmodel = 'a', 'b'
    assert fig._resolve_caption('post')[1] == 'a'
    fig.set_caption(None, voice='c')
    assert fig._resolve_caption('post')[1] == 'c'
    fig.set_caption('After.', voice='d', position='post')
    assert fig._resolve_caption('post')[1] == 'd'
    assert fig._resolve_caption('pre')[1] == 'c'


@pytest.mark.parametrize('ncol', [1, 2])
def test_video_holds_playhead(ncol, monkeypatch):
    from strauss import plotting
    seen = {}
    monkeypatch.setattr(plotting, 'stream_video',
                        lambda fig, draw, duration, fps, dpi, write_audio, fname,
                        ffmpeg_output, audio_codec, lead, tail: seen.update(
                            duration=duration, lead=lead, tail=tail,
                            write=write_audio))
    fig = make_fig([None]*ncol)
    fig.set_caption('Figure.')
    fig.set_caption('And then after.', position='post')
    fig.animate_mapping(fname='unused.mp4', waveform=False)
    assert seen['lead'] == (speech_length('Figure.') + PAUSE) / RATE
    assert seen['tail'] == (speech_length('And then after.') + PAUSE) / RATE
    assert seen['duration'] == fig.master_audio.shape[0] / RATE
    assert seen['write'] == fig.save


def test_save_stereo_caption_first(tmp_path):
    import wavio
    soni = make_fig(['One.']).sonifications['s0']
    soni.render(progress=False)
    soni.out_channels['0'].values[:] = soni.out_channels['1'].values[:] = 0
    soni.out_channels['0'].values[-1] = 1
    path = str(tmp_path / 'out.wav')
    soni.save_stereo(path)
    data = wavio.read(path).data
    assert np.abs(data[:speech_length('One.'), 0]).max() > 0
    assert not data[speech_length('One.'):-1].any()


@pytest.mark.parametrize('system, nchan', [('mono', 1), ('stereo', 2)])
def test_save_stereo_keeps_channels_in_phase(system, nchan, tmp_path):
    import wavio
    soni = make_fig(system=system).sonifications['s0']
    soni.render(progress=False)
    path = str(tmp_path / 'out.wav')
    soni.save_stereo(path)
    data = wavio.read(path).data.astype(float)
    assert data.shape[1] == nchan
    for c in range(nchan):
        assert np.corrcoef(data[:, c], soni.out_channels[str(c)].values)[0, 1] > 0.99
