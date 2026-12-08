"""Table headers are a fixed two levels, name and unit, so changing their
depth is a deliberate API change."""
import io

import numpy as np
import pandas as pd
import pytest
import yaml

from strauss.audio_figure import AudioFigure


@pytest.fixture
def data():
    x = np.linspace(1, 10, 20)
    return x, np.sin(x) + 2


def test_event_table_two_levels(data):
    fig = AudioFigure()
    fig.sonify(*data, style='mallets', name='events')
    for include_input in (False, True):
        table = fig.get_table('events', include_input=include_input)
        assert table.columns.nlevels == 2


def test_object_table_two_levels(data):
    fig = AudioFigure()
    fig.sonify(*data, name='object')
    table = fig.get_table('object', include_input=True, include_unheard=True)
    assert table.columns.nlevels == 2


def test_input_name_notes_transform(data, tmp_path):
    style = {'name': 'log pitch', 'sources': 'events',
             'generator': {'type': 'sampler', 'sample': 'mallet'},
             'map': [{'output': 'time'},
                     {'output': 'pitch', 'function': ['log10', 'invert']}],
             'notes': 'C11'}
    path = tmp_path / 'log_pitch.yml'
    path.write_text(yaml.safe_dump(style))
    fig = AudioFigure()
    fig.sonify(*data, style=str(path), name='events')
    columns = list(fig.get_table('events', include_input=True).columns)
    assert ('Time (input)', '') in columns
    assert ('Pitch (input)', '[-log10(input)]') in columns


def test_csv_round_trip(data):
    fig = AudioFigure()
    fig.sonify(*data, style='mallets', name='events')
    table = fig.get_table('events', include_input=True)
    back = pd.read_csv(io.StringIO(table.to_csv(index=False)), header=[0, 1])
    assert list(back.columns.get_level_values(0)) == \
        list(table.columns.get_level_values(0))
