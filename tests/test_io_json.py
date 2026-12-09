import json
import numpy as np
import pytest
from app.common.io import write_json


def test_numpy_model_summary_is_saved_without_losing_integer_counts(tmp_path):
    path = tmp_path / '模型统计.json'
    write_json(path, [{'Class': 'surface_pit', 'Images': np.int64(6),
                      'Instances': np.int32(6), 'Recall': np.float32(1.)}])
    assert json.loads(path.read_text(encoding='utf-8')) == [
        {'Class': 'surface_pit', 'Images': 6, 'Instances': 6, 'Recall': 1.}]


def test_unsupported_statistics_do_not_damage_existing_report(tmp_path):
    path = tmp_path / 'report.json'
    write_json(path, {'ready': True})
    with pytest.raises(TypeError):
        write_json(path, {'unsupported': object()})
    assert json.loads(path.read_text(encoding='utf-8')) == {'ready': True}
    assert list(tmp_path.iterdir()) == [path]
