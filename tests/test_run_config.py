import pytest

from engine.run_config import RunConfig


def write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_values_from_the_file_are_used(tmp_path):
    path = write(tmp_path, """
data:
  path: some/text.txt
model:
  context_length: 8
  num_layers: 3
training:
  batch_size: 8
""")
    config = RunConfig.from_yaml(path)
    assert config.data_path == "some/text.txt"
    assert config.training.batch_size == 8
    assert config.model_config(vocab_size=65).num_layers == 3


def test_settings_left_out_keep_their_defaults(tmp_path):
    # context_length has no default: every config file must set it
    config = RunConfig.from_yaml(write(tmp_path, "data:\n  path: t.txt\nmodel:\n  context_length: 8\n"))
    assert config.training.learning_rate == 1e-3
    assert config.model_config(vocab_size=65).embedding_dim == 64


def test_a_misspelled_setting_is_an_error(tmp_path):
    path = write(tmp_path, "data:\n  path: t.txt\ntraining:\n  bach_size: 8\n")
    with pytest.raises(TypeError):
        RunConfig.from_yaml(path)


def test_a_missing_data_path_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        RunConfig.from_yaml(write(tmp_path, "training:\n  batch_size: 8\n"))


def test_a_misspelled_model_setting_is_an_error_when_loading(tmp_path):
    path = write(tmp_path, "data:\n  path: t.txt\nmodel:\n  num_layer: 3\n")
    with pytest.raises(TypeError):
        RunConfig.from_yaml(path)
