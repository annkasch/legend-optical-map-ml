"""Stream field config on the box photon store: the chosen field (raw position + raw momentum)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "configs" / "photon_x+300+500_y-100+100_z-100+100"
BASE = "field_raw_mom.cos_lr3e-3_p40_b16384"


def test_base_field_is_raw_raw_with_a_score():
    from schemas.surrogates import load_score_config, load_stream_config

    base = load_stream_config(FOLDER / f"{BASE}.yaml")
    assert base.model.kind == "field" and base.model.encoding.kind == "none"
    assert base.model.direction.encoding == "momentum"
    assert base.training.lr_schedule.kind == "cosine" and base.training.learning_rate == 3e-3
    assert (base.training.n_passes, base.training.batch_size) == (40, 16384)
    assert not base.event_source_options.get("extra_columns")
    score = load_score_config(FOLDER / f"score.{BASE}.yaml")
    assert score.run == base.output_directory
    assert score.output_directory == base.output_directory / "score_rate_validation_hf"
    assert score.sets == ["rate_validation/hf"]
