from evaluate import resolve_output_mode


def test_train_confirmed_mode_disables_extra_postprocessing():
    base_mode, skip_postprocess = resolve_output_mode("train_confirmed")

    assert base_mode == "confirmed"
    assert skip_postprocess is True


def test_train_all_mode_disables_extra_postprocessing():
    base_mode, skip_postprocess = resolve_output_mode("train_all")

    assert base_mode == "all"
    assert skip_postprocess is True


def test_regular_confirmed_mode_keeps_postprocessing():
    base_mode, skip_postprocess = resolve_output_mode("confirmed")

    assert base_mode == "confirmed"
    assert skip_postprocess is False
