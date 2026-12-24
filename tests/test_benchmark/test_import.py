def test_benchmark_package_imports():
    import mushin.benchmark  # noqa: F401


def test_third_party_deps_available():
    import pandas  # noqa: F401
    import scipy.stats  # noqa: F401
    import torchmetrics  # noqa: F401


def test_public_task_api_exports():
    import mushin
    from mushin import Task, benchmark, get_task, list_tasks, register_task  # noqa: F401

    for name in ["Task", "register_task", "get_task", "list_tasks"]:
        assert name in mushin.__all__, f"{name} missing from mushin.__all__"
        assert name in benchmark.__all__, f"{name} missing from benchmark.__all__"
    # The batteries live in mushin.benchmark alone, not on mushin itself
    # (deprecated there in 0.22, then removed).
    for name in [
        "classification_battery",
        "segmentation_battery",
        "regression_battery",
        "detection_battery",
        "retrieval_battery",
        "image_quality_battery",
        "audio_battery",
    ]:
        assert not hasattr(mushin, name), f"mushin.{name} still resolves"
        assert name not in mushin.__all__, f"{name} still in mushin.__all__"
        assert name in benchmark.__all__, f"{name} missing from benchmark.__all__"
    assert callable(benchmark.classification_battery)
    assert "classification" in list_tasks()
