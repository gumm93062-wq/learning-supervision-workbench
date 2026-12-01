from __future__ import annotations

from app.core.config import MAX_VIDEO_GENERATED_IMAGES, Settings


def test_video_frame_limit_defaults_to_community_cap(monkeypatch):
    monkeypatch.delenv("YWA_MAX_VIDEO_GENERATED_IMAGES", raising=False)
    settings = Settings.from_env()
    assert settings.max_video_generated_images == 1_000
    assert MAX_VIDEO_GENERATED_IMAGES == 1_000


def test_video_frame_limit_can_be_lowered_but_not_raised(monkeypatch):
    monkeypatch.setenv("YWA_MAX_VIDEO_GENERATED_IMAGES", "250")
    assert Settings.from_env().max_video_generated_images == 250

    monkeypatch.setenv("YWA_MAX_VIDEO_GENERATED_IMAGES", "5000")
    assert Settings.from_env().max_video_generated_images == 1_000
