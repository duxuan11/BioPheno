from biopheno import config as cfg


def test_days_and_time_axis_are_consistent():
    """守口径：day→连续帧号的映射与 TIME_HOURS 必须对齐（day3=72h、day5=120h）。"""
    # 真实天数 0/3/5 的差是 3 和 2，SPOT 的标量 d_Frame 表达不了，只能压成 0/1/2 这三个连续帧号。
    assert cfg.DAYS == {"day0": 0, "day3": 1, "day5": 2}
    # 采样点间隔是 72h / 48h（不等宽）：时间图用小时轴，若误当等距帧轴会画错横轴刻度。
    assert [cfg.TIME_HOURS[d] for d in ("day0", "day3", "day5")] == [0.0, 72.0, 120.0]


def test_legacy_pixel_size_defaults_to_pixel_units():
    assert cfg.PIXEL_RES == 1.0
