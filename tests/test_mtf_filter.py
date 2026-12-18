from engine.trend_following import SetupResult, apply_higher_timeframe_filter


def make_setup(direction='BUY'):
    return SetupResult(direction, 'Early' if direction != 'WAIT' else 'Wait', 70, 75, None,
                       ('โครงสร้างสนับสนุน',), (), 'bullish' if direction == 'BUY' else 'bearish')


def test_mtf_opposition_blocks_setup():
    result = apply_higher_timeframe_filter(make_setup('BUY'), {'overall': 'bearish'})
    assert result.direction == 'WAIT'
    assert result.entry_style == 'Wait'
    assert any('สวนทาง' in reason for reason in result.blocked_reasons)


def test_mtf_alignment_keeps_setup_and_adds_reason():
    result = apply_higher_timeframe_filter(make_setup('BUY'), {'overall': 'bullish'})
    assert result.direction == 'BUY'
    assert any('สนับสนุน' in reason for reason in result.reasons)


def test_neutral_mtf_does_not_force_direction_or_block():
    result = apply_higher_timeframe_filter(make_setup('SELL'), {'overall': 'neutral'})
    assert result.direction == 'SELL'
    assert result.blocked_reasons == ()
