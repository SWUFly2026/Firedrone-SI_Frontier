import pytest
from final_approach import FinalApproachPolicy, hard_min_cm


def test_far_range_moves_forward_capped_and_steers_to_heading():
    p = FinalApproachPolicy(30, heading=0)
    cmd, arrived = p.command(80, 1, yaw=4)
    assert not arrived and cmd[1] == 8 and cmd[3] == -2


def test_forward_slows_near_target_but_not_below_minimum():
    p = FinalApproachPolicy(30)
    cmd, _ = p.command(40, 1, 0)
    assert cmd[1] == 5       # never below the rc deadband


def test_large_heading_error_turns_without_forward():
    p = FinalApproachPolicy(30, heading=0)
    cmd, _ = p.command(70, 1, yaw=20)
    assert cmd[1] == 0 and cmd[3] == -4


def test_arrival_needs_three_distinct_samples_and_commands_zero():
    p = FinalApproachPolicy(30)
    assert p.command(33, 1, 0) == ((0, 0, 0, 0), False)
    assert p.command(33, 1, 0) == ((0, 0, 0, 0), False)   # same sample: not counted
    assert p.command(32, 2, 0) == ((0, 0, 0, 0), False)
    assert p.command(31, 3, 0) == ((0, 0, 0, 0), True)


def test_arrival_count_resets_if_range_opens_up():
    p = FinalApproachPolicy(30)
    p.command(32, 1, 0); p.command(32, 2, 0)
    p.command(40, 3, 0)
    assert p.arrival == 0


@pytest.mark.parametrize('bad', [None, 0, -1, 130, float('nan')])
def test_invalid_range_aborts(bad):
    with pytest.raises(RuntimeError, match='invalid'):
        FinalApproachPolicy(30).command(bad, 1, 0)


def test_hard_minimum_breach_aborts_when_it_repeats_and_never_retreats():
    p = FinalApproachPolicy(30)
    assert hard_min_cm(30) == 20
    assert p.command(19, 1, 0) == ((0, 0, 0, 0), False)       # one reading: hold still, do not land
    with pytest.raises(RuntimeError, match='breach'):
        p.command(18, 2, 0)                                    # a second distinct reading: real


def test_a_lone_short_reading_between_normal_ones_is_ignored():
    # Real log: 465 mm, then 187 mm, then back to ~440 mm. The 187 landed the drone.
    p = FinalApproachPolicy(30)
    p.command(46, 1, 0)
    assert p.command(19, 2, 0) == ((0, 0, 0, 0), False)
    cmd, arrived = p.command(44, 3, 0)                         # not a ToF jump from the last good 46
    assert cmd[1] >= 5 and not arrived and p.breaches == 0


def test_the_same_short_sample_twice_counts_once_and_a_very_short_one_aborts_at_once():
    p = FinalApproachPolicy(30)
    p.command(19, 1, 0)
    assert p.command(19, 1, 0) == ((0, 0, 0, 0), False)       # same sequence: not a second reading
    with pytest.raises(RuntimeError, match='breach'):
        FinalApproachPolicy(30).command(11, 1, 0)


def test_a_stalled_creep_below_the_deadband_pushes_a_little_harder_then_resets_on_progress():
    p = FinalApproachPolicy(30)
    forwards = [p.command(45, n, 0)[0][1] for n in range(1, 20)]    # stuck at 45 cm
    assert forwards[0] == 5 and forwards[-1] > 5 and max(forwards) <= 10
    assert forwards[4] == 7                                       # the 5th reading: stalled for 4, +2 at once
    cmd, _ = p.command(42, 30, 0)                                    # 3 cm closer: progress
    assert cmd[1] == 5 and p.boost == 0


def test_the_boost_stays_gentle_close_to_the_target():
    p = FinalApproachPolicy(30)
    forwards = [p.command(36, n, 0)[0][1] for n in range(1, 40)]
    assert max(forwards) <= 6


def test_range_jump_aborts():
    p = FinalApproachPolicy(30)
    p.command(70, 1, 0)
    with pytest.raises(RuntimeError, match='jump'):
        p.command(40, 2, 0)


def test_standoff_bounds():
    for bad in (10, 24, 71):
        with pytest.raises(ValueError):
            FinalApproachPolicy(bad)


def test_off_center_person_is_turned_toward_firmly_before_advancing():
    """Flight log: vision_err 0.03 -> 0.40 with yaw<=4 and the drone slid past the person."""
    p = FinalApproachPolicy(30, heading=0)
    cmd, _ = p.command(70, 1, 0, vision_err=0.30)
    assert cmd[1] == 0 and cmd[3] >= 12                      # turn right, firmly, no forward
    cmd, _ = p.command(68, 2, 0, vision_err=-0.30)
    assert cmd[1] == 0 and cmd[3] <= -12


def test_slightly_off_center_keeps_creeping_while_correcting():
    p = FinalApproachPolicy(30, heading=0)
    cmd, _ = p.command(70, 1, 0, vision_err=0.10)
    assert cmd[1] > 0 and cmd[3] >= 12
    cmd, _ = p.command(68, 2, 0, vision_err=0.03)
    assert cmd[1] > 0 and cmd[3] == 0
