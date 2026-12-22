import math

from cpoint.harmony import CHORDS, chord_profile, chord_rates
from cpoint.score import make_score


def share(lines, **kw):
    return chord_rates([chord_profile(make_score(lines, **kw))])


def test_chord_shapes():
    assert frozenset({0, 4, 7}) in CHORDS and frozenset({2, 5, 9}) in CHORDS          # C major, D minor
    assert frozenset({7, 11, 2, 5}) in CHORDS and frozenset({7, 11, 5}) in CHORDS     # G7, and without its fifth
    assert frozenset({0, 4}) in CHORDS and frozenset({11, 2, 5}) in CHORDS            # bare third, diminished triad
    assert frozenset({0, 7}) not in CHORDS and frozenset({0}) not in CHORDS           # open fifth, unison
    assert frozenset({0, 2, 4}) not in CHORDS and frozenset({0, 1, 7}) not in CHORDS  # clusters


def test_a_plain_triad_and_a_cluster():
    assert share([[(72, 4)], [(67, 4)], [(64, 4)], [(48, 4)]])["chord_share"] == 1.0
    assert share([[(62, 4)], [(61, 4)], [(60, 4)]])["chord_share"] == 0.0


def test_a_passing_note_costs_its_own_time_only():
    # C major for a bar; the top voice passes through D for one quarter of the four
    r = share([[(72, 1), (74, 1), (76, 2)], [(67, 4)], [(64, 4)], [(48, 4)]])
    assert r["chord_share"] == 0.75
    # on the beat: all four slices begin on a beat here, so the same
    assert r["chord_share_on_beat"] == 0.75
    # an off-beat passing note does not touch the on-beat share
    r = share([[(72, "1/2"), (74, "1/2"), (76, 3)], [(67, 4)], [(64, 4)], [(48, 4)]])
    assert r["chord_share"] == 0.875 and r["chord_share_on_beat"] == 1.0


def test_transposition_changes_nothing_and_two_voices_say_nothing():
    lines = [[(72, 1), (74, 1), (76, 2)], [(67, 2), (65, 2)], [(64, 4)], [(48, 2), (50, 2)]]
    s = make_score(lines)
    assert chord_profile(s) == chord_profile(s.transpose(5))
    two = share([[(72, 4)], [(60, 4)]])
    assert math.isnan(two["chord_share"]) and math.isnan(two["chord_share_on_beat"])


def test_rests_reduce_the_texture_not_the_share():
    # the bass rests for half the bar: three voices still sound and still form the triad
    r = chord_profile(make_score([[(72, 4)], [(67, 4)], [(64, 4)], [(None, 2), (48, 2)]]))
    assert r["texture_time"] == 4.0 and r["chord_time"] == 4.0
    # with only two voices left the slice is not counted at all
    r = chord_profile(make_score([[(72, 4)], [(67, 4)], [(None, 2), (64, 2)], [(None, 2), (48, 2)]]))
    assert r["texture_time"] == 2.0 and r["chord_time"] == 2.0


def test_pooling_sums_times_before_dividing():
    a = chord_profile(make_score([[(72, 4)], [(67, 4)], [(64, 4)]]))                   # 4 quarters, all chord
    b = chord_profile(make_score([[(62, 12)], [(61, 12)], [(60, 12)]], meter=(3, 4)))  # 12 quarters, none
    assert chord_rates([a, b])["chord_share"] == 0.25
