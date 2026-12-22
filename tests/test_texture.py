import math

from cpoint.score import make_score
from cpoint.texture import STATIC_SHARE, texture_profile, texture_rates


def rates(lines, **kw):
    return texture_rates([texture_profile(make_score(lines, **kw))])


def test_block_chords_over_a_walking_bass():
    # three upper voices in quarters, the bass in eighths: every off-beat move is the bass alone
    upper = [[(72, 1), (74, 1), (76, 1), (77, 1)], [(67, 1), (69, 1), (72, 1), (72, 1)], [(64, 1), (65, 1), (67, 1), (69, 1)]]
    bass = [(48, "1/2"), (50, "1/2"), (53, "1/2"), (52, "1/2"), (48, "1/2"), (47, "1/2"), (45, "1/2"), (43, "1/2")]
    p = texture_profile(make_score(upper + [bass]))
    assert p["onset_instants"] == 8 and p["lone_moves"] == 4 and p["lone_moves_bass"] == 4
    r = texture_rates([p])
    assert r["lone_move_share"] == 0.5 and r["lone_moves_in_bass"] == 1.0
    assert r["top_short_share"] == 0.0 and r["static_pieces"] == 0.0
    # the same motion in the top voice instead: still lone moves, none of them in the bass, and a tune of short notes
    top = [(72, "1/2"), (74, "1/2"), (76, "1/2"), (77, "1/2"), (79, "1/2"), (77, "1/2"), (76, "1/2"), (74, "1/2")]
    low = [(48, 1), (50, 1), (52, 1), (53, 1)]
    r = rates([top] + upper[1:] + [low])
    assert r["lone_move_share"] == 0.5 and r["lone_moves_in_bass"] == 0.0 and r["top_short_share"] == 1.0


def test_inner_repeats_count_inner_voices_only():
    top = [(72, 1), (72, 1), (72, 1), (72, 1)]            # repeats in the outer voices are not counted
    alto = [(67, 1), (67, 1), (65, 1), (65, 1)]           # two of three intervals are repeats
    tenor = [(64, 1), (62, 1), (60, 1), (59, 1)]          # none
    bass = [(48, 1), (48, 1), (48, 1), (48, 1)]
    r = rates([top, alto, tenor, bass])
    assert r["inner_repeat_share"] == 2 / 6
    two = rates([top, bass])
    assert math.isnan(two["inner_repeat_share"])           # two voices have no inner voice


def test_static_voice():
    moving = [(72, 1), (74, 1), (76, 1), (74, 1), (72, 1), (71, 1), (72, 2)]
    drone = [(67, 1), (67, 1), (67, 1), (67, 1), (67, 1), (65, 1), (64, 2)]       # 5 of 8 quarters on one pitch
    bass = [(48, 8)]                                                              # the lowest voice may hold: not counted
    p = texture_profile(make_score([moving, drone, bass]))
    assert p["max_static_share"] == 5 / 8 > STATIC_SHARE and p["static_pieces"] == 1
    lively = [(67, 1), (65, 1), (64, 1), (65, 1), (67, 1), (65, 1), (64, 2)]
    q = texture_profile(make_score([moving, lively, bass]))
    assert q["max_static_share"] == 4 / 8 and q["static_pieces"] == 0             # the top voice: C5 for exactly half; "more than half" is needed
    assert texture_rates([p, q])["static_pieces"] == 0.5


def test_pooling_sums_counts_and_transposition_changes_nothing():
    a = make_score([[(72, 1), (74, 1)], [(67, 2)], [(48, 1), (50, 1)]])
    b = make_score([[(72, "1/2"), (74, "1/2"), (76, 1)], [(67, 1), (67, 1)], [(48, 2)]])
    pa, pb = texture_profile(a), texture_profile(b)
    pooled = texture_rates([pa, pb])
    assert pooled["lone_move_share"] == (pa["lone_moves"] + pb["lone_moves"]) / (pa["onset_instants"] + pb["onset_instants"])
    assert pooled["top_short_share"] == 2 / 5
    assert texture_profile(b.transpose(-7)) == pb
    empty = texture_rates([])
    assert all(math.isnan(v) for v in empty.values())
