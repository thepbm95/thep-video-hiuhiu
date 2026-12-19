"""`cuts_from_scores`: which frames of ffmpeg's scene score are a cut (B1b round 9)."""

from vian_studio.intelligence.regions import cuts_from_scores

# the frames of 2c6f52d4 (a party clip with three shots) that score from 0.1, as ffmpeg gave them
PARTY = [(0.05, 0.143), (2.05, 0.283), (2.08, 0.221), (4.08, 0.200), (4.12, 0.129)]


def test_a_cut_that_is_one_frame_or_two_is_found_and_a_first_frame_is_not_a_cut() -> None:
    assert cuts_from_scores(PARTY, 6.75) == [2.05, 4.08]
    assert cuts_from_scores([(0.05, 0.143)], 6.0) == []  # the first frame has nothing before it


def test_two_weak_frames_next_to_each_other_count_when_they_add_up() -> None:
    assert cuts_from_scores([(1.0, 0.15), (1.04, 0.16)], 5.0) == [1.0]  # 0.31 together
    assert cuts_from_scores([(1.0, 0.15), (1.04, 0.12)], 5.0) == []  # 0.27 together: not a cut
    assert cuts_from_scores([(1.0, 0.18), (1.5, 0.18)], 5.0) == []  # too far apart to be a pair


def test_cuts_close_together_are_one_and_the_scenes_own_edges_are_not_cuts() -> None:
    assert cuts_from_scores([(1.0, 0.5), (1.2, 0.5), (1.6, 0.5)], 5.0) == [1.0, 1.6]
    assert cuts_from_scores([(0.1, 0.9), (4.9, 0.9), (2.5, 0.4)], 5.0) == [2.5]
