import pytest

from board_sim import Board, fps_level, frame_at, joules_per_image, load_boards


def test_fps_level_uses_the_jury_grid_per_category():
    assert fps_level("sbc_phone", 12) == 1
    assert fps_level("sbc_phone", 7) == 2
    assert fps_level("sbc_phone", 3) == 3
    assert fps_level("sbc_phone", 1) == 4
    assert fps_level("embedded_gpu", 30) == 1
    assert fps_level("embedded_gpu", 20) == 2
    assert fps_level("microcontroller", 0.18) == 4
    assert fps_level("microcontroller", 5) == 1


def test_frame_at_shows_the_feed_frame_grabbed_when_the_board_last_started():
    # shared drone feed at 1 frame/s; a board grabs the newest feed frame each time it starts an inference
    assert [frame_at(t, fps=2, feed_fps=1, n_frames=100) for t in (0, 0.49, 1.2, 1.6)] == [0, 0, 1, 1]
    assert frame_at(1.2, fps=30, feed_fps=1, n_frames=100) == 1      # fast board keeps up
    assert frame_at(10, fps=0.18, feed_fps=1, n_frames=100) == 5     # ESP32: 5.6 s per frame, lags behind
    assert frame_at(1000, fps=30, feed_fps=1, n_frames=10) == 9      # holds the last feed frame


def test_joules_per_image_is_watts_over_fps():
    assert joules_per_image(watts=6.0, fps=15.0) == pytest.approx(0.4)


def test_load_boards_gives_four_boards_with_a_source():
    boards = load_boards()
    assert len(boards) == 4
    assert {b.category for b in boards} == {"embedded_gpu", "sbc_phone", "microcontroller"}
    assert all(isinstance(b, Board) and b.fps > 0 and b.source for b in boards)
    assert all(b.status in ("estimated", "measured") for b in boards)
