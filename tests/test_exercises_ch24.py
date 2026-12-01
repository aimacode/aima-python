"""Tests for the exercises of chapter 24 (Perception)."""
import math


def test_ch24_ex5():
    # 24-Perception/ex_5
    pixel, f, b = 0.1 / 512, 0.16, 1.0  # meters
    disparity_pixels = lambda Z: f * b / Z / pixel
    depth = lambda d_pixels: f * b / (d_pixels * pixel)
    assert round(disparity_pixels(16), 1) == 51.2  # as in the community answer
    assert round(16 ** 2 * pixel / (f * b), 2) == 0.31  # as in the community answer
    assert round(depth(51.2 - 1), 2) == 16.32  # as in the community answer
    assert round(depth(1), 1) == 819.2  # as in the community answer


def test_ch24_ex8():
    # 24-Perception/ex_8: positions measured on the top view of the figure (bottle-stereo.svg)
    cameras = {'X': (50.8, 895.6), 'Y': (50.8, 520.8)}
    points = {'A': (1024.8, 862.2), 'B': (945.5, 704.5), 'C': (1026.9, 539.6),
              'D': (2356.9, 1020.8), 'E': (2356.9, 367.3)}
    center, radius = (1149.5, 699.8), 204

    def u(camera, point):  # image coordinate with f = 1, positive toward the top of the figure
        (cx, cy), (x, y) = cameras[camera], point
        return (y - cy) / (x - cx)

    def bottle_interval(camera):
        cx, cy = cameras[camera]
        d = math.hypot(center[0] - cx, center[1] - cy)
        a, h = math.atan2(center[1] - cy, center[0] - cx), math.asin(radius / d)
        return math.tan(a - h), math.tan(a + h)

    def hidden(camera, name):
        lo, hi = bottle_interval(camera)
        return name in 'DE' and lo < u(camera, points[name]) < hi

    assert [name for name in points if hidden('X', name)] == ['E']  # as in the community answer
    assert [name for name in points if hidden('Y', name)] == ['D']  # as in the community answer
    assert [round(u('X', points[n]), 2) for n in 'DABC'] == [0.05, -0.03, -0.21, -0.36]  # as in the community answer
    assert [round(u('Y', points[n]), 2) for n in 'ABCE'] == [0.35, 0.21, 0.02, -0.07]  # as in the community answer
    disparity = {n: u('Y', points[n]) - u('X', points[n]) for n in 'ABC'}
    assert round(disparity['A'], 3) == 0.385 and round(disparity['C'], 3) == 0.384  # as in the community answer
    assert round(disparity['B'], 2) == 0.42 and max(disparity, key=disparity.get) == 'B'  # as in the community answer
    assert round(disparity['B'] / disparity['A'] - 1, 2) == 0.09  # as in the community answer: 9% farther
    baseline = cameras['X'][1] - cameras['Y'][1]
    assert round(baseline / (center[0] - cameras['X'][0]), 2) == 0.34  # as in the community answer
