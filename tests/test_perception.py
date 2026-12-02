import random

import pytest

from aima.perception import *
from PIL import Image
import numpy as np
import os

random.seed("aima-python")


def test_array_normalization():
    assert list(array_normalization([1, 2, 3, 4, 5], 0, 1)) == [0, 0.25, 0.5, 0.75, 1]
    assert list(array_normalization([1, 2, 3, 4, 5], 1, 2)) == [1, 1.25, 1.5, 1.75, 2]


def test_sum_squared_difference():
    image = Image.open(os.path.abspath("./images/broxrevised.png"))
    arr = np.asarray(image)
    arr1 = arr[10:500, :514]
    arr2 = arr[10:500, 514:1028]
    assert sum_squared_difference(arr1, arr1)[1] == 0
    assert sum_squared_difference(arr1, arr1)[0] == (0, 0)
    assert sum_squared_difference(arr1, arr2)[1] > 200000


def test_gen_gray_scale_picture():
    assert list(gen_gray_scale_picture(size=3, level=3)[0]) == [0, 125, 250]
    assert list(gen_gray_scale_picture(size=3, level=3)[1]) == [125, 125, 250]
    assert list(gen_gray_scale_picture(size=3, level=3)[2]) == [250, 250, 250]
    assert list(gen_gray_scale_picture(2, level=2)[0]) == [0, 250]
    assert list(gen_gray_scale_picture(2, level=2)[1]) == [250, 250]


def test_generate_edge_weight():
    assert generate_edge_weight(gray_scale_image, (0, 0), (2, 2)) == 5
    assert generate_edge_weight(gray_scale_image, (1, 0), (0, 1)) == 255


def test_graph_bfs():
    graph = Graph(gray_scale_image)
    assert not graph.bfs((1, 1), (0, 0), [])
    parents = []
    assert graph.bfs((0, 0), (2, 2), parents)
    assert len(parents) == 8


def test_graph_min_cut():
    image = gen_gray_scale_picture(size=3, level=2)
    graph = Graph(image)
    assert len(graph.min_cut((0, 0), (2, 2))) == 4
    image = gen_gray_scale_picture(size=10, level=2)
    graph = Graph(image)
    assert len(graph.min_cut((0, 0), (9, 9))) == 10


def test_gen_discs():
    discs = gen_discs(100, 2)
    assert len(discs) == 2
    assert len(discs[1]) == len(discs[0]) == 8


step_image = np.zeros((8, 8))
step_image[:, 4:] = 100  # a vertical step edge between columns 3 and 4


@pytest.mark.parametrize('detector', [gradient_edge_detector, gaussian_derivative_edge_detector,
                                      laplacian_edge_detector])
def test_edge_detectors(detector):
    edges = detector(step_image)
    assert edges.shape == step_image.shape and edges.min() == 0 and edges.max() == pytest.approx(255)
    # away from the image border the uniform regions give the same response on both
    # sides of the step, and the step stands out from it (column 5, not 6: from column 6
    # the 4 columns of the derivative of gaussian, not flipped, reach the padding)
    for row in edges[2:6]:
        assert row[1] == pytest.approx(row[5])
        assert max(abs(row[3] - row[1]), abs(row[4] - row[1])) > 60
    # a uniform image has no edges at all inside
    flat = detector(np.ones((8, 8)) + np.eye(8)[0])
    assert np.ptp(flat[3:5, 3:5]) == 0


def test_probability_contour_detection():
    discs = gen_discs(4, 1)[0]
    # the boundary is found whichever side is brighter, at the column of the step
    for image in (step_image, 100 - step_image):
        contours = probability_contour_detection(image, discs)
        assert set(np.argwhere(contours == 255)[:, 1]) == {4}
        assert (contours[2:6, 4] == 255).all() and (contours[:, :4] == 0).all()
    assert not probability_contour_detection(np.full((8, 8), 50.0), discs).any()


def test_group_contour_detection():
    # every pixel is assigned to its gray level's cluster, the centers being the levels
    triangle = np.array([[200 if y > x else 10 for y in range(6)] for x in range(6)], dtype=np.uint8)
    assert np.array_equal(group_contour_detection(triangle, 2), triangle)
    levels = gen_gray_scale_picture(6, 3).astype(np.uint8)
    assert np.array_equal(group_contour_detection(levels, 3), levels)


def test_image_to_graph():
    # each pixel is linked to the one below and the one on its right, None past the border
    assert image_to_graph(np.zeros((2, 3))) == {(0, 0): [(1, 0), (0, 1)], (0, 1): [(1, 1), (0, 2)],
                                                (0, 2): [(1, 2), None], (1, 0): [None, (1, 1)],
                                                (1, 1): [None, (1, 2)], (1, 2): [None, None]}


def test_simple_convnet():
    train, val, test = load_MINST(1000, 100, 10)
    model = simple_convnet()
    model.fit(train[0], train[1], validation_data=(val[0], val[1]), epochs=5, verbose=2, batch_size=32)
    scores = model.evaluate(test[0], test[1], verbose=1)
    assert scores[1] > 0.2


def test_ROIPoolingLayer():
    # Create feature map input
    feature_maps_shape = (200, 100, 1)
    feature_map = np.ones(feature_maps_shape, dtype='float32')
    feature_map[200 - 1, 100 - 3, 0] = 50
    roiss = np.asarray([[0.5, 0.2, 0.7, 0.4], [0.0, 0.0, 1.0, 1.0]])
    assert pool_rois(feature_map, roiss, 3, 7)[0].tolist() == [[1, 1, 1, 1, 1, 1, 1],
                                                               [1, 1, 1, 1, 1, 1, 1],
                                                               [1, 1, 1, 1, 1, 1, 1]]
    assert pool_rois(feature_map, roiss, 3, 7)[1].tolist() == [[1, 1, 1, 1, 1, 1, 1],
                                                               [1, 1, 1, 1, 1, 1, 1],
                                                               [1, 1, 1, 1, 1, 1, 50]]


def test_hog():
    # a 16x16 image split by a vertical edge; HOG yields one L2-normalized 2x2 block
    image = np.zeros((16, 16))
    image[:, 8:] = 255.0
    features = hog(image, cell_size=8, bins=9, block_size=2)
    assert features.shape == (2 * 2 * 9,)              # one block of 2x2 cells x 9 bins
    assert np.isfinite(features).all()
    assert abs(np.linalg.norm(features) - 1) < 1e-3   # the single block is L2-normalized


if __name__ == '__main__':
    pytest.main()


# Edge cases

def test_array_normalization_of_constant_array():
    assert list(array_normalization([3, 3, 3], 0, 255)) == [0, 0, 0]


def test_edge_detectors_on_uniform_image():
    image = np.full((6, 6), 7.0)
    for detector in (gradient_edge_detector, laplacian_edge_detector):
        edges = detector(image)
        assert not np.isnan(edges).any()
        # away from the zero-padded border a uniform image has no edge at all; the
        # border responses are positive, so no edge is the bottom of the range, 0
        assert np.all(edges[2:-2, 2:-2] == 0) and edges.max() == 255
    # the derivative of gaussian responds negatively at some border, so its zero
    # response is normalized above 0: the interior is constant, and below a real edge
    edges = gaussian_derivative_edge_detector(np.full((8, 8), 7.0))
    assert len(set(edges[3:-3, 3:-3].ravel())) == 1
    step = np.full((8, 8), 7.0)
    step[:, 4:] = 0
    assert gaussian_derivative_edge_detector(step)[3:-3, 3:5].max() > edges[3, 3]


def test_sum_squared_difference_of_identical_frames():
    frame = np.zeros((5, 5))
    frame[2, 2] = 1
    # every multiple of 5 ties with the zero displacement (np.roll wraps): the smallest is kept
    assert sum_squared_difference(frame, frame) == ((0, 0), 0)


def test_hog_on_image_of_a_single_cell():
    image = np.tile(np.arange(8.0), (8, 1))
    features = hog(image, cell_size=8, bins=9, block_size=2)
    # no full block fits: the single cell histogram is returned
    assert features.shape == (9,) and features.sum() > 0


def test_pool_roi_whole_map_to_one_value():
    feature_map = np.arange(16).reshape(4, 4, 1)
    assert pool_roi(feature_map, [0, 0, 1, 1], 1, 1).tolist() == [[15]]


def test_edge_detectors_on_a_single_pixel():
    for detector in (gradient_edge_detector, laplacian_edge_detector, gaussian_derivative_edge_detector):
        assert detector(np.array([[5.0]])).tolist() == [[0.0]]


def test_optical_flow_of_blank_frames():
    # no pattern to follow: no displacement and no difference
    assert sum_squared_difference(np.zeros((4, 4)), np.zeros((4, 4))) == ((0, 0), 0)


def test_optical_flow_without_shifts():
    # with max_shift = 0 the only candidate is (0, 0), even when the frame has moved
    frame = np.arange(36).reshape(6, 6)
    assert sum_squared_difference(frame, frame, max_shift=0) == ((0, 0), 0)
    moved = np.roll(frame, 1, axis=0)
    assert sum_squared_difference(frame, moved, max_shift=0) == ((0, 0), np.sum((frame - moved) ** 2))
    assert sum_squared_difference(frame, moved, max_shift=1) == ((-1, 0), 0)


def test_segmentation_of_a_single_pixel_and_of_a_constant_image():
    assert image_to_graph(np.zeros((1, 1))) == {(0, 0): [None, None]}
    assert group_contour_detection(np.array([[7]], dtype=np.uint8), cluster_num=1).tolist() == [[7]]
    # one cluster for a constant image: the image itself
    assert np.all(group_contour_detection(np.full((4, 4), 100, dtype=np.uint8), cluster_num=1) == 100)


def test_roi_pooling_without_regions():
    assert pool_rois(np.arange(16).reshape(4, 4, 1), [], 1, 1) == []


def test_hog_of_a_constant_image():
    # no gradient anywhere: every histogram, and so every feature, is 0
    features = hog(np.full((16, 16), 9.0), cell_size=8, bins=9, block_size=2)
    assert features.shape == (36,) and not features.any()

