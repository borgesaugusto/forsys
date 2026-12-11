import pytest
import os

import forsys as fs


@pytest.fixture
def cells_3_orient1():
    filename = os.path.join("tests", "data", "skeleton", "3_no_cells.npy")
    skeleton = fs.skeleton.Skeleton(filename,
                                    minimum_distance=10)
    vertices, edges, cells = skeleton.create_lattice()
    frame = fs.frames.Frame(0,
                            vertices,
                            edges,
                            cells)
    yield frame


@pytest.fixture
def triangle_holes():
    filename = os.path.join("tests", "data", "skeleton", "triangle_holes.npy")
    skeleton = fs.skeleton.Skeleton(filename,
                                    minimum_distance=10)
    vertices, edges, cells = skeleton.create_lattice()
    frame = fs.frames.Frame(0,
                            vertices,
                            edges,
                            cells)
    yield frame


def test_3_orient1(cells_3_orient1):
    all_edges = {tuple(sorted(e.get_vertices_id())): e.id
                 for e in cells_3_orient1.edges.values()}
    assert len(cells_3_orient1.vertices[368].ownCells) == 2
    assert len(cells_3_orient1.vertices[368].ownEdges) == 3

    assert tuple(sorted([350, 1764])) not in all_edges
    assert tuple(sorted([1909, 2131])) not in all_edges
    assert tuple(sorted([2071, 1209])) not in all_edges


def test_triangle_holes(triangle_holes):
    assert len(triangle_holes.vertices[1541].ownEdges) == 2
    assert len(triangle_holes.vertices[766].ownEdges) == 3

    assert len(triangle_holes.vertices[2243].ownEdges) == 3
    assert len(triangle_holes.vertices[2243].ownCells) == 3


def test_wrong_format():
    filename = os.path.join("tests", "data", "skeleton", "wrong_format.format")
    with pytest.raises(ValueError):
        fs.skeleton.Skeleton(filename,
                             minimum_distance=0)


def test_triangles_in_the_middle():
    # test post refactor of the triangle detection.
    # two small triangles: in each, one big edge joins its two ends directly and
    # another passes through a single middle vertex, which must be removed
    coordinates = {0: (0, 0), 1: (2, 0), 2: (1, 1), 3: (10, 0), 4: (12, 0), 5: (11, 1)}
    vertices = {vid: fs.vertex.Vertex(vid, x, y) for vid, (x, y) in coordinates.items()}
    edges = {}
    for vid_1, vid_2 in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]:
        edges[len(edges)] = fs.edge.SmallEdge(len(edges), vertices[vid_1], vertices[vid_2])
    cells = {0: fs.cell.Cell(0, [vertices[0], vertices[1], vertices[2]]),
             1: fs.cell.Cell(1, [vertices[3], vertices[4], vertices[5]])}

    # Create the skeleton directly from the values...
    skeleton = fs.skeleton.Skeleton.__new__(fs.skeleton.Skeleton)
    skeleton.vertices, skeleton.edges, skeleton.cells = vertices, edges, cells
    skeleton.all_big_edges = [[0, 1], [1, 2, 0], [3, 4], [4, 5, 3]]
    skeleton.triangles_in_the_middle()

    assert set(skeleton.vertices) == {0, 1, 3, 4}
    assert {tuple(edge.get_vertices_id()) for edge in skeleton.edges.values()} == {(0, 1), (3, 4)}
