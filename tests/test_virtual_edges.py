import forsys as fs


def test_join_triangle_of_short_edges():
    # Test for three vertices joined by three short edges
    coordinates = {0: (0, 0), 1: (1, 0), 2: (0, 1), 3: (5, 5)}
    vertices = {vid: fs.vertex.Vertex(vid, x, y) for vid, (x, y) in coordinates.items()}
    edges = {}
    for vid_1, vid_2 in [(0, 1), (1, 2), (2, 0), (0, 3)]:
        edges[len(edges)] = fs.edge.SmallEdge(len(edges), vertices[vid_1], vertices[vid_2])
    cells = {0: fs.cell.Cell(0, [vertices[0], vertices[1], vertices[2]])}

    mapper = {}
    # repeated to test how it works with recursion
    for pair in [[0, 1], [2, 0], [1, 2]]:
        vertices, edges, cells, mapper = fs.virtual_edges.join_two_vertices(pair, vertices, edges, cells, mapper)

    assert len(vertices) == 2
    assert 3 in vertices
    assert len(edges) == 1
    edge = list(edges.values())[0]
    assert edge.v1.id != edge.v2.id
    assert 3 in edge.get_vertices_id()
