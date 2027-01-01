"""Partition a SubLink tree by the last side branch before the main trunk."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Node:
    snap: int
    sid: int
    first: int
    sibling: int
    descendant: int
    count: int


def load_tree(tree):
    keys = [
        "SubhaloID",
        "SnapNum",
        "SubfindID",
        "FirstProgenitorID",
        "NextProgenitorID",
        "DescendantID",
    ]
    columns = [tree[k][:] for k in keys] + [tree["SubhaloLenType"][:, 4]]
    nodes = {
        int(row[0]): Node(*map(int, row[1:])) for row in zip(*columns, strict=True)
    }
    assert (
        len(nodes) == len(columns[0]) == len({(n.snap, n.sid) for n in nodes.values()})
    )
    return nodes


def partition(nodes, root):
    owners = {}

    def assign(current, donor):
        if current in owners:
            raise ValueError("duplicate or cyclic ancestor")
        owners[current] = donor
        child = nodes[current].first
        while child != -1:
            link = nodes[child]
            assert link.descendant == current and link.snap < nodes[current].snap
            branch = donor
            if donor == -1 and child != nodes[current].first:
                branch = child
            assign(child, branch)
            child = link.sibling

    assign(root, -1)
    assert owners.keys() == nodes.keys()
    return owners


def trace(nodes, owners, node):
    """Independent forward check via DescendantID."""
    chain = [node]
    while owners[chain[-1]] != -1:
        chain.append(nodes[chain[-1]].descendant)
    if len(chain) > 1:
        assert chain[-2] == owners[node]
    return chain


def match(target, lists):
    """Assign a node ID only on an exact ID match within the target snapshot."""
    result = np.full(len(target), -1, dtype=np.int64)
    for node, ids in lists:
        assert ids.dtype == target.dtype == np.uint64
        assert len(np.unique(ids)) == len(ids)
        hit = np.isin(target, ids, kind="sort")
        if (result[hit] != -1).any():
            raise ValueError("particle assigned twice")
        result[hit] = node
    return result
