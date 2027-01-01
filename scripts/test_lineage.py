import numpy as np
from lineage import Node, match, partition, trace

# A0 <- A1, B, D. B <- B2, C. C must be attributed to B.
nodes = {
    10: Node(99, 1, 11, -1, -1, 4),
    11: Node(98, 2, -1, 20, 10, 1),
    20: Node(98, 3, 21, 40, 10, 2),
    21: Node(97, 4, -1, 30, 20, 1),
    30: Node(97, 5, -1, -1, 20, 1),
    40: Node(98, 6, -1, -1, 10, 1),
}
owners = partition(nodes, 10)
assert owners == {10: -1, 11: -1, 20: 20, 21: 20, 30: 20, 40: 40}
assert trace(nodes, owners, 30) == [30, 20, 10]
particle = np.arange(2**60, 2**60 + 5, dtype=np.uint64)
hits = match(particle, [(n, particle[[i]]) for i, n in enumerate([11, 20, 30, 40])])
mass = np.array([50, 20, 10, 15, 5])
assert {
    k: sum(m for m, n in zip(mass, hits) if owners.get(n) == k)
    for k in (-1, 20, 40, None)
} == {-1: 50, 20: 30, 40: 15, None: 5}
assert hits[-1] == -1
assert np.array_equal(
    match(particle, [(20, particle[:3])]), match(particle, [(20, particle[:3][::-1])])
)
try:
    match(particle, [(20, particle[:1]), (40, particle[:1])])
except ValueError:
    pass
else:
    raise AssertionError("duplicate membership accepted")
print("PASS: nested donor, mass budget, uint64, missing, shuffled, duplicate")
