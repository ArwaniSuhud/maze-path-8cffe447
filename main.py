"""Fastest maze shortest-path solver (Python 3.13, standard library only).

Reads every maze in the single input file and writes one answer per maze:
the number of moves in a shortest S-to-E path, or -1 when there is none.

Algorithm
---------
Each maze is padded with a wall row above and below and kept at its natural
stride (row width + 1, the extra column being the newline), so the four
neighbours of a cell are simply p-1, p+1, p-stride and p+stride with no
bounds checks and no wrap-around: stepping off a row lands on a newline or
on padding, both of which are treated as walls.

The search starts as a bidirectional breadth-first search, always expanding
the smaller frontier one level at a time.  That alone is close to optimal
for corridor-like mazes (perfect mazes, serpentines), where the frontier
stays narrow.

Once about 5000 cells have been visited, the shape of the search decides
the rest.  If the frontier has grown wide (many visited cells per level),
the maze is open enough that a heuristic search wins big, so the solver
switches to A* with the Manhattan heuristic.  The A* is seeded with the
start-side frontier (every seed already has its exact BFS distance) and
aims at the exit-side frontier (every such cell is exactly db moves from
the exit, and any path into the exit region must cross that frontier, so
reaching one gives an exact candidate answer).  A* uses Dial's bucket
queue: f = g + h only ever grows by 0 or 2 per step, so buckets indexed
by f give O(1) pushes and pops without a heap.

A wide frontier can also mean a wall barrier between S and E, where A*
would flood one side.  So A* runs under an expansion budget (tighter when
walls are sparse, where a healthy A* finishes quickly); if it runs out,
the bidirectional BFS simply resumes from where it left off, on the
untouched grid.  Either way the answer is exact.

A maze with no walls at all is answered directly with the Manhattan
distance.
"""

import os

# Cell marks in the working grid.  Open cells keep their '.' (46); walls
# '#', newlines and padding are never stepped on.
FROM_START = 1
FROM_EXIT = 2
GOAL_FRONTIER = 3
A_STAR_SEEN = 4
OPEN = 46


def a_star(grid, stride, target, frontier, goal_frontier, da, db, block):
    """A* from the start frontier to the exit frontier.

    Returns the exact shortest distance, or None if the expansion budget
    runs out (the caller then resumes the bidirectional BFS).
    """
    g = list(grid)  # work on a copy so BFS can resume on the original
    for p in goal_frontier:
        g[p] = GOAL_FRONTIER
    er, ec = divmod(target, stride)
    dist = [-1] * len(g)

    # Seed the buckets with the start frontier; all seeds share the exact
    # BFS distance da, and every f in this search has the same parity, so
    # bucket index f//2 + offset advances by one per f step of two.
    seeds = []
    cur = None
    for p in frontier:
        dist[p] = da
        r, c = divmod(p, stride)
        f = da + abs(er - r) + abs(ec - c)
        seeds.append((f, p))
        if cur is None or f < cur:
            cur = f
    offset = -(cur // 2)
    buckets = [None] * 8192
    for f, p in seeds:
        idx = f // 2 + offset
        if idx >= len(buckets):
            buckets.extend([None] * (idx - len(buckets) + 1))
        bucket = buckets[idx]
        if bucket is None:
            buckets[idx] = [p]
        else:
            bucket.append(p)
    left = len(seeds)

    # Expansion budget: a barrier maze makes A* flood one side, which the
    # BFS handles far more cheaply per cell.  Sparse mazes should finish
    # A* in few expansions, so their budget is tightest.
    walls = block.count(35)
    cells = len(block) - block.count(10)
    if walls * 20 < cells:  # under 5% walls
        budget = 5000
    elif walls * 20 < 3 * cells:  # under 15% walls
        budget = max(6000, (cells - walls) // 12)
    else:
        budget = max(6000, (cells - walls) // 6)

    best = None
    bi = 0
    while left:
        if best is not None and cur >= best:
            return best
        bucket = buckets[bi] if bi < len(buckets) else None
        if not bucket:
            bi += 1
            cur += 2
            continue
        pop = bucket.pop
        while bucket:
            p = pop()
            left -= 1
            r, c = divmod(p, stride)
            h = abs(er - r) + abs(ec - c)
            d = cur - h
            if dist[p] != d:
                continue  # stale entry, a shorter route was found later
            budget -= 1
            if budget < 0:
                return None
            nd = d + 1
            # Four neighbours, unrolled: this is the hot loop.
            n = p - 1
            ch = g[n]
            if ch == OPEN or (ch == A_STAR_SEEN and nd < dist[n]):
                g[n] = A_STAR_SEEN
                dist[n] = nd
                hh = h + (1 if c <= ec else -1)
                idx = (nd + hh) // 2 + offset
                if idx >= len(buckets):
                    buckets.extend([None] * (idx - len(buckets) + 1))
                b = buckets[idx]
                if b is None:
                    buckets[idx] = [n]
                else:
                    b.append(n)
                left += 1
            elif ch == GOAL_FRONTIER:
                cand = nd + db
                if cand <= cur:
                    return cand
                if best is None or cand < best:
                    best = cand
            n = p + 1
            ch = g[n]
            if ch == OPEN or (ch == A_STAR_SEEN and nd < dist[n]):
                g[n] = A_STAR_SEEN
                dist[n] = nd
                hh = h + (1 if c >= ec else -1)
                idx = (nd + hh) // 2 + offset
                if idx >= len(buckets):
                    buckets.extend([None] * (idx - len(buckets) + 1))
                b = buckets[idx]
                if b is None:
                    buckets[idx] = [n]
                else:
                    b.append(n)
                left += 1
            elif ch == GOAL_FRONTIER:
                cand = nd + db
                if cand <= cur:
                    return cand
                if best is None or cand < best:
                    best = cand
            n = p - stride
            ch = g[n]
            if ch == OPEN or (ch == A_STAR_SEEN and nd < dist[n]):
                g[n] = A_STAR_SEEN
                dist[n] = nd
                hh = h + (1 if r <= er else -1)
                idx = (nd + hh) // 2 + offset
                if idx >= len(buckets):
                    buckets.extend([None] * (idx - len(buckets) + 1))
                b = buckets[idx]
                if b is None:
                    buckets[idx] = [n]
                else:
                    b.append(n)
                left += 1
            elif ch == GOAL_FRONTIER:
                cand = nd + db
                if cand <= cur:
                    return cand
                if best is None or cand < best:
                    best = cand
            n = p + stride
            ch = g[n]
            if ch == OPEN or (ch == A_STAR_SEEN and nd < dist[n]):
                g[n] = A_STAR_SEEN
                dist[n] = nd
                hh = h + (1 if r >= er else -1)
                idx = (nd + hh) // 2 + offset
                if idx >= len(buckets):
                    buckets.extend([None] * (idx - len(buckets) + 1))
                b = buckets[idx]
                if b is None:
                    buckets[idx] = [n]
                else:
                    b.append(n)
                left += 1
            elif ch == GOAL_FRONTIER:
                cand = nd + db
                if cand <= cur:
                    return cand
                if best is None or cand < best:
                    best = cand
        bi += 1
        cur += 2
    return best if best is not None else -1


def solve(block):
    """Shortest S-to-E distance for one maze given as raw bytes."""
    stride = block.find(b"\n") + 1
    if stride == 0:  # single row without a trailing newline
        stride = len(block) + 1
    start = block.find(83) + stride  # 'S', shifted by the padding row
    target = block.find(69) + stride  # 'E'
    if b"#" not in block:
        sr, sc = divmod(start, stride)
        er, ec = divmod(target, stride)
        return abs(er - sr) + abs(ec - sc)

    # A list of small ints indexes faster than a bytearray in the BFS loop.
    grid = list(b"#" * stride + block + b"\n" + b"#" * stride)
    grid[start] = FROM_START
    grid[target] = FROM_EXIT
    fa = [start]
    fb = [target]
    da = db = 0
    visited = 2
    decided = False
    while fa and fb:
        if not decided and visited >= 5000:
            decided = True
            # Wide frontier = open maze: hand over to A*.  Narrow frontier
            # = corridors: the BFS below is already the right tool.
            if visited >= 24 * (da + db) and min(len(fa), len(fb)) >= 40:
                answer = a_star(grid, stride, target, fa, fb, da, db, block)
                if answer is not None:
                    return answer
                # Budget ran out (likely a barrier): resume BFS as-is.
        if len(fa) <= len(fb):
            da += 1
            nxt = []
            append = nxt.append
            for p in fa:
                n = p - 1
                ch = grid[n]
                if ch == OPEN:
                    grid[n] = FROM_START
                    append(n)
                elif ch == FROM_EXIT:
                    return da + db
                n = p + 1
                ch = grid[n]
                if ch == OPEN:
                    grid[n] = FROM_START
                    append(n)
                elif ch == FROM_EXIT:
                    return da + db
                n = p - stride
                ch = grid[n]
                if ch == OPEN:
                    grid[n] = FROM_START
                    append(n)
                elif ch == FROM_EXIT:
                    return da + db
                n = p + stride
                ch = grid[n]
                if ch == OPEN:
                    grid[n] = FROM_START
                    append(n)
                elif ch == FROM_EXIT:
                    return da + db
            if not decided:
                visited += len(nxt)
            fa = nxt
        else:
            db += 1
            nxt = []
            append = nxt.append
            for p in fb:
                n = p - 1
                ch = grid[n]
                if ch == OPEN:
                    grid[n] = FROM_EXIT
                    append(n)
                elif ch == FROM_START:
                    return da + db
                n = p + 1
                ch = grid[n]
                if ch == OPEN:
                    grid[n] = FROM_EXIT
                    append(n)
                elif ch == FROM_START:
                    return da + db
                n = p - stride
                ch = grid[n]
                if ch == OPEN:
                    grid[n] = FROM_EXIT
                    append(n)
                elif ch == FROM_START:
                    return da + db
                n = p + stride
                ch = grid[n]
                if ch == OPEN:
                    grid[n] = FROM_EXIT
                    append(n)
                elif ch == FROM_START:
                    return da + db
            if not decided:
                visited += len(nxt)
            fb = nxt
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(n for n in os.listdir(in_dir) if n.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = [solve(block) for block in data.rstrip(b"\n").split(b"\n\n")]
    out_path = os.path.join(out_dir, name[:-2] + "out")
    with open(out_path, "wb") as fh:
        fh.write(("\n".join(map(str, answers)) + "\n").encode())
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
