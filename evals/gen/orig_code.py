# python3 orig_code.py evals/coding/original.jsonl
import json, sys
T = []
def task(id, entry, prompt, sol, test):
    T.append({"id": "zn/" + id, "prompt": prompt.lstrip("\n"), "entry": entry, "test": test.lstrip("\n"), "solution": sol.lstrip("\n")})

task("rle", "rle_decode", '''
def rle_decode(s: str) -> str:
    """Decode a run-length string where each run is a count (one or more digits)
    followed by one character. rle_decode("3a2b1c") == "aaabbc"; rle_decode("12x") == "x" * 12.
    """
''', '''    out, n = [], ""
    for ch in s:
        if ch.isdigit():
            n += ch
        else:
            out.append(ch * int(n))
            n = ""
    return "".join(out)
''', '''
def check(f):
    assert f("3a2b1c") == "aaabbc"
    assert f("12x") == "x" * 12
    assert f("") == ""
    assert f("1a1b1a") == "aba"
    assert f("10 2!") == " " * 10 + "!!"
''')

task("intervals", "merge_intervals", '''
def merge_intervals(xs: list) -> list:
    """Merge overlapping or touching closed intervals given as [start, end] pairs in any order.
    Return them sorted by start. merge_intervals([[5,6],[1,3],[2,4]]) == [[1,4],[5,6]];
    [[1,2],[2,3]] merges to [[1,3]].
    """
''', '''    out = []
    for a, b in sorted(xs):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
''', '''
def check(f):
    assert f([[5,6],[1,3],[2,4]]) == [[1,4],[5,6]]
    assert f([[1,2],[2,3]]) == [[1,3]]
    assert f([]) == []
    assert f([[1,10],[2,3],[4,5]]) == [[1,10]]
    assert f([[3,3],[1,1]]) == [[1,1],[3,3]]
''')

task("roman", "to_roman", '''
def to_roman(n: int) -> str:
    """Convert 1 <= n <= 3999 to an uppercase Roman numeral using subtractive notation.
    to_roman(1994) == "MCMXCIV".
    """
''', '''    vals = [(1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out
''', '''
def check(f):
    assert f(1994) == "MCMXCIV"
    assert f(4) == "IV"
    assert f(3999) == "MMMCMXCIX"
    assert f(58) == "LVIII"
    assert f(1) == "I"
''')

task("brackets", "balanced", '''
def balanced(s: str) -> bool:
    """True if every (), [] and {} in s is properly nested and closed; other characters
    are ignored. balanced("a(b[c]{d})") is True, balanced("(]") is False.
    """
''', '''    pairs = {")": "(", "]": "[", "}": "{"}
    st = []
    for c in s:
        if c in "([{":
            st.append(c)
        elif c in pairs:
            if not st or st.pop() != pairs[c]:
                return False
    return not st
''', '''
def check(f):
    assert f("a(b[c]{d})") is True
    assert f("(]") is False
    assert f("") is True
    assert f("((") is False
    assert f("}{") is False
    assert f("x[y(z)]w{}") is True
''')

task("wordfreq", "top_words", '''
def top_words(text: str, k: int) -> list:
    """The k most frequent words in text, lowercased; words are maximal runs of ASCII letters.
    Ties break alphabetically. top_words("b a B c a b", 2) == ["b", "a"].
    """
''', '''    import re
    from collections import Counter
    c = Counter(w.lower() for w in re.findall(r"[A-Za-z]+", text))
    return [w for w, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:k]]
''', '''
def check(f):
    assert f("b a B c a b", 2) == ["b", "a"]
    assert f("It's it, IT; its!", 1) == ["it"]
    assert f("", 3) == []
    assert f("x y z", 2) == ["x", "y"]
    assert f("dog cat dog cat bird", 3) == ["cat", "dog", "bird"]
''')

task("spiral", "spiral", '''
def spiral(m: list) -> list:
    """Elements of a rectangular matrix (list of rows) in clockwise spiral order from the
    top-left. spiral([[1,2,3],[4,5,6]]) == [1,2,3,6,5,4].
    """
''', '''    out = []
    m = [list(r) for r in m]
    while m:
        out += m.pop(0)
        m = [list(r) for r in zip(*m)][::-1]
    return out
''', '''
def check(f):
    assert f([[1,2,3],[4,5,6]]) == [1,2,3,6,5,4]
    assert f([[1,2],[3,4]]) == [1,2,4,3]
    assert f([]) == []
    assert f([[1],[2],[3]]) == [1,2,3]
    assert f([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]
''')

task("lru", "LRU", '''
class LRU:
    """A least-recently-used cache with a fixed capacity >= 1.
    get(key) returns the value or -1 and marks the key used; put(key, value) inserts or
    updates and marks it used, evicting the least recently used key when over capacity.
    """
''', '''    def __init__(self, capacity):
        from collections import OrderedDict
        self.c, self.d = capacity, OrderedDict()

    def get(self, key):
        if key not in self.d:
            return -1
        self.d.move_to_end(key)
        return self.d[key]

    def put(self, key, value):
        self.d[key] = value
        self.d.move_to_end(key)
        if len(self.d) > self.c:
            self.d.popitem(last=False)
''', '''
def check(C):
    c = C(2)
    c.put(1, 1); c.put(2, 2)
    assert c.get(1) == 1
    c.put(3, 3)
    assert c.get(2) == -1
    c.put(4, 4)
    assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
    d = C(1)
    d.put(1, 5); d.put(1, 6)
    assert d.get(1) == 6
''')

task("toposort", "topo_order", '''
def topo_order(deps: dict) -> list:
    """deps maps each task to the list of tasks it depends on (all names are strings; a
    dependency may not appear as a key). Return every task in an order where each comes
    after its dependencies, choosing the alphabetically smallest ready task at each step.
    Raise ValueError if there is a cycle.
    """
''', '''    import heapq
    nodes = set(deps)
    for v in deps.values():
        nodes |= set(v)
    indeg = {n: 0 for n in nodes}
    users = {n: [] for n in nodes}
    for n, ds in deps.items():
        for d in set(ds):
            indeg[n] += 1
            users[d].append(n)
    h = [n for n in nodes if indeg[n] == 0]
    heapq.heapify(h)
    out = []
    while h:
        n = heapq.heappop(h)
        out.append(n)
        for u in users[n]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(h, u)
    if len(out) != len(nodes):
        raise ValueError("cycle")
    return out
''', '''
def check(f):
    assert f({"b": ["a"], "c": ["a", "b"]}) == ["a", "b", "c"]
    assert f({"x": [], "a": []}) == ["a", "x"]
    assert f({"d": ["c"], "b": [], "c": ["b"], "a": ["d"]}) == ["b", "c", "d", "a"]
    try:
        f({"a": ["b"], "b": ["a"]})
        assert False
    except ValueError:
        pass
''')

task("csv", "parse_csv_line", '''
def parse_csv_line(line: str) -> list:
    """Split one CSV line on commas. A field may be wrapped in double quotes, in which case
    it may contain commas, and a doubled quote "" inside it stands for one quote.
    parse_csv_line('a,"b,c",x') == ["a", "b,c", "x"].
    """
''', '''    out, cur, q, i = [], "", False, 0
    while i < len(line):
        ch = line[i]
        if q:
            if ch == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    cur += '"'
                    i += 1
                else:
                    q = False
            else:
                cur += ch
        elif ch == '"':
            q = True
        elif ch == ",":
            out.append(cur)
            cur = ""
        else:
            cur += ch
        i += 1
    out.append(cur)
    return out
''', '''
def check(f):
    assert f('a,"b,c",""""') == ["a", "b,c", '"']
    assert f("") == [""]
    assert f("x,,y") == ["x", "", "y"]
    assert f('"he said ""hi""",2') == ['he said "hi"', "2"]
    assert f("1,2,3") == ["1", "2", "3"]
''')

task("kth", "kth_smallest_pair_sum", '''
def kth_smallest_pair_sum(a: list, b: list, k: int) -> int:
    """a and b are sorted lists of integers. Among all len(a)*len(b) sums a[i] + b[j],
    return the k-th smallest (1-based, counting duplicates).
    kth_smallest_pair_sum([1,7], [2,4], 3) == 9.
    """
''', '''    import heapq
    h = [(a[0] + b[j], 0, j) for j in range(len(b))]
    heapq.heapify(h)
    for _ in range(k - 1):
        s, i, j = heapq.heappop(h)
        if i + 1 < len(a):
            heapq.heappush(h, (a[i + 1] + b[j], i + 1, j))
    return h[0][0]
''', '''
def check(f):
    assert f([1,7], [2,4], 3) == 9
    assert f([1,1,2], [1,2,3], 2) == 2
    assert f([0], [5], 1) == 5
    import random
    r = random.Random(7)
    for _ in range(50):
        a = sorted(r.randint(-20, 20) for _ in range(r.randint(1, 8)))
        b = sorted(r.randint(-20, 20) for _ in range(r.randint(1, 8)))
        s = sorted(x + y for x in a for y in b)
        k = r.randint(1, len(s))
        assert f(a, b, k) == s[k - 1]
''')

task("editdist", "edit_distance", '''
def edit_distance(a: str, b: str) -> int:
    """The Levenshtein distance: the fewest single-character insertions, deletions and
    substitutions turning a into b. edit_distance("kitten", "sitting") == 3.
    """
''', '''    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
''', '''
def check(f):
    assert f("kitten", "sitting") == 3
    assert f("", "abc") == 3
    assert f("abc", "abc") == 0
    assert f("flaw", "lawn") == 2
    assert f("intention", "execution") == 5
''')

task("islands", "count_islands", '''
def count_islands(grid: list) -> int:
    """grid is a list of equal-length strings of '#' (land) and '.' (water). Count the
    groups of land cells connected horizontally or vertically (not diagonally).
    """
''', '''    seen = set()
    n = 0
    for r in range(len(grid)):
        for c in range(len(grid[0]) if grid else 0):
            if grid[r][c] != "#" or (r, c) in seen:
                continue
            n += 1
            st = [(r, c)]
            seen.add((r, c))
            while st:
                y, x = st.pop()
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < len(grid) and 0 <= nx < len(grid[0]) and grid[ny][nx] == "#" and (ny, nx) not in seen:
                        seen.add((ny, nx))
                        st.append((ny, nx))
    return n
''', '''
def check(f):
    assert f(["#.#", ".#.", "#.#"]) == 5
    assert f(["##.", "#..", "..#"]) == 2
    assert f([]) == 0
    assert f(["...."]) == 0
    assert f(["####", "#..#", "####"]) == 1
''')

task("semver", "semver_max", '''
def semver_max(versions: list) -> str:
    """The highest of a non-empty list of version strings "MAJOR.MINOR.PATCH" or
    "MAJOR.MINOR.PATCH-PRE", compared numerically; a pre-release ranks below the same
    version without one, and pre-release tags compare as plain strings.
    semver_max(["1.10.0", "1.9.9", "1.10.0-rc1"]) == "1.10.0".
    """
''', '''    def key(v):
        core, _, pre = v.partition("-")
        return tuple(int(x) for x in core.split(".")) + ((1, "") if not pre else (0, pre),)
    return max(versions, key=key)
''', '''
def check(f):
    assert f(["1.10.0", "1.9.9", "1.10.0-rc1"]) == "1.10.0"
    assert f(["0.1.0"]) == "0.1.0"
    assert f(["2.0.0-beta", "2.0.0-alpha", "1.99.99"]) == "2.0.0-beta"
    assert f(["1.2.3", "1.2.10"]) == "1.2.10"
''')

with open(sys.argv[1], "w") as f:
    for t in T: f.write(json.dumps(t, separators=(",", ":")) + "\n")
print(len(T))
