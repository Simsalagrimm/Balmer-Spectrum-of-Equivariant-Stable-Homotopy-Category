#!/usr/bin/env python3
"""
Subgroup lattice of a finite group with concretely named subgroups:
Hasse diagram, conjugacy classes, normal subgroups, isomorphism types, generators and a
presentation <generators | relations> for every conjugacy class of subgroups.
Interactive HTML output: pick two subgroups and compare their p-perfect normal subgroups
O^p(H) (are they conjugate in G?).
Spec A(G) of the Burnside ring (Dress): static picture <out>_spec.png and an interactive view
<out>_spec.html (draggable points, pan/zoom, more primes appear when zooming out), and a
combined view <out>_combined.html (lattice + Spec A(G); pick two subgroups to see where the
conjugacy of their p-perfect normal subgroups shows up in Spec A(G)).

INPUT (one of three ways)
  1. Presentation  <generators | relations>   -> Todd-Coxeter construction
       python subgroup_lattice.py --pres "a,b | a^4, b^2, (ab)^2"
       python subgroup_lattice.py --pres "<i,j | i^4, i^2=j^2, j^-1 i j = i^-1>"
  2. Well-known groups by name (also direct products with x)
       python subgroup_lattice.py D4        # dihedral group of order 8
       python subgroup_lattice.py Z2xZ4
       python subgroup_lattice.py S4
       python subgroup_lattice.py --list    # all names
  3. Permutation generators (0-indexed input, output 0-indexed as well)
       python subgroup_lattice.py --gens "(0 1 2),(0 1)"

PRESENTATION SYNTAX
  * generators: single letters, separated by commas/spaces
  * relations: separated by comma or ;   "u=v" means u*v^-1 = 1
  * inverses: x^-1  or the capital letter X (if X is not itself a generator)
  * powers x^n, parentheses (ab)^2, commutator [a,b] = a^-1 b^-1 a b

DIAGRAM
  Node: [class index] isomorphism type and <generators> of the subgroup.
  Colour = conjugacy class, square thick border = normal subgroup.
  Below the lattice a legend lists one presentation per class; the generators x,y,.. of
  the legend correspond to the generators shown in the nodes, in exactly this order
  (every subgroup of the class satisfies these relations).
"""
import argparse
import re
import sys
from collections import defaultdict
from itertools import combinations, product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
#  Permutationen: p als Tupel, p[i] = Bild von i;  compose(p,q) = p nach q
# =====================================================================

def compose(p, q):
    return tuple(p[i] for i in q)

def inverse(p):
    inv = [0] * len(p)
    for i, x in enumerate(p):
        inv[x] = i
    return tuple(inv)

def from_cycles(cycles, n):
    p = list(range(n))
    for c in cycles:
        for a, b in zip(c, c[1:] + c[:1]):
            p[a] = b
    return tuple(p)

def closure(gens, n):
    e = tuple(range(n))
    elems, frontier, gens = {e}, [e], list(gens)
    while frontier:
        new = []
        for x in frontier:
            for g in gens:
                y = compose(g, x)
                if y not in elems:
                    elems.add(y)
                    new.append(y)
        frontier = new
    return frozenset(elems)

def element_order(g, ident):
    o, x = 1, g
    while x != ident:
        x = compose(x, g)
        o += 1
    return o

def letter_perms(gens):
    """Buchstabe 2i -> g_i, 2i+1 -> g_i^-1."""
    out = []
    for g in gens:
        out += [g, inverse(g)]
    return out

def eval_word(word, lp, ident):
    x = ident
    for l in word:
        x = compose(x, lp[l])
    return x

# =====================================================================
#  Todd-Coxeter (HLT): Praesentation -> regulaere Permutationsdarstellung
# =====================================================================
# Spalten: Erzeuger i -> 2i, Inverses -> 2i+1;  x^1 vertauscht das Paar.

class TooManyCosets(Exception):
    pass

class ToddCoxeter:
    def __init__(self, ngens, rels, max_cosets):
        self.m = 2 * ngens
        self.rels = [w for w in rels if len(w)]
        self.maxc = max_cosets
        self.tab = [[None] * self.m]
        self.p = [0]

    def find(self, c):
        p, r = self.p, c
        while p[r] != r:
            r = p[r]
        while p[c] != r:
            nxt = p[c]
            p[c] = r
            c = nxt
        return r

    def define(self, c, x):
        if len(self.tab) >= self.maxc:
            raise TooManyCosets
        d = len(self.tab)
        self.tab.append([None] * self.m)
        self.p.append(d)
        self.tab[c][x] = d
        self.tab[d][x ^ 1] = c
        return d

    def _merge(self, k, l, queue):
        k, l = self.find(k), self.find(l)
        if k != l:
            if k > l:
                k, l = l, k
            self.p[l] = k
            queue.append(l)

    def coincidence(self, a, b):
        queue = []
        self._merge(a, b, queue)
        i = 0
        while i < len(queue):
            e = queue[i]
            i += 1
            for x in range(self.m):
                f = self.tab[e][x]
                if f is None:
                    continue
                self.tab[f][x ^ 1] = None
                e1, f1 = self.find(e), self.find(f)
                t = self.tab[e1][x]
                if t is not None:
                    self._merge(f1, t, queue)
                else:
                    t2 = self.tab[f1][x ^ 1]
                    if t2 is not None:
                        self._merge(e1, t2, queue)
                    else:
                        self.tab[e1][x] = f1
                        self.tab[f1][x ^ 1] = e1

    def scan_and_fill(self, alpha, w):
        tab = self.tab
        f = b = alpha
        i, j = 0, len(w) - 1
        while True:
            while i <= j and tab[f][w[i]] is not None:
                f = tab[f][w[i]]
                i += 1
            if i > j:
                if f != b:
                    self.coincidence(f, b)
                return
            while j >= i and tab[b][w[j] ^ 1] is not None:
                b = tab[b][w[j] ^ 1]
                j -= 1
            if j < i:
                self.coincidence(f, b)
                return
            if j == i:
                tab[f][w[i]] = b
                tab[b][w[i] ^ 1] = f
                return
            self.define(f, w[i])

    def run(self):
        c = 0
        while c < len(self.tab):
            if self.p[c] == c:
                for w in self.rels:
                    if self.p[c] != c:
                        break
                    self.scan_and_fill(c, w)
                if self.p[c] == c:
                    for x in range(self.m):
                        if self.tab[c][x] is None:
                            self.define(c, x)
            c += 1
        live = [c for c in range(len(self.tab)) if self.p[c] == c]
        idx = {c: k for k, c in enumerate(live)}
        # sigma_i: c -> c * x_i^-1  (Spalte 2i+1) ist ein Homomorphismus bzgl.
        # compose, d.h. Wort w = x_i1 x_i2 ... wird als sigma_i1 o sigma_i2 o ...
        gens = []
        for i in range(self.m // 2):
            gens.append(tuple(idx[self.find(self.tab[c][2 * i + 1])] for c in live))
        return len(live), gens

# =====================================================================
#  Parser fuer Praesentationen
# =====================================================================

def _winv(w):
    return [x ^ 1 for x in reversed(w)]

class _WordParser:
    def __init__(self, s, gens):
        self.s, self.i, self.gens = s, 0, gens

    def error(self, msg):
        raise ValueError(f"Syntax error in {self.s!r} at position {self.i}: {msg}")

    def word(self, stop):
        res = []
        while self.i < len(self.s) and self.s[self.i] not in stop:
            res += self.factor()
        return res

    def expect(self, ch):
        if self.i >= len(self.s) or self.s[self.i] != ch:
            self.error(f"expected {ch!r}")
        self.i += 1

    def factor(self):
        a = self.atom()
        if self.i < len(self.s) and self.s[self.i] == "^":
            self.i += 1
            m = re.match(r"-?\d+", self.s[self.i:])
            if not m:
                self.error("exponent expected")
            self.i += m.end()
            k = int(m.group())
            a = a * k if k >= 0 else _winv(a) * (-k)
        return a

    def atom(self):
        if self.i >= len(self.s):
            self.error("unexpected end")
        ch = self.s[self.i]
        self.i += 1
        if ch == "(":
            w = self.word(")")
            self.expect(")")
            return w
        if ch == "[":
            u = self.word(",")
            self.expect(",")
            v = self.word("]")
            self.expect("]")
            return _winv(u) + _winv(v) + u + v
        if ch == "1":
            return []
        if ch in self.gens:
            return [2 * self.gens.index(ch)]
        if ch.isupper() and ch.lower() in self.gens:
            return [2 * self.gens.index(ch.lower()) + 1]
        self.i -= 1
        self.error(f"unknown symbol {ch!r}")

def _split_top(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch in ",;" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts

def parse_presentation(text):
    s = text.strip().replace("⟨", "").replace("⟩", "")
    if s.startswith("<") and s.endswith(">"):
        s = s[1:-1]
    if "|" not in s:
        raise ValueError("a presentation needs the form  a,b | relations")
    gpart, rpart = s.split("|", 1)
    gens = [g for g in re.split(r"[,\s]+", gpart.strip()) if g]
    if not gens or any(len(g) != 1 or not g.isalpha() for g in gens):
        raise ValueError("generators must be single letters, e.g. a,b")
    rels = []
    for r in _split_top(rpart):
        r = re.sub(r"[\s*.·]", "", r)
        if not r:
            continue
        if "=" in r:
            lhs, rhs = r.split("=", 1)
            u = _WordParser(lhs, gens).word("")
            v = _WordParser(rhs, gens).word("")
            rels.append(u + _winv(v))
        else:
            rels.append(_WordParser(r, gens).word(""))
    return gens, rels

def group_from_presentation(text, max_cosets=200000):
    """-> (n, perms, names)"""
    gens, rels = parse_presentation(text)
    try:
        n, perms = ToddCoxeter(len(gens), rels, max_cosets).run()
    except TooManyCosets:
        raise SystemExit(
            f"Todd-Coxeter exceeded {max_cosets} cosets: the group is probably infinite "
            "or very large (increase --max-cosets).")
    return n, perms, gens

# =====================================================================
#  Gruppen-Spezifikation und bekannte Gruppen
# =====================================================================

class Spec:
    """n = Grad der Permutationsdarstellung; names = Namen der Erzeuger;
    mode 'word' = Elemente als Woerter in den Erzeugern, 'cycle' = Zyklenschreibweise."""
    def __init__(self, n, gens, names, mode="word", offset=0):
        self.n, self.gens, self.names = n, gens, names
        self.mode, self.offset = mode, offset

def _cyclic(n):
    return Spec(n, [from_cycles([list(range(n))], n)], ["a"])

def _dihedral(n):                       # Symmetrien des regulaeren n-Ecks, |D_n| = 2n
    if n == 1:
        return _cyclic(2)
    if n == 2:
        return _product([_cyclic(2), _cyclic(2)])
    rot = from_cycles([list(range(n))], n)
    refl = tuple((-i) % n for i in range(n))
    return Spec(n, [rot, refl], ["r", "s"])

def _symmetric(n):
    if n == 1:
        return Spec(1, [(0,)], ["a"])
    if n == 2:
        return Spec(2, [(1, 0)], ["a"])
    return Spec(n, [from_cycles([list(range(n))], n), from_cycles([[0, 1]], n)],
                ["a", "b"], "cycle", 1)

def _alternating(n):
    if n <= 2:
        return Spec(max(n, 1), [tuple(range(max(n, 1)))], ["a"])
    return Spec(n, [from_cycles([[0, 1, i]], n) for i in range(2, n)],
                [chr(97 + i) for i in range(n - 2)], "cycle", 1)

def _dicyclic(n, names=("a", "x")):    # |Dic_n| = 4n,  Dic_2 = Q8
    a, x = names
    N, perms, nm = group_from_presentation(
        f"{a},{x} | {a}^{2*n}, {x}^2={a}^{n}, {x}^-1 {a} {x}={a}^-1")
    return Spec(N, perms, nm)

def _product(factors):
    N = sum(f.n for f in factors)
    gens, off = [], 0
    for f in factors:
        for g in f.gens:
            p = list(range(N))
            for i in range(f.n):
                p[off + i] = off + g[i]
            gens.append(tuple(p))
        off += f.n
    if all(f.mode == "word" for f in factors):
        names = [chr(97 + i) for i in range(len(gens))]
        return Spec(N, gens, names)
    return Spec(N, gens, [chr(97 + i) for i in range(len(gens))], "cycle", 1)

_FAMILIES = [
    (r"[ZC](\d+)",   lambda m: _cyclic(int(m.group(1)))),
    (r"V4|K4|KLEIN", lambda m: _product([_cyclic(2), _cyclic(2)])),
    (r"D(\d+)",      lambda m: _dihedral(int(m.group(1)))),
    (r"S(\d+)",      lambda m: _symmetric(int(m.group(1)))),
    (r"A(\d+)",      lambda m: _alternating(int(m.group(1)))),
    (r"Q8",          lambda m: _dicyclic(2, ("i", "j"))),
    (r"DIC(\d+)",    lambda m: _dicyclic(int(m.group(1)))),
]

def named_group(name):
    factors = []
    for part in re.split(r"[X×]", name.upper().replace(" ", "")):
        for pat, make in _FAMILIES:
            m = re.fullmatch(pat, part)
            if m:
                if m.groups() and int(m.group(1)) < 1:
                    raise SystemExit(f"{part}: parameter must be >= 1.")
                factors.append(make(m))
                break
        else:
            raise SystemExit(f"Unknown group {part!r}. See --list.")
    return _product(factors) if len(factors) > 1 else factors[0]

LIST_TEXT = """Well-known groups (case-insensitive, direct products with 'x'):
  Zn / Cn     cyclic group of order n                 Z12, C5
  V4 / K4     Klein four-group (= Z2xZ2)              V4
  Dn          dihedral group of order 2n (n-gon)      D3 (=S3), D4 (order 8), D6
  Sn          symmetric group, order n!               S3, S4, S5
  An          alternating group, order n!/2           A4, A5
  Q8          quaternion group                        Q8
  Dicn        dicyclic group of order 4n              Dic3 (order 12)
  products    Z2xZ4, S3xZ2, Q8xZ3, V4xV4, ...
Any other group: --pres "a,b | a^4, b^2, (ab)^2"  or  --gens "(0 1 2),(0 1)"
"""

def parse_perm_gens(s):
    cyc = []
    for g in re.split(r"\)\s*,\s*\(", s.strip()):
        g = g.strip("() ")
        cyc.append([int(x) for x in g.split()])
    n = max(max(c) for c in cyc) + 1
    names = [chr(97 + i) for i in range(len(cyc))]
    return Spec(n, [from_cycles([c], n) for c in cyc], names, "cycle", 0)

# =====================================================================
#  Untergruppenverband
# =====================================================================

def all_subgroups(G, n):
    cyc = {}
    for g in G:
        cyc.setdefault(closure([g], n), g)
    subs = {closure([], n): []}
    for C, g in cyc.items():
        subs[C] = [g]
    work = list(subs)
    items = list(cyc.items())
    while work:
        H = work.pop()
        gH = subs[H]
        for C, g in items:
            if g in H:
                continue
            J = closure(gH + [g], n)
            if J not in subs:
                subs[J] = gH + [g]
                work.append(J)
    return set(subs)

def conj_subgroup(H, g):
    gi = inverse(g)
    return frozenset(compose(compose(g, h), gi) for h in H)

def subgroup_classes(subs, G):
    seen, classes = set(), []
    for H in sorted(subs, key=lambda S: (len(S), sorted(S))):
        if H in seen:
            continue
        cl = {conj_subgroup(H, g) for g in G}
        seen |= cl
        classes.append(cl)
    return classes

def element_classes(G):
    seen, classes = set(), []
    for x in sorted(G):
        if x in seen:
            continue
        cl = {compose(compose(g, x), inverse(g)) for g in G}
        seen |= cl
        classes.append(cl)
    return classes

def hasse_edges(subs):
    by_size = sorted(subs, key=len)
    edges = []
    for H in by_size:
        covers = []
        for K in by_size:
            if len(K) > len(H) and H < K and not any(L < K for L in covers):
                covers.append(K)
        edges += [(H, K) for K in covers]
    return edges

# =====================================================================
#  Woerter, Relatoren, Praesentation einer Untergruppe
# =====================================================================

def element_words(G, gens, n):
    """Kuerzeste Woerter (BFS) fuer alle Elemente in den Erzeugern der Gruppe."""
    ident = tuple(range(n))
    lp = letter_perms(gens)
    words = {ident: ()}
    frontier = [ident]
    while frontier:
        new = []
        for x in frontier:
            for l, g in enumerate(lp):
                y = compose(x, g)
                if y not in words:
                    words[y] = words[x] + (l,)
                    new.append(y)
        frontier = new
    return words

def canon(w):
    """Kanonische Form eines zyklischen Wortes (Rotation/Inversion, wenig Inverse)."""
    best = None
    for v in (tuple(w), tuple(x ^ 1 for x in reversed(w))):
        for i in range(len(v)):
            r = v[i:] + v[:i]
            key = (sum(x & 1 for x in r), r)
            if best is None or key < best:
                best = key
    return best[1]

def cyc_reduce(w):
    st = []
    for x in w:
        if st and st[-1] == (x ^ 1):
            st.pop()
        else:
            st.append(x)
    while len(st) > 1 and st[0] == (st[-1] ^ 1):
        st = st[1:-1]
    return tuple(st)

def root_power(w):
    L = len(w)
    for p in range(1, L):
        if L % p == 0 and w == w[:p] * (L // p):
            return w[:p], L // p
    return None, 1

def identity_words(L, lp, ident):
    """Alle zyklisch reduzierten Woerter der Laenge L mit Wert 1 (kanonisch, ohne Duplikate),
    per Meet-in-the-middle."""
    m = len(lp)
    l2 = L // 2
    l1 = L - l2

    def gen_words(l):
        out = [((), ident)]
        for _ in range(l):
            nxt = []
            for w, e in out:
                for a in range(m):
                    if w and a == (w[-1] ^ 1):
                        continue
                    nxt.append((w + (a,), compose(e, lp[a])))
            out = nxt
        return out

    idx = defaultdict(list)
    for w, e in gen_words(l2):
        idx[e].append(w)
    res = set()
    for w, e in gen_words(l1):
        for s in idx.get(inverse(e), ()):
            if w and s and w[-1] == (s[0] ^ 1):
                continue
            full = w + s
            if full[0] == (full[-1] ^ 1):
                continue
            res.add(canon(full))
    return sorted(res, key=lambda c: (sum(x & 1 for x in c), c))

def compute_presentation(gens, n, hsize):
    """Praesentation <x1..xk | R> der von gens erzeugten Gruppe (Ordnung hsize):
    kurze Relatoren werden gesammelt, bis Todd-Coxeter genau hsize liefert,
    danach werden ueberfluessige Relatoren entfernt. Liste von Woertern."""
    k = len(gens)
    if hsize == 1:
        return []
    ident = tuple(range(n))
    lp = letter_perms(gens)
    if k == 1:
        return [(0,) * hsize]
    cap = 12 * hsize + 400

    def tc(rels):
        if len(rels) < k:
            return None
        try:
            return ToddCoxeter(k, [list(r) for r in rels], cap).run()
        except TooManyCosets:
            return None

    def done(rels):
        res = tc(rels)
        return res is not None and res[0] == hsize

    rels, seen, cur = [], set(), None
    Lmax = {2: 16, 3: 12}.get(k, 8)
    finished = False
    # "schoene" Startrelatoren: Potenzen, Coxeter-Relatoren, Kommutatoren
    ords = [element_order(g, ident) for g in gens]
    seeds = [(2 * i,) * ords[i] for i in range(k) if ords[i] > 1]
    for i, j in combinations(range(k), 2):
        gi, gj = gens[i], gens[j]
        if ords[i] == 2 and ords[j] == 2:
            m = element_order(compose(gi, gj), ident)
            seeds.append(canon((2 * i, 2 * j) * m))
        elif compose(gi, gj) == compose(gj, gi):
            seeds.append(canon((2 * i, 2 * j, 2 * i + 1, 2 * j + 1)))
    seeds = [w for idx, w in enumerate(seeds) if w not in seeds[:idx]]
    for w in seeds:
        rels.append(w)
        seen.add(w)
    res = tc(rels)
    if res is not None:
        if res[0] == hsize:
            finished = True
        else:
            cur = (res[0], letter_perms(res[1]), tuple(range(res[0])))
    for L in ([] if finished else range(1, Lmax + 1)):
        for w in identity_words(L, lp, ident):
            if cur is not None and eval_word(w, cur[1], cur[2]) == cur[2]:
                continue
            root, e = root_power(w)
            if root is not None and eval_word(root, lp, ident) == ident:
                continue
            if w in seen:
                continue
            rels.append(w)
            seen.add(w)
            res = tc(rels)
            if res is not None:
                N, perms = res
                if N == hsize:
                    finished = True
                    break
                cur = (N, letter_perms(perms), tuple(range(N)))
            else:
                cur = None
        if finished:
            break
    if not finished:                      # vollstaendige Cayley-Graph-Relatoren
        words = {ident: ()}
        frontier = [ident]
        while frontier:
            new = []
            for x in frontier:
                for l, g in enumerate(lp):
                    y = compose(x, g)
                    if y not in words:
                        words[y] = words[x] + (l,)
                        new.append(y)
            frontier = new
        rels, seen = [], set()
        for h, t in words.items():
            for i in range(k):
                hx = compose(h, gens[i])
                r = cyc_reduce(t + (2 * i,) + tuple(x ^ 1 for x in reversed(words[hx])))
                if r:
                    c = canon(r)
                    if c not in seen:
                        seen.add(c)
                        rels.append(c)
        rels.sort(key=lambda c: (len(c), c))
    # ueberfluessige Relatoren entfernen (zuerst Nicht-Startrelatoren, laengste zuerst)
    seedset = set(seeds) if finished or True else set()
    for r in sorted(rels, key=lambda c: (c in seedset, -len(c), c)):
        rest = [x for x in rels if x != r]
        if done(rest):
            rels = rest
    return sorted(rels, key=lambda c: (len(c), sum(x & 1 for x in c), c))

# =====================================================================
#  Isomorphietyp
# =====================================================================

CATALOG = [
    ("A4",      12, "a,b | a^2, b^3, (ab)^3"),
    ("S4",      24, "a,b | a^2, b^3, (ab)^4"),
    ("SL(2,3)", 24, "a,b | a^3=b^3, b^3=(ab)^2"),
    ("Z5:Z4",   20, "a,b | a^5, b^4, b^-1 a b = a^2"),
    ("Z7:Z3",   21, "a,b | a^7, b^3, b^-1 a b = a^2"),
    ("SD16",    16, "a,b | a^8, b^2, b a b = a^3"),
    ("M16",     16, "a,b | a^8, b^2, b a b = a^5"),
    ("A5",      60, "a,b | a^2, b^3, (ab)^5"),
    ("S5",     120, "a,b | a^5, b^2, (ab)^4, (a^-1 b a b)^3, (a^-2 b a^2 b)^2"),
]

_catalog_cache = {}

def _catalog_entry(name, N, pres):
    if name not in _catalog_cache:
        gens, rels = parse_presentation(pres)
        n, perms = ToddCoxeter(len(gens), rels, 100000).run()
        ident = tuple(range(n))
        ords = tuple(element_order(g, ident) for g in perms)
        _catalog_cache[name] = (rels, ords)
    return _catalog_cache[name]

def abelian_name(N, orders):
    """Invariantenfaktoren einer abelschen Gruppe aus der Verteilung der Elementordnungen."""
    primes = [p for p in range(2, N + 1) if N % p == 0 and all(p % q for q in range(2, p))]
    per_prime = {}
    for p in primes:
        e, t = 0, N
        while t % p == 0:
            t //= p
            e += 1
        c = [0]
        for i in range(1, e + 1):
            cnt = sum(1 for o in orders.values() if (p ** i) % o == 0)
            v, lg = cnt, 0
            while v > 1:
                v //= p
                lg += 1
            c.append(lg)
        d = [c[i] - c[i - 1] for i in range(1, e + 1)]
        lam = [sum(1 for x in d if x >= j) for j in range(1, d[0] + 1)]
        per_prime[p] = sorted(lam, reverse=True)
    r = max(len(v) for v in per_prime.values())
    factors = []
    for i in range(r):
        f = 1
        for p, lam in per_prime.items():
            if i < len(lam):
                f *= p ** lam[i]
        factors.append(f)
    factors.sort()
    if factors == [2, 2]:
        return "V4"
    return "x".join(f"Z{f}" for f in factors)

def make_namer(subs, orders, n):
    ident = tuple(range(n))
    memo = {}

    def small_gens(H):
        gens, cur = [], closure([], n)
        for h in sorted(H, key=lambda x: (orders[x], x)):
            if h not in cur:
                gens.append(h)
                cur = closure(gens, n)
                if cur == H:
                    break
        return gens

    def name(H):
        if H in memo:
            return memo[H]
        memo[H] = _name(H)
        return memo[H]

    def _name(H):
        N = len(H)
        if N == 1:
            return "1"
        sg = small_gens(H)
        if all(compose(a, b) == compose(b, a) for a, b in combinations(sg, 2)):
            return abelian_name(N, {h: orders[h] for h in H})
        if N % 2 == 0:
            c = N // 2
            for x in H:
                if orders[x] != c:
                    continue
                outside = H - closure([x], n)
                if all(orders[y] == 2 for y in outside):
                    return "S3" if c == 3 else f"D{c}"
                if c % 2 == 0 and all(orders[y] == 4 for y in outside):
                    return "Q8" if c == 4 else f"Dic{c // 2}"
        for nm, order, pres in CATALOG:
            if order != N:
                continue
            rels, (oa, ob) = _catalog_entry(nm, order, pres)
            cand_a = [h for h in H if orders[h] == oa]
            cand_b = [h for h in H if orders[h] == ob]
            for u in cand_a:
                for v in cand_b:
                    lp = letter_perms([u, v])
                    if all(eval_word(r, lp, ident) == ident for r in rels) \
                            and len(closure([u, v], n)) == N:
                        return nm
        # inneres direktes Produkt zweier Normalteiler
        proper = [K for K in subs if K < H and 1 < len(K) < N]

        def normal(K):
            return all(conj_subgroup(K, g) == K for g in sg)
        nor = sorted((K for K in proper if normal(K)), key=lambda K: (len(K), sorted(K)))
        for A in nor:
            for B in nor:
                if len(A) <= len(B) and len(A) * len(B) == N and len(A & B) == 1:
                    parts = sorted([name(A), name(B)],
                                   key=lambda s: (-_name_size(s), s))
                    return "x".join(parts)
        return f"Grp({N})"
    return name

def _name_size(s):
    m = re.findall(r"\d+", s)
    return int(m[0]) if m else 0

# =====================================================================
#  Darstellung als Text / TeX
# =====================================================================

_SUP = str.maketrans("0123456789-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b")
_SUB = str.maketrans("0123456789", "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089")

def _mode(t):
    return "tex" if t is True else ("txt" if t is False else t)

def _pow(base, e, mode):
    if e == 1:
        return base
    if mode == "tex":
        return f"{base}^{{{e}}}"
    if mode == "uni":
        return base + str(e).translate(_SUP)
    return f"{base}^{e}"

def fmt_word(word, names, tex):
    mode = _mode(tex)
    if not word:
        return "1"
    parts, i = [], 0
    while i < len(word):
        j = i
        while j < len(word) and word[j] == word[i]:
            j += 1
        cnt, l = j - i, word[i]
        parts.append(_pow(names[l >> 1], -cnt if l & 1 else cnt, mode))
        i = j
    return "".join(parts)

def fmt_relation(w, names, tex):
    mode = _mode(tex)
    w = list(w)
    L = len(w)
    root, k = root_power(tuple(w))
    if root is not None:
        v = list(root)
        if len(v) == 1:
            return _pow(names[v[0] >> 1], -k if v[0] & 1 else k, mode)
        return _pow("(" + fmt_word(v, names, mode) + ")", k, mode)
    neg = [x & 1 for x in w]
    if any(neg) and not all(neg):
        kk = neg.index(1)
        if kk > 0 and all(neg[kk:]):
            lhs = w[:kk]
            rhs = [x ^ 1 for x in reversed(w[kk:])]
            return f"{fmt_word(lhs, names, mode)} = {fmt_word(rhs, names, mode)}"
    if L == 4 and w[2] == (w[0] ^ 1) and w[3] == (w[1] ^ 1):
        return (f"{fmt_word([w[0], w[1]], names, mode)} = "
                f"{fmt_word([w[1], w[0]], names, mode)}")
    return fmt_word(w, names, mode)

def cycle_str(p, offset, tex):
    sep = r"\," if _mode(tex) == "tex" else " "
    seen, out = set(), []
    for i in range(len(p)):
        if i in seen or p[i] == i:
            continue
        cyc, j = [], i
        while j not in seen:
            seen.add(j)
            cyc.append(j + offset)
            j = p[j]
        out.append("(" + sep.join(map(str, cyc)) + ")")
    return "".join(out) if out else "1"

def uni_name(s):
    if s == "1" or s.startswith("Grp("):
        return s
    out = []
    for tok in re.split(r"([x:])", s):
        if tok == "x":
            out.append("\u00d7")
        elif tok == ":":
            out.append("\u22ca")
        else:
            out.append(re.sub(r"^([A-Za-z]+?)(\d+)$",
                              lambda m: m.group(1) + m.group(2).translate(_SUB), tok))
    return "".join(out)

def tex_name(s):
    if s == "1":
        return "1"
    if s.startswith("Grp("):
        return r"\mathrm{Grp}(" + s[4:-1] + ")"
    out = []
    for tok in re.split(r"([x:])", s):
        if tok == "x":
            out.append(r"\times ")
        elif tok == ":":
            out.append(r"\rtimes ")
        elif tok.startswith("SL"):
            out.append(r"\mathrm{SL}" + tok[2:])
        else:
            out.append(re.sub(r"^(Dic|SD|Z|D|S|A|Q|V|M)(\d+)$",
                              lambda m: f"\\mathrm{{{m.group(1)}}}_{{{m.group(2)}}}"
                              if m.group(1) in ("Dic", "SD") else f"{m.group(1)}_{{{m.group(2)}}}",
                              tok))
    return "".join(out)

def pick_names(k, taken):
    out = []
    for c in "xyzwuvst":
        if c not in taken:
            out.append(c)
        if len(out) == k:
            break
    return out

def strip_tex(s):
    for a, b in [(r"\langle", "<"), (r"\rangle", ">"), (r"\mid", "|"), (r"\,", " "),
                 (r"\ ", " "), (r"\times", "x"), (r"\rtimes", ":"), (r"\mathrm", "")]:
        s = s.replace(a, b)
    return re.sub(r"[{}$_^]", "", s)

# =====================================================================
#  Erzeuger-Suche
# =====================================================================

def find_gens(H, n, orders, cost, rels=None, k_fixed=None, budget=60000):
    """Erzeugendensystem von H (Tupel). Ohne rels: moeglichst wenige, dann kleine Ordnungen.
    Mit rels (und k_fixed): geordnetes Tupel, das die Relatoren erfuellt und H erzeugt."""
    ident = tuple(range(n))
    N = len(H)
    elems = sorted((h for h in H if h != ident), key=lambda h: (orders[h], cost[h], h))
    ks = [k_fixed] if k_fixed else range(1, 5)
    for k in ks:
        if k == 1:
            for h in elems:
                if orders[h] == N:
                    return (h,)
            continue
        pool = elems
        while len(pool) ** k > budget and len(pool) > k:
            pool = pool[:max(k, int(budget ** (1.0 / k)))]
        combos = combinations(pool, k) if rels is None else product(pool, repeat=k)
        keyed = sorted(combos, key=lambda t: (sum(orders[x] for x in t),
                                              sum(cost[x] for x in t), t))
        for t in keyed:
            if rels is not None:
                lp = letter_perms(t)
                if any(eval_word(r, lp, ident) != ident for r in rels):
                    continue
            if len(closure(t, n)) == N:
                return t
    return None

# =====================================================================
#  Zeichnen
# =====================================================================

def layout_order(subs, classes, edges):
    """Ebenen (Rang = laengste Kette ab {e}) und Reihenfolge innerhalb der Ebenen."""
    cls_of = {H: i for i, cl in enumerate(classes) for H in cl}
    below, above = defaultdict(list), defaultdict(list)
    for a, b in edges:
        below[b].append(a)
        above[a].append(b)
    rank = {}
    for H in sorted(subs, key=len):
        rank[H] = 0 if not below[H] else 1 + max(rank[a] for a in below[H])
    layers = defaultdict(list)
    for H in sorted(subs, key=len):
        layers[rank[H]].append(H)
    R = len(layers)
    order = {r: sorted(Hs, key=lambda H: (cls_of[H], len(H))) for r, Hs in layers.items()}
    posx = {H: i for r in order for i, H in enumerate(order[r])}
    for sweep in range(6):
        rng = range(1, R) if sweep % 2 == 0 else range(R - 2, -1, -1)
        for r in rng:
            nb = below if sweep % 2 == 0 else above
            def bary(H):
                ns = nb[H]
                return (sum(posx[x] for x in ns) / len(ns)) if ns else posx[H]
            order[r] = sorted(order[r], key=lambda H: (bary(H), cls_of[H]))
            for i, H in enumerate(order[r]):
                posx[H] = i
    return cls_of, rank, order

def draw(subs, classes, edges, node_label, legend, title, out, big, colors=None):
    normal = {H for cl in classes if len(cl) == 1 for H in cl}
    cls_of, rank, order = layout_order(subs, classes, edges)
    R = len(order)

    fs = 6.5 if big else 8
    cw = 0.062 * fs / 8 * 1.25
    maxc = max(len(strip_tex(node_label[H]).split("\n")[0]) if "\n" not in node_label[H]
               else max(len(strip_tex(t)) for t in node_label[H].split("\n"))
               for H in subs)
    slot = maxc * cw + 0.35
    widest = max(len(v) for v in order.values())
    leg_chars = max((len(strip_tex(t)) for t, _ in legend), default=0)
    W = min(60, max(8, widest * slot + 0.6, leg_chars * 0.066 + 0.6))
    slot = max(slot, (W - 0.6) / widest) if widest else slot
    lines_per_node = node_label[next(iter(subs))].count("\n") + 1
    dy = 0.35 + 0.17 * lines_per_node * fs / 8 + 0.55
    Htop = (R - 1) * dy + 1.2
    leg_h = 0.45 + 0.205 * len(legend)
    fig = plt.figure(figsize=(W, Htop + leg_h))
    ax = fig.add_axes([0, leg_h / (Htop + leg_h), 1, Htop / (Htop + leg_h)])
    ax.set_xlim(0, W)
    ax.set_ylim(0, Htop)
    ax.axis("off")
    pos = {}
    for r, Hs in order.items():
        for i, H in enumerate(Hs):
            pos[H] = (W / 2 + (i - (len(Hs) - 1) / 2) * slot, 0.6 + r * dy)
    for a, b in edges:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]],
                color="0.6", zorder=1, lw=0.8 if big else 1.1)
    cmap = plt.get_cmap("tab20")
    for H in subs:
        nm = H in normal
        ax.text(pos[H][0], pos[H][1], node_label[H], ha="center", va="center",
                fontsize=fs, zorder=3, linespacing=1.35,
                color=(text_on(colors[cls_of[H]]) if colors else "black"),
                bbox=dict(boxstyle="square,pad=0.35" if nm else "round,pad=0.35",
                          fc=(colors[cls_of[H]] if colors else cmap(cls_of[H] % 20)),
                          ec="black", lw=2.4 if nm else 0.8))
    ax.set_title(title, fontsize=12)

    axl = fig.add_axes([0, 0, 1, leg_h / (Htop + leg_h)])
    axl.set_xlim(0, W)
    axl.set_ylim(0, leg_h)
    axl.axis("off")
    axl.plot([0.2, W - 0.2], [leg_h - 0.12, leg_h - 0.12], color="0.5", lw=0.8)
    y = leg_h - 0.38
    for txt, bold in legend:
        axl.text(0.3, y, txt, ha="left", va="center", fontsize=8.5,
                 fontweight="bold" if bold and txt.startswith("Konj") else "normal")
        y -= 0.205
    fig.savefig(out, dpi=150)
    print(f"\nDiagram saved: {out}")

# =====================================================================
#  p-perfekte Normalteiler  O^p(H)  und interaktive HTML-Ausgabe
# =====================================================================

def prime_divisors(m):
    ps, d = [], 2
    while d * d <= m:
        if m % d == 0:
            ps.append(d)
            while m % d == 0:
                m //= d
        d += 1
    if m > 1:
        ps.append(m)
    return ps

def op_subgroup(H, p, orders, n):
    """O^p(H) = intersection of all normal subgroups of H of p-power index
             = subgroup generated by all elements of order prime to p.
    (The quotient by this subgroup is a p-group, and every normal subgroup N of p-power
    index contains all p'-elements, because p'-elements of the p-group H/N are trivial.)"""
    gens, cur = [], closure([], n)
    for h in sorted(H, key=lambda x: (orders[x], x)):
        if orders[h] % p != 0 and h not in cur:
            gens.append(h)
            cur = closure(gens, n)
            if cur == H:
                break
    return cur

def op_subgroup_by_definition(H, p, subs):
    """Check: directly by definition (intersection of all normal subgroups of p-power index)."""
    res = set(H)
    for N in subs:
        if N <= H:
            idx = len(H) // len(N)
            while idx % p == 0:
                idx //= p
            if idx == 1 and all(conj_subgroup(N, h) == N for h in H):
                res &= N
    return frozenset(res)

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Subgroup lattice __TITLE__</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:16px;color:#222;max-width:100%}
 h1{font-size:20px;margin:0 0 8px} h2{font-size:16px;margin:18px 0 6px}
 #controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:8px 0;padding:8px 10px;
   background:#f3f5f8;border:1px solid #d5dbe3;border-radius:6px}
 select,button{font-size:14px;padding:3px 8px}
 #result{min-height:3.2em;margin:8px 0;padding:8px 12px;border:1px solid #d5dbe3;border-radius:6px;
   background:#fff;line-height:1.5}
 #result .yes{color:#0a7d2a;font-weight:700} #result .no{color:#b3261e;font-weight:700}
 #wrap{overflow:auto;border:1px solid #ddd;border-radius:6px;background:#fff}
 svg text{font-family:Segoe UI,Arial,sans-serif;pointer-events:none}
 .node{cursor:pointer} .node:hover .box{stroke-width:3px}
 table{border-collapse:collapse;font-size:13px} td,th{border:1px solid #ccc;padding:3px 8px;text-align:left}
 .hint{color:#555;font-size:13px}
 .legend span{display:inline-block;margin-right:14px;font-size:13px}
</style></head><body>
<h1>Subgroup lattice of __TITLE__</h1>
<div id="controls">
 <label>Prime <b>p</b>: <select id="psel"></select></label>
 <button id="reset">Reset selection</button>
 <span class="hint">Click two subgroups. A third click starts a new selection.</span>
</div>
<div id="result"></div>
<div class="legend"><span><svg width="26" height="14"><rect x="1" y="1" width="24" height="12" rx="4" fill="#fff" stroke="#000"/></svg> subgroup</span>
 <span><svg width="26" height="14"><rect x="1" y="1" width="24" height="12" fill="#fff" stroke="#000" stroke-width="3"/></svg> normal subgroup</span>
 <span><svg width="26" height="14"><rect x="1" y="1" width="24" height="12" fill="none" stroke="#1565c0" stroke-width="3"/></svg> selected (K, H)</span>
 <span><svg width="26" height="14"><rect x="1" y="1" width="24" height="12" fill="none" stroke="#ef6c00" stroke-width="3" stroke-dasharray="4 2"/></svg> O<sup>p</sup>(H)</span>
 <span><svg width="30" height="10"><line x1="2" y1="5" x2="28" y2="5" stroke="#2e7d32" stroke-width="4"/></svg> shortest subnormal chain (cyclic quotients)</span>
 <span>colour = conjugacy class in G</span></div>
<div id="wrap"><svg id="svg"></svg></div>
<h2>Conjugacy classes of subgroups</h2>
<div class="hint">The generators x,y,&hellip; in the relations correspond to the generators shown in the node resp. in the selection, in exactly this order.</div>
<table id="cls"></table>
<h2>Definition</h2>
<p class="hint">O<sup>p</sup>(H) := intersection of all normal subgroups N &#9665; H whose index [H:N] is a power of p
(the smallest normal subgroup with a p-group as quotient). The script computes it as the subgroup generated by all
elements of order prime to p. &ldquo;Conjugate&rdquo; means conjugate in G:
two subgroups are conjugate if and only if they belong to the same conjugacy class.</p>
<script>
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent){const e=document.createElementNS(NS,tag);
  for(const k in attrs) e.setAttribute(k, attrs[k]); if(parent) parent.appendChild(e); return e;}
const svg = document.getElementById("svg");
svg.setAttribute("width", D.W); svg.setAttribute("height", D.H);
svg.setAttribute("viewBox", `0 0 ${D.W} ${D.H}`);
const defs = el("defs", {}, svg);
const mk = el("marker", {id:"arr", markerWidth:8, markerHeight:8, refX:7, refY:4, orient:"auto"}, defs);
el("path", {d:"M0,0 L8,4 L0,8 z", fill:"#ef6c00"}, mk);
const gE = el("g", {}, svg), gL = el("g", {}, svg), gN = el("g", {}, svg);
D.edges.forEach(([a,b]) => { const A=D.nodes[a], B=D.nodes[b];
  el("line", {x1:A.x, y1:A.y, x2:B.x, y2:B.y, stroke:"#999", "stroke-width":1.2}, gE); });
D.nodes.forEach(n => {
  const g = el("g", {class:"node"}, gN);
  const t = el("title", {}, g);
  t.textContent = `${n.name}, order ${n.order}` + (n.normal ? ", normal subgroup" : "") +
                  `\ngenerators: ${n.gens}`;
  n.r2 = el("rect", {x:n.x-n.w/2-7, y:n.y-n.h/2-7, width:n.w+14, height:n.h+14, rx:6, fill:"none",
    stroke:"#ef6c00", "stroke-width":3, "stroke-dasharray":"5 3", display:"none"}, g);
  n.r1 = el("rect", {x:n.x-n.w/2-3.5, y:n.y-n.h/2-3.5, width:n.w+7, height:n.h+7, rx:n.normal?0:7, fill:"none",
    stroke:"#1565c0", "stroke-width":3.5, display:"none"}, g);
  el("rect", {class:"box", x:n.x-n.w/2, y:n.y-n.h/2, width:n.w, height:n.h, rx:n.normal?0:6,
    fill:n.color, stroke:"#000", "stroke-width":n.normal?3:1}, g);
  n.lines.forEach((ln,i) => { const tx = el("text", {x:n.x, y:n.y + (i-(n.lines.length-1)/2)*15 + 4.5,
    "text-anchor":"middle", "font-size":12, fill:(n.tcolor||"#000")}, g); tx.textContent = ln; });
  n.badge = el("text", {x:n.x, y:n.y-n.h/2-10, "text-anchor":"middle", "font-size":11, "font-weight":700,
    fill:"#333"}, g);
  g.addEventListener("click", () => clickNode(n.id));
});
const psel = document.getElementById("psel");
D.primes.forEach(p => { const o=document.createElement("option"); o.value=p; o.textContent=p; psel.appendChild(o); });
psel.addEventListener("change", update);
document.getElementById("reset").addEventListener("click", () => { sel = []; update(); });
let sel = [];
function clickNode(id){
  if(sel.length === 2) sel = [id];
  else if(sel.includes(id)) sel = sel.filter(x => x !== id);
  else sel.push(id);
  if(sel.length === 2 && D.nodes[sel[0]].order > D.nodes[sel[1]].order) sel.reverse();
  update();
}

function nm(id){ return D.nodes[id].name; }
function chainTxt(ch, qs, sym){ return ch.map((id,i) => (i ? ` ${sym}<sub>Z${qs[i-1]}</sub> ` : "") + nm(id)).join(""); }
function findPair(a, b){
  let k = a, h = b;
  if(D.pairs[a+","+b]) return {K:a, H:b, conj:false};
  if(D.pairs[b+","+a]) return {K:b, H:a, conj:false};
  const A = D.nodes[a], B = D.nodes[b], small = A.order <= B.order ? A : B, big = small === A ? B : A;
  let best = null;
  D.nodes.forEach(n => { const r = D.pairs[n.id+","+big.id]; if(n.cls === small.cls && r){ const L = r.c ? r.c.length : 99; if(!best || L < best.L) best = {K:n.id, H:big.id, conj:true, L, orig:small.id}; } });
  return best; }
function chainPanel(a, b){
  if(a === b) return "<div class='hint'>Same subgroup selected twice: nothing to compare.</div>";
  const f = findPair(a, b);
  if(!f) return `<div><b>Chain:</b> neither of the two subgroups is contained in the other (also not after conjugating the smaller class), so there is no subnormal chain between them.</div>`;
  const r = D.pairs[f.K+","+f.H], cards = [];
  const card = (lab, val) => `<div style="border:1px solid #cfd6df;border-radius:6px;padding:4px 10px;background:#f8fafc;min-width:260px"><span style="font-size:13px;color:#555">${lab} &nbsp;=&nbsp;</span><span style="font-size:15px;font-weight:700">${val}</span></div>`;
  if(D.abelian){ for(const p of D.primes){ const rk = r.rk && r.rk[String(p)];
      cards.push(card(`rank<sub>${p}</sub>(G) = dim<sub>F${p}</sub>(F${p}&otimes;G)`, D.ranks[String(p)] + (rk !== undefined ? ` <span style="font-weight:400">&nbsp;|&nbsp; rank<sub>${p}</sub>(H/K) = ${rk}</span>` : ""))); } }
  cards.push(card("l(K,H) <span style='font-size:11px'>(shortest subnormal chain, cyclic quotients)</span>", r.c ? r.c.length - 1 : "none"));
  if(r.lp) cards.push(card(`log<sub>${r.lp[0]}</sub> [H:K]`, r.lp[1]));
  else cards.push(card("log<sub>p</sub> [H:K]", "<span style='font-weight:400'>index is not a prime power</span>"));
  let html = `<div style="margin-top:8px"><b>Chain between the selected subgroups</b>` + (f.conj ? ` &nbsp;<span class="hint">(not nested: using the conjugate K<sup>g</sup> = ${nm(f.K)} of ${nm(f.orig)} inside H = ${nm(f.H)})</span>` : ` &nbsp;<span class="hint">K = ${nm(f.K)} &lt; H = ${nm(f.H)}</span>`) + `</div>`;
  html += `<div style="display:flex;flex-direction:column;gap:6px;margin:6px 0;align-items:flex-start">${cards.join("")}</div>`;
  if(r.c) html += `<div>Shortest subnormal chain with cyclic quotients (length ${r.c.length-1}): <span style="color:#2e7d32">${chainTxt(r.c, r.cq, "&#9665;")}</span></div>`;
  else html += `<div>There is <b>no</b> subnormal chain from K to H with cyclic quotients.</div>`;
  return html; }
function drawChain(a, b){
  const f = findPair(a, b); if(!f) return; const r = D.pairs[f.K+","+f.H];
  const line = (ids, col, dash, off) => { for(let i=0;i<ids.length-1;i++){ const A=D.nodes[ids[i]], B=D.nodes[ids[i+1]];
    el("line", {x1:A.x+off, y1:A.y, x2:B.x+off, y2:B.y, stroke:col, "stroke-width":4, "stroke-dasharray":dash, opacity:0.8, "stroke-linecap":"round"}, gL); } };
  if(r.c) line(r.c, "#2e7d32", "", 0);
}
function desc(n){ return `<b>${n.name}</b>, order ${n.order}, &#10216;${n.gens}&#10217;`; }
const LAB = ["K", "H"];
function sub(i){ return LAB[i]; }
function update(){
  const p = +psel.value, op = D.op[p];
  D.nodes.forEach(n => { n.r1.setAttribute("display","none"); n.r2.setAttribute("display","none"); n.tags = []; });
  gL.innerHTML = "";
  let html = "";
  if(sel.length === 0) html = "Click a subgroup, then a second one.";
  sel.forEach((id,i) => {
    const H = D.nodes[id], K = D.nodes[op[id]];
    H.r1.setAttribute("display","inline"); H.tags.push("KH"[i]);
    K.r2.setAttribute("display","inline"); K.tags.push("O"+"\u1D56"+"("+"KH"[i]+")");
    if(K.id !== H.id) el("line", {x1:H.x, y1:H.y, x2:K.x, y2:K.y, stroke:"#ef6c00", "stroke-width":2.2,
      "stroke-dasharray":"6 4", "marker-end":"url(#arr)"}, gL);
    const idx = H.order / K.order;
    html += `<div>${LAB[i]} = ${desc(H)}<br>O<sup>${p}</sup>(${LAB[i]}) = ${desc(K)}` +
            (K.id === H.id ? ` &nbsp;(${LAB[i]} is p-perfect: O<sup>p</sup>(${LAB[i]}) = ${LAB[i]})` : `, index [${LAB[i]} : O<sup>${p}</sup>(${LAB[i]})] = ${idx}`) +
            `</div>` + (i===0 && sel.length===2 ? "<hr style='border:0;border-top:1px solid #e3e6ea;margin:6px 0'>" : "");
  });
  if(sel.length === 1) html += "<div class='hint'>Now pick a second subgroup.</div>";
  if(sel.length === 2){
    const K1 = D.nodes[op[sel[0]]], K2 = D.nodes[op[sel[1]]];
    const O1 = `O<sup>${p}</sup>(K)`, O2 = `O<sup>${p}</sup>(H)`;
    let ans;
    if(K1.id === K2.id) ans = `<span class="yes">Yes</span> &ndash; ${O1} and ${O2} are conjugate in G (they are even equal).`;
    else if(K1.cls === K2.cls) ans = `<span class="yes">Yes</span> &ndash; ${O1} and ${O2} are conjugate in G (both lie in the same conjugacy class, but are different subgroups).`;
    else if(K1.order !== K2.order) ans = `<span class="no">No</span> &ndash; ${O1} and ${O2} are not conjugate in G (different orders ${K1.order} and ${K2.order}).`;
    else ans = `<span class="no">No</span> &ndash; ${O1} and ${O2} are not conjugate in G (same order ${K1.order}, but different conjugacy classes).`;
    html += `<div>${ans}</div>`;
    html += "<hr style='border:0;border-top:1px solid #e3e6ea;margin:6px 0'>" + chainPanel(sel[0], sel[1]);
    drawChain(sel[0], sel[1]);
  }
  document.getElementById("result").innerHTML = html;
  D.nodes.forEach(n => n.badge.textContent = n.tags.join(", "));
}
const tb = document.getElementById("cls");
tb.innerHTML = "<tr><th>Type</th><th>Order</th><th>Count</th><th>Normal</th><th>Presentation</th></tr>";
D.classes.forEach(c => { const r = tb.insertRow();
  r.innerHTML = `<td>${c.name}</td><td>${c.order}</td><td>${c.size}</td><td>${c.normal ? "yes" : "no"}</td><td>${c.pres}</td>`; });
update();
</script></body></html>
"""


def chain_data(subs, ids, op_of, primes):
    """For every pair K < H of subgroups: index, shortest subnormal chain K = K_0 < K_1 < ... < K_s = H with
    cyclic quotients (K_{i-1} normal in K_i, K_i/K_{i-1} cyclic), shortest p-subnormal tower (index-p steps)
    for each prime p | [H:K] with O^p(H) <= K, and (G abelian) the p-ranks of H/K."""
    from collections import deque
    n = len(next(iter(next(iter(subs)))))
    ident = tuple(range(n))
    G = max(subs, key=len)
    G_abelian = all(compose(a, b) == compose(b, a) for a in G for b in G)
    lst = sorted(subs, key=lambda H: ids[H])

    def pw(g, k):
        r = ident
        for _ in range(k):
            r = compose(r, g)
        return r

    def step(Nn, L):                       # (normal?, quotient cyclic?) for N < L
        if any(conj_subgroup(Nn, h) != Nn for h in L):
            return None
        idx = len(L) // len(Nn)
        for g in L:
            x, m = g, 1
            while x not in Nn:
                x = compose(x, g)
                m += 1
            if m == idx:
                return idx, True
        return idx, False
    down = {}                              # L -> list of (N, index, cyclic) with N normal in L
    for L in lst:
        d = []
        for Nn in lst:
            if len(Nn) < len(L) and len(L) % len(Nn) == 0 and Nn < L:
                r = step(Nn, L)
                if r:
                    d.append((Nn, r[0], r[1]))
        down[L] = d

    def bfs(H, cond):
        par, dist, dq = {H: None}, {H: 0}, {}
        dd = deque([H])
        while dd:
            L = dd.popleft()
            for Nn, idx, cyc in down[L]:
                if cond(idx, cyc) and Nn not in dist:
                    dist[Nn] = dist[L] + 1
                    par[Nn] = L
                    dq[Nn] = idx
                    dd.append(Nn)
        return par, dq

    def path(par, dq, K):                  # K = K_0 < ... < H
        ch, qs, cur = [K], [], K
        while par[cur] is not None:
            qs.append(dq[cur])
            cur = par[cur]
            ch.append(cur)
        return [ids[x] for x in ch], qs
    pairs = {}
    for H in lst:
        parc, dqc = bfs(H, lambda idx, cyc: cyc)
        parp = {p: bfs(H, lambda idx, cyc, p=p: idx == p) for p in primes}
        for K in lst:
            if not (len(K) < len(H) and K < H):
                continue
            index = len(H) // len(K)
            rec = dict(i=index)
            if K in parc:
                rec["c"], rec["cq"] = path(parc, dqc, K)
            pin = {}
            for p in primes:
                m, e = index, 0
                while m % p == 0:
                    m //= p
                    e += 1
                if e and m == 1:
                    pin[p] = e                      # index is the prime power p^e
            for p, e in pin.items():
                rec["lp"] = [p, e]
                rec["psub"] = op_of(H, p) <= K
                if K in parp[p][0]:
                    rec["pc"], rec["pq"] = path(parp[p][0], parp[p][1], K)
            if G_abelian:
                rk = {}
                for p in primes:
                    if index % p == 0:
                        Hp = closure(list(K) + [pw(h, p) for h in H], n)
                        e, m = 0, len(H) // len(Hp)
                        while m % p == 0:
                            m //= p
                            e += 1
                        rk[str(p)] = e
                rec["rk"] = rk
            pairs[f"{ids[K]},{ids[H]}"] = rec
    ranks = {}
    if G_abelian:
        for p in primes:
            Gp = closure([pw(g, p) for g in G], n)
            e, m = 0, len(G) // len(Gp)
            while m % p == 0:
                m //= p
                e += 1
            ranks[str(p)] = e
    return pairs, G_abelian, ranks

def write_html(path, label, subs, classes, edges, cdata, gens_of, elabel, full, op_of, primes,
               colors=None):
    import json
    from matplotlib.colors import to_hex
    cls_of, rank, order = layout_order(subs, classes, edges)
    ids = {H: i for i, H in enumerate(sorted(subs, key=lambda H: (len(H), sorted(H))))}
    cmap = plt.get_cmap("tab20")
    nodes = [None] * len(ids)
    for H, i in ids.items():
        k = cls_of[H]
        g = gens_of.get(H) or ()
        gl = ", ".join(elabel(x, "uni") for x in g) if g else "1"
        name = uni_name(cdata[k]["name"])
        lines = [f"{name}", f"\u27e8{gl}\u27e9"] if full else [f"{len(H)}"]
        w = max(len(t) for t in lines) * 7.2 + 18
        nodes[i] = dict(id=i, cls=k, name=name, order=len(H), gens=gl, normal=len(classes[k]) == 1,
                        lines=lines, w=w, h=22 + 15 * (len(lines) - 1), color=(colors[k] if colors else to_hex(cmap(k % 20))),
                        tcolor=(text_on(colors[k]) if colors else "#000000"))
    maxw = max(n["w"] for n in nodes)
    slot = maxw + 26
    R = len(order)
    widest = max(len(v) for v in order.values())
    W = max(900, widest * slot + 60)
    dy = 105
    Hgt = (R - 1) * dy + 100
    for r, Hs in order.items():
        for j, H in enumerate(Hs):
            nd = nodes[ids[H]]
            nd["x"] = round(W / 2 + (j - (len(Hs) - 1) / 2) * slot, 1)
            nd["y"] = round(50 + (R - 1 - r) * dy, 1)
    cl = []
    for k, info in enumerate(cdata):
        pres = "&ndash;"
        if info["rels"] is not None and info["xs"]:
            xs = info["xs"]
            rl = ", ".join(fmt_relation(r, xs, "uni") for r in info["rels"])
            pres = f"&#10216;{', '.join(xs)} | {rl}&#10217;"
        elif info["order"] == 1:
            pres = "trivial group"
        cl.append(dict(idx=k, name=uni_name(info["name"]), order=info["order"], size=info["size"],
                       normal=info["normal"], pres=pres))
    op = {p: [ids[op_of(H, p)] for H in sorted(subs, key=lambda H: ids[H])] for p in primes}
    pairs, g_ab, ranks = chain_data(subs, ids, op_of, primes)
    data = dict(W=W, H=Hgt, nodes=nodes, edges=[[ids[a], ids[b]] for a, b in edges],
                classes=cl, primes=primes, op={str(p): v for p, v in op.items()},
                pairs=pairs, abelian=g_ab, ranks=ranks)
    html = (HTML_TEMPLATE.replace("__TITLE__", label.replace("&", "&amp;").replace("<", "&lt;"))
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Interactive view saved: {path}")

# =====================================================================
#  Spec A(G) of the Burnside ring (Dress)
# =====================================================================

def class_palette(m):
    """m pairwise different colours (one per conjugacy class), as hex strings."""
    import colorsys
    from matplotlib.colors import to_hex
    levels = [(0.55, 0.95), (0.80, 0.82), (0.32, 0.98), (0.92, 0.68)]
    phi = 0.6180339887498949
    cols = []
    for i in range(m):
        s_, v_ = levels[(i // 7) % len(levels)]
        cols.append(to_hex(colorsys.hsv_to_rgb((0.02 + i * phi) % 1.0, s_, v_)))
    return cols

def text_on(hexcol):
    """black or white label colour, whichever is readable on the given hex background"""
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return "#000000" if 0.299 * r + 0.587 * g + 0.114 * b > 135 else "#ffffff"

def first_primes(k):
    out, c = [], 2
    while len(out) < k:
        if all(c % q for q in range(2, int(c ** 0.5) + 1)):
            out.append(c)
        c += 1
    return out

def is_perfect(H, n):
    ident = tuple(range(n))
    comm = {compose(compose(a, b), compose(inverse(a), inverse(b))) for a in H for b in H}
    comm.discard(ident)
    return closure(list(comm), n) == H if comm else len(H) == 1

def spec_structure(m, op_class, primes):
    """Dress: closed point p(H,p) = p(K,p)  <=>  O^p(H) ~ O^p(K).
    op_class(k, p) = index of the class of O^p(representative of class k).
    Returns groups[p] = {index of the p-perfect class: [classes whose closed point it is]}."""
    groups = {}
    for p in primes:
        g = defaultdict(list)
        for k in range(m):
            g[op_class(k, p)].append(k)
        groups[p] = dict(g)
    return groups

def draw_spec(out, label, names, colors, shown, groups, hidden, divides, ncomp):
    """Spec A(G): one row = one copy of Spec Z (one conjugacy class of subgroups).
    Dashed = generic point p(H,0), solid = closed points p(H,p), pie slices = point shared by
    several copies, arrow a -> b: prime ideal a is contained in b."""
    from matplotlib.patches import Circle, Wedge, FancyArrowPatch
    from matplotlib.colors import to_rgb
    m = len(names)
    row_h, R = 1.08, 0.19
    x_lab, x_g, dx = 0.25, 3.0, 1.85
    xs = {p: x_g + dx * (j + 1) for j, p in enumerate(shown)}
    x_e = x_g + dx * (len(shown) + 1)
    W = max(x_e + 1.4, 17.5)
    top, bottom = 2.5, 4.0
    Ht = top + (m - 1) * row_h + bottom
    fig = plt.figure(figsize=(W, Ht))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, Ht)
    ax.axis("off")
    y_of = lambda k: Ht - top - k * row_h
    pt = 72.0                                     # 1 data unit = 1 inch = 72 pt

    def dark(c, f=0.55):
        r, g, b = to_rgb(c)
        return (r * f, g * f, b * f)

    # header
    ax.text(x_g, Ht - 0.95, "generic points", ha="center", fontsize=11, fontweight="bold")
    ax.text(x_g, Ht - 1.35, r"$\mathfrak{p}(H,0)$", ha="center", fontsize=12)
    for p in shown:
        ax.text(xs[p], Ht - 0.95, f"$p={p}$", ha="center", fontsize=12, fontweight="bold")
        ax.text(xs[p], Ht - 1.35, r"$\mathfrak{p}(H,%d)$" % p, ha="center", fontsize=11)
        ax.text(xs[p], Ht - 1.67, ("$p\\mid |G|$" if p in divides else "$p\\nmid |G|$"),
                ha="center", fontsize=9, color="0.35")
    ax.text(x_e, Ht - 0.95, r"$p>%d$" % max(shown), ha="center", fontsize=12,
            fontweight="bold")
    ax.text(x_e, Ht - 1.35, "all further primes", ha="center", fontsize=9, color="0.35")

    # row labels
    for k in range(m):
        ax.text(x_lab, y_of(k), f"${tex_name(names[k])}$", ha="left", va="center",
                fontsize=12)
    shrink = (R + 0.02) * pt

    def arrow(p0, p1, color, rad, ls="-", z=2):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, lw=1.35,
                                     color=color, linestyle=ls, shrinkA=shrink, shrinkB=shrink,
                                     connectionstyle=f"arc3,rad={rad}", zorder=z))

    for j, p in enumerate(shown):
        for kk, members in groups[p].items():           # kk = the p-perfect class
            for k in members:
                if k == kk:                              # arrow inside its own row
                    L = xs[p] - x_g
                    h = 0.10 + 0.075 * j
                    arrow((x_g, y_of(k)), (xs[p], y_of(k)), dark(colors[k]), -2 * h / L)
                else:                                    # arrow to the shared point
                    arrow((x_g, y_of(k)), (xs[p], y_of(kk)), dark(colors[k]), -0.05)
    for k in range(m):                                   # column "further primes"
        y = y_of(k)
        L = x_e - 0.1 - x_g
        h = 0.10 + 0.075 * len(shown)
        ax.add_patch(FancyArrowPatch((x_g, y), (x_e - 0.12, y), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.35, color=dark(colors[k]), linestyle=":",
                                     shrinkA=shrink, shrinkB=R * pt * 0.75,
                                     connectionstyle=f"arc3,rad={-2 * h / L}", zorder=2))
        ax.add_patch(Circle((x_e - 0.12, y), R * 0.75, fc=colors[k], ec="0.45", lw=1.3,
                            alpha=0.45, zorder=3))
        ax.text(x_e + 0.28, y, "\u22ef", ha="left", va="center", fontsize=16, color="0.3")

    # nodes
    for k in range(m):                                   # generic points: dashed outline
        ax.add_patch(Circle((x_g, y_of(k)), R, fc=colors[k], ec="black", lw=1.9,
                            linestyle=(0, (3, 2)), zorder=4))
    for p in shown:                                      # closed points: solid outline
        for kk, members in groups[p].items():
            x, y = xs[p], y_of(kk)
            if len(members) == 1:
                ax.add_patch(Circle((x, y), R, fc=colors[kk], ec="black", lw=1.9, zorder=4))
            else:
                r2 = R * 1.18
                ang = 360.0 / len(members)
                for i, k in enumerate(members):
                    ax.add_patch(Wedge((x, y), r2, 90 + i * ang, 90 + (i + 1) * ang,
                                       fc=colors[k], ec="none", zorder=4))
                ax.add_patch(Circle((x, y), r2, fc="none", ec="black", lw=1.9, zorder=5))
                ax.text(x + r2 + 0.07, y + 0.02, f"\u00d7{len(members)}", ha="left", va="center",
                        fontsize=9, color="0.25")

    # legend
    yy = bottom - 0.95
    x0 = 0.4

    def lg_circle(x, kind):
        if kind == "gen":
            ax.add_patch(Circle((x, yy), R, fc="0.85", ec="black", lw=1.9, linestyle=(0, (3, 2))))
        elif kind == "closed":
            ax.add_patch(Circle((x, yy), R, fc="0.85", ec="black", lw=1.9))
        else:
            for i, c in enumerate(("#e57373", "#64b5f6", "#81c784")):
                ax.add_patch(Wedge((x, yy), R * 1.18, 90 + i * 120, 90 + (i + 1) * 120,
                                   fc=c, ec="none"))
            ax.add_patch(Circle((x, yy), R * 1.18, fc="none", ec="black", lw=1.9))
    lg_circle(x0, "gen")
    ax.text(x0 + 0.35, yy, r"generic point $\mathfrak{p}(H,0)$ (dashed)", va="center", fontsize=10)
    lg_circle(x0 + 4.4, "closed")
    ax.text(x0 + 4.75, yy, r"closed point $\mathfrak{p}(H,p)$ (solid)", va="center", fontsize=10)
    lg_circle(x0 + 8.6, "pie")
    ax.text(x0 + 9.0, yy, "closed point shared by several copies", va="center", fontsize=10)
    ax.add_patch(FancyArrowPatch((x0 + 13.2, yy), (x0 + 14.0, yy), arrowstyle="-|>",
                                 mutation_scale=11, lw=1.35, color="0.3"))
    ax.text(x0 + 14.15, yy, r"inclusion $\mathfrak{a}\subset\mathfrak{b}$", va="center", fontsize=10)
    note = [
        r"Each row is one copy of Spec $\mathbb{Z}$ for a conjugacy class $[H]$ of subgroups; its colour is the colour of $[H]$ in the subgroup lattice.",
        r"Dress: $\mathfrak{p}(H,p)=\mathfrak{p}(K,p)$ iff $O^p(H)\sim_G O^p(K)$. Such a closed point is drawn once, in the row of the class of $O^p(H)$ ($\times m$ = shared by $m$ copies).",
        r"No other inclusions occur: generic points are pairwise incomparable, closed points are maximal. Only the first %d primes are drawn." % len(shown),
        r"For every prime $p\nmid |G|$ we have $O^p(H)=H$: the closed points of different copies are pairwise distinct (dotted arrows to $\cdots$).",
    ]
    if hidden:
        note.append("Warning: the primes " + ", ".join(map(str, hidden)) +
                    r" divide $|G|$ but are not drawn, so identifications at these primes are hidden (use --spec-primes).")
    note.append(f"Spec A(G) has {m} irreducible components and {ncomp} connected component(s) "
                r"(= number of conjugacy classes of perfect subgroups).")
    for i, t in enumerate(note):
        ax.text(0.4, yy - 0.7 - i * 0.36, t, ha="left", va="center", fontsize=9.5,
                color="#8b0000" if t.startswith("Warning") else "0.15")
    ax.text(W / 2, Ht - 0.35, f"Spec A(G) of the Burnside ring, G = {label}", ha="center",
            va="center", fontsize=15, fontweight="bold")
    fig.savefig(out, dpi=150)
    print(f"Spec A(G) diagram saved: {out}")

SPEC_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Spec A(G) __TITLE__</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:14px;color:#222}
 h1{font-size:19px;margin:0 0 6px} h2{font-size:15px;margin:14px 0 4px}
 #bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0;padding:7px 10px;background:#f3f5f8;
   border:1px solid #d5dbe3;border-radius:6px}
 #bar button,#bar input{font-size:14px;padding:3px 9px} #bar input{width:64px}
 .hint{color:#555;font-size:13px}
 #view{border:1px solid #cfd6df;border-radius:6px;background:#fff;height:74vh;position:relative;overflow:hidden}
 svg{width:100%;height:100%;display:block;touch-action:none;cursor:grab} svg.panning{cursor:grabbing}
 .node{cursor:move} .arrow{fill:none;stroke-linecap:round}
 svg.dim .arrow:not(.hl){opacity:.07} svg.dim .node:not(.hl){opacity:.22}
 svg text{font-family:Segoe UI,"Segoe UI Symbol","Cambria Math",Arial,sans-serif;pointer-events:none}
 .legend span{display:inline-block;margin-right:16px;font-size:13px;vertical-align:middle}
 .notes{font-size:13px;line-height:1.5;color:#333;max-width:1100px}
</style></head><body>
<h1>Spec A(G) of the Burnside ring, G = __TITLE__ &nbsp;<span class="hint">(Dress)</span></h1>
<div id="bar">
 <button id="zin">Zoom +</button><button id="zout">Zoom &minus;</button>
 <button id="fit">Fit first <span id="nfit">5</span> primes</button>
 <label>show first <input id="np" type="number" min="1" max="200" value="5"> primes</label>
 <button id="go">Go</button>
 <button id="reset">Reset layout</button>
 <span class="hint">Drag points &middot; drag background to pan &middot; mouse wheel zooms (zoom out = more primes appear) &middot; hover = highlight copy</span>
</div>
<div id="view"><svg id="svg"></svg></div>
<div class="legend" style="margin-top:8px">
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="7" fill="#ddd" stroke="#000" stroke-width="2" stroke-dasharray="3 2"/></svg> generic point <span class="pf">&#120109;</span>(H,0) (dashed)</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="7" fill="#ddd" stroke="#000" stroke-width="2"/></svg> closed point <span class="pf">&#120109;</span>(H,p) (solid)</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="8" fill="#e57373" stroke="none"/><path d="M13,9 L13,1 A8,8 0 0 1 20.9,10.4 Z" fill="#64b5f6"/><path d="M13,9 L20.9,10.4 A8,8 0 0 1 8,15.5 Z" fill="#81c784"/><circle cx="13" cy="9" r="8" fill="none" stroke="#000" stroke-width="2"/></svg> closed point shared by several copies (pie, &times;m)</span>
 <span>arrow a &rarr; b: prime ideal a &sub; b</span>
</div>
<div class="notes">
<h2>Reading the picture</h2>
Each row is one copy of Spec &#8484;, one per conjugacy class [H] of subgroups of G; its colour is the colour of [H] in the subgroup lattice.
Dress: <span class="pf">&#120109;</span>(H,0) = <span class="pf">&#120109;</span>(K,0) iff H ~<sub>G</sub> K; <span class="pf">&#120109;</span>(H,p) = <span class="pf">&#120109;</span>(K,p) iff O<sup>p</sup>(H) ~<sub>G</sub> O<sup>p</sup>(K).
Such a closed point is drawn once, in the row of the class of O<sup>p</sup>(H), as a pie chart in the colours of all copies meeting there (&times;m = shared by m copies).
No other inclusions occur: generic points are pairwise incomparable, closed points are maximal.
Columns for primes p with p &nmid; |G| = __ORDER__ are always pairwise distinct: O<sup>p</sup>(H) = H.
The columns are generated on demand (up to the 200th prime, 1223); the dotted arrows lead to &ldquo;&hellip;&rdquo;, the remaining primes.
Primes dividing |G|: __GPRIMES__. Spec A(G) has __M__ irreducible components and __NCOMP__ connected component(s) (= number of conjugacy classes of perfect subgroups: __NPERF__).
</div>
<script>
(function(){
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const ROW = 74, DX = 118, XG = 250, Y0 = 130, R = 17, MAXP = 200;
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag);
  for(const k in attrs) e.setAttribute(k, attrs[k]); if(parent) parent.appendChild(e); return e; }
function dark(hex, f){ const c = [1,3,5].map(i => Math.round(parseInt(hex.substr(i,2),16)*f));
  return "rgb(" + c.join(",") + ")"; }
// Fraktur p if the font has it, otherwise a plain p
const PF = (function(){ try{ const c = document.createElement("canvas").getContext("2d");
  c.font = '16px "Segoe UI Symbol","Cambria Math","STIX Two Math","Noto Sans Math",sans-serif';
  return Math.abs(c.measureText("\u{1D52D}").width - c.measureText("\u{10FFFF}").width) > 0.01 ? "\u{1D52D}" : "p";
  }catch(e){ return "\u{1D52D}"; } })();
if(document.querySelectorAll) document.querySelectorAll(".pf").forEach(e => { e.textContent = PF; });
const PR = []; (function(){ const lim = 2000, s = new Uint8Array(lim+1);
  for(let i=2;i<=lim;i++){ if(!s[i]){ PR.push(i); for(let j=i*i;j<=lim;j+=i) s[j]=1; } } })();

const svg = document.getElementById("svg");
const defs = el("defs", {}, svg);
const world = el("g", {}, svg);
const gHead = el("g", {}, world), gArr = el("g", {}, world), gTail = el("g", {}, world), gNode = el("g", {}, world);
D.colors.forEach((c,k) => { const mk = el("marker", {id:"ah"+k, markerWidth:11, markerHeight:11, refX:9, refY:5.5,
    orient:"auto", markerUnits:"userSpaceOnUse"}, defs);
  el("path", {d:"M0,0.5 L10,5.5 L0,10.5 z", fill:dark(c,0.55)}, mk); });

const view = {tx:0, ty:0, s:1};
function applyView(){ world.setAttribute("transform", `translate(${view.tx},${view.ty}) scale(${view.s})`); }
function rect(){ return svg.getBoundingClientRect(); }
function toWorld(e){ const r = rect(); return {x:(e.clientX-r.left-view.tx)/view.s, y:(e.clientY-r.top-view.ty)/view.s}; }

const m = D.m, gens = [], tails = [], cols = [], allArrows = [], allClosed = [];
let built = 0, shown = 0, tailX = 0, fitS = 1;
const colG = [];

function arrowPath(a, b, bend, r1, r2){
  const dx=b.x-a.x, dy=b.y-a.y, L=Math.hypot(dx,dy)||1;
  const cx=(a.x+b.x)/2 + dy/L*bend, cy=(a.y+b.y)/2 - dx/L*bend;
  const u1x=cx-a.x, u1y=cy-a.y, l1=Math.hypot(u1x,u1y)||1;
  const u2x=b.x-cx, u2y=b.y-cy, l2=Math.hypot(u2x,u2y)||1;
  const sx=a.x+u1x/l1*(r1+2), sy=a.y+u1y/l1*(r1+2), ex=b.x-u2x/l2*(r2+3), ey=b.y-u2y/l2*(r2+3);
  return `M${sx.toFixed(1)},${sy.toFixed(1)} Q${cx.toFixed(1)},${cy.toFixed(1)} ${ex.toFixed(1)},${ey.toFixed(1)}`;
}
function updateArrow(A){
  const L = Math.hypot(A.b.x-A.a.x, A.b.y-A.a.y);
  const bend = A.self ? Math.min(8 + 5*A.j, 46) : (A.tail ? Math.min(8 + 5*shown, 46) : 0.07*L);
  A.el.setAttribute("d", arrowPath(A.a, A.b, bend, A.a.r, A.b.r));
}
function addArrow(a, b, k, j, self, tail, parent){
  const path = el("path", {class:"arrow", fill:"none", "stroke-linecap":"round", stroke:dark(D.colors[k],0.55),
    "stroke-width":1.8, "marker-end":`url(#ah${k})`, opacity: tail ? 0.8 : 0.95}, parent || gArr);
  if(tail) path.setAttribute("stroke-dasharray", "1.5 5");
  const A = {a, b, k, j, self, tail, el:path};
  a.arrows.push(A); b.arrows.push(A); allArrows.push(A); updateArrow(A); return A;
}
function setPos(nd, x, y){ nd.x = x; nd.y = y; nd.g.setAttribute("transform", `translate(${x},${y})`);
  nd.arrows.forEach(updateArrow); }

function wedges(g, members, r){
  const n = members.length;
  members.forEach((k,i) => { const a0 = (-90 + i*360/n)*Math.PI/180, a1 = (-90 + (i+1)*360/n)*Math.PI/180;
    el("path", {d:`M0,0 L${(r*Math.cos(a0)).toFixed(2)},${(r*Math.sin(a0)).toFixed(2)} A${r},${r} 0 0 1 ${(r*Math.cos(a1)).toFixed(2)},${(r*Math.sin(a1)).toFixed(2)} Z`,
      fill:D.colors[k]}, g); });
}
function makeNode(kind, x, y, extra, parent){
  const g = el("g", {class:"node", transform:`translate(${x},${y})`}, parent || gNode);
  const nd = Object.assign({kind, x, y, x0:x, y0:y, g, arrows:[], r:R}, extra);
  g.addEventListener("pointerdown", e => startDrag(e, nd));
  g.addEventListener("pointerenter", () => highlight(nd, true));
  g.addEventListener("pointerleave", () => highlight(nd, false));
  return nd;
}
function makeGeneric(k){
  const nd = makeNode("gen", XG, Y0 + k*ROW, {k});
  el("circle", {r:R, fill:D.colors[k], stroke:"#000", "stroke-width":2.4, "stroke-dasharray":"5 3"}, nd.g);
  const t = el("text", {x:-(R+10), y:5, "text-anchor":"end", "font-size":15, fill:"#222"}, nd.g);
  t.textContent = `${D.names[k]}`;
  const ti = el("title", {}, nd.g); ti.textContent = `${D.names[k]}: generic point of the copy of Spec Z (dashed)`;
  return nd;
}
function makeClosed(x, y, members, t, j, p, parent){
  const r = members.length > 1 ? R*1.18 : R;
  const nd = makeNode("closed", x, y, {members, t, j, p, r}, parent);
  if(members.length === 1) el("circle", {r:R, fill:D.colors[members[0]]}, nd.g); else wedges(nd.g, members, r);
  el("circle", {r, fill:"none", stroke:"#000", "stroke-width":2.4}, nd.g);
  if(members.length > 1){ const tx = el("text", {x:r+6, y:5, "font-size":12, fill:"#444"}, nd.g); tx.textContent = "\u00d7" + members.length; }
  const ti = el("title", {}, nd.g);
  ti.textContent = `closed point p(K,${p}) with K in ${D.names[t]}` +
    (members.length > 1 ? `\nshared by copies: ` + members.map(k => `${D.names[k]}`).join(", ") : "");
  allClosed.push(nd);
  return nd;
}

function buildColumn(j){
  const p = PR[j], x = XG + DX*(j+1), tg = D.tg[p];
  const groups = new Map();
  for(let k=0;k<m;k++){ const t = tg ? tg[k] : k; if(!groups.has(t)) groups.set(t, []); groups.get(t).push(k); }
  const dv = tg !== undefined;
  const gh = el("g", {}, gHead), ga = el("g", {}, gArr), gn = el("g", {}, gNode);
  colG.push({gh, ga, gn});
  const h1 = el("text", {x, y:Y0-72, "text-anchor":"middle", "font-size":16, "font-weight":dv?700:400}, gh); h1.textContent = "p = " + p;
  const h2 = el("text", {x, y:Y0-52, "text-anchor":"middle", "font-size":13}, gh); h2.textContent = PF + "(H," + p + ")";
  const h3 = el("text", {x, y:Y0-36, "text-anchor":"middle", "font-size":11, fill:"#666"}, gh); h3.textContent = dv ? "p | |G|" : "p \u2224 |G|";
  const col = new Map();
  groups.forEach((mem, t) => col.set(t, makeClosed(x, Y0 + t*ROW, mem, t, j, p, gn)));
  for(let k=0;k<m;k++){ const t = tg ? tg[k] : k; addArrow(gens[k], col.get(t), k, j, t === k, false, ga); }
  cols.push(col); built++;
}
let tailHead = null;
function placeTail(){
  tailX = XG + DX*(shown + 0.9);
  for(let k=0;k<m;k++){
    if(!tails[k]){
      const nd = makeNode("tail", tailX, Y0 + k*ROW, {k, r:R*0.75, fixed:true});
      el("circle", {r:R*0.75, fill:D.colors[k], "fill-opacity":0.45, stroke:"#888", "stroke-width":1.5}, nd.g);
      const t = el("text", {x:R+4, y:6, "font-size":20, fill:"#555"}, nd.g); t.textContent = "\u22ef";
      nd.g.style.cursor = "default";
      tails[k] = nd; addArrow(gens[k], nd, k, 0, false, true);
    }
    tails[k].x0 = tailX; setPos(tails[k], tailX, Y0 + k*ROW);
  }
  if(!tailHead) tailHead = el("text", {"text-anchor":"middle", "font-size":14, fill:"#555"}, gHead);
  tailHead.setAttribute("x", tailX); tailHead.setAttribute("y", Y0-60); tailHead.textContent = "further primes";
}
function setShown(n){ n = Math.min(MAXP, Math.max(1, n));
  while(built < n) buildColumn(built);
  shown = n;
  colG.forEach((c, j) => [c.gh, c.ga, c.gn].forEach(g => g.setAttribute("display", j < n ? "inline" : "none")));
  placeTail(); }
function ensureColumns(n){ setShown(Math.max(shown, Math.min(MAXP, n))); }

// ---- dragging, panning, zooming
let drag = null, pan = null;
function startDrag(e, nd){
  if(nd.fixed || e.button > 0) return;
  e.stopPropagation(); const w = toWorld(e);
  drag = {nd, ox:w.x-nd.x, oy:w.y-nd.y};
  if(nd.g.setPointerCapture) try{ nd.g.setPointerCapture(e.pointerId); }catch(_){}
}
svg.addEventListener("pointerdown", e => { if(drag || e.button > 0) return;
  pan = {x:e.clientX, y:e.clientY, tx:view.tx, ty:view.ty}; svg.classList.add("panning"); });
window.addEventListener("pointermove", e => {
  if(drag){ const w = toWorld(e); setPos(drag.nd, w.x-drag.ox, w.y-drag.oy); }
  else if(pan){ view.tx = pan.tx + e.clientX - pan.x; view.ty = pan.ty + e.clientY - pan.y; applyView(); autoExtend(); }
});
window.addEventListener("pointerup", () => { drag = null; pan = null; svg.classList.remove("panning"); });
function zoomAt(mx, my, f){
  const s2 = Math.min(5, Math.max(0.02, view.s*f)), r = s2/view.s;
  view.tx = mx - (mx-view.tx)*r; view.ty = my - (my-view.ty)*r; view.s = s2; applyView(); autoExtend();
}
svg.addEventListener("wheel", e => { e.preventDefault(); const r = rect();
  zoomAt(e.clientX-r.left, e.clientY-r.top, Math.exp(-e.deltaY*0.0016)); }, {passive:false});
function autoExtend(){ if(view.s >= fitS*0.98) return;      // only when zoomed out: more primes appear
  const r = rect(); const xr = (r.width - view.tx)/view.s;
  const need = Math.ceil((xr - XG)/DX) + 1; if(need > shown) setShown(need); }
function fit(nc){
  setShown(nc);
  const r = rect(), x0 = XG-270, x1 = tailX+70, y0 = Y0-100, y1 = Y0+(m-1)*ROW+60;
  const s = Math.min(r.width/(x1-x0), r.height/(y1-y0), 1.3);
  view.s = s; fitS = s; view.tx = -x0*s + (r.width-(x1-x0)*s)/2; view.ty = -y0*s + (r.height-(y1-y0)*s)/2; applyView();
}
function resetLayout(){ gens.forEach(n => setPos(n, n.x0, n.y0)); allClosed.forEach(n => setPos(n, n.x0, n.y0));
  tails.forEach(n => setPos(n, tailX, n.y0)); }

// ---- highlighting of one copy / one closed point
function highlight(nd, on){
  if(drag && on) return;
  const hl = [];
  if(nd.kind === "gen" || nd.kind === "tail"){
    allArrows.forEach(A => { if(A.k === nd.k){ hl.push(A.el, A.b.g); } }); hl.push(gens[nd.k].g);
  } else if(nd.kind === "closed"){
    nd.arrows.forEach(A => hl.push(A.el, A.a.g)); hl.push(nd.g);
  }
  hl.forEach(x => on ? x.classList.add("hl") : x.classList.remove("hl"));
  if(on) svg.classList.add("dim"); else svg.classList.remove("dim");
}

// ---- controls
document.getElementById("zin").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1.3); });
document.getElementById("zout").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1/1.3); });
document.getElementById("fit").addEventListener("click", () => fit(D.init));
document.getElementById("go").addEventListener("click", () => { const v = Math.min(MAXP, Math.max(1, parseInt(document.getElementById("np").value) || 5)); fit(v); });
document.getElementById("reset").addEventListener("click", resetLayout);
document.getElementById("nfit").textContent = D.init;
document.getElementById("np").value = D.init;

for(let k=0;k<m;k++) gens.push(makeGeneric(k));
fit(D.init);
window.__spec = {view, gens, cols, tails, allArrows, ensureColumns, fit, zoomAt, resetLayout,
  get built(){return built;}, get shown(){return shown;}, get fitS(){return fitS;}, colG};
})();
</script></body></html>
"""

def write_spec_html(path, label, names, colors, plist, tg, order, ncomp, nperf, init_primes):
    """Interactive Spec A(G): draggable points, pan/zoom, columns for more primes appear on demand."""
    import json
    data = dict(m=len(names), names=[uni_name(nm) for nm in names], colors=colors,
                tg={str(p): v for p, v in tg.items()}, init=max(1, min(200, init_primes)))
    html = (SPEC_HTML_TEMPLATE
            .replace("__TITLE__", label.replace("&", "&amp;").replace("<", "&lt;"))
            .replace("__ORDER__", str(order))
            .replace("__GPRIMES__", ", ".join(map(str, plist)) or "none")
            .replace("__M__", str(len(names))).replace("__NCOMP__", str(ncomp))
            .replace("__NPERF__", str(nperf))
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Interactive Spec A(G) saved: {path}")

COMBINED_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Subgroup lattice and Spec A(G): __TITLE__</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:12px;color:#222}
 h1{font-size:19px;margin:0 0 6px} h2{font-size:15px;margin:14px 0 4px}
 #bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0;padding:7px 10px;background:#f3f5f8;
   border:1px solid #d5dbe3;border-radius:6px}
 #bar button,#bar input,#bar select{font-size:14px;padding:3px 9px} #bar input{width:60px}
 .hint{color:#555;font-size:13px}
 #result{min-height:3.4em;margin:6px 0;padding:8px 12px;border:1px solid #d5dbe3;border-radius:6px;background:#fff;line-height:1.5}
 #result .yes{color:#0a7d2a;font-weight:700} #result .no{color:#b3261e;font-weight:700}
 #view{border:1px solid #cfd6df;border-radius:6px;background:#fff;height:70vh;position:relative;overflow:hidden}
 svg{width:100%;height:100%;display:block;touch-action:none;cursor:grab} svg.panning{cursor:grabbing}
 .lnode,.snode,.callout{cursor:move} .arrow{fill:none;stroke-linecap:round} .arrow.sel{stroke-width:4px;opacity:1}
 svg.dim .arrow:not(.hl):not(.sel){opacity:.07} svg.dim .snode:not(.hl){opacity:.22}
 svg.ldim .lnode:not(.lhl){opacity:.28}
 svg text{font-family:Segoe UI,"Segoe UI Symbol","Cambria Math",Arial,sans-serif;pointer-events:none}
 .legend span{display:inline-block;margin-right:16px;font-size:13px;vertical-align:middle}
 .notes{font-size:13px;line-height:1.5;color:#333;max-width:1150px}
 table{border-collapse:collapse;font-size:13px} td,th{border:1px solid #ccc;padding:3px 8px;text-align:left}
</style></head><body>
<h1>Subgroup lattice and Spec A(G), G = __TITLE__</h1>
<div id="bar">
 <label>Prime <b>p</b>: <select id="psel"></select></label>
 <button id="clear">Clear selection</button>
 <button id="zin">Zoom +</button><button id="zout">Zoom &minus;</button>
 <button id="fit">Fit all</button>
 <label>show first <input id="np" type="number" min="1" max="200" value="5"> primes</label><button id="go">Go</button>
 <button id="reset">Reset layout</button>
</div>
<div class="hint">Click two subgroups in the lattice to test whether their p-perfect normal subgroups O<sup>p</sup>(H) are conjugate; the resulting point of Spec A(G) is marked.
 Drag any point (lattice, Spec, text boxes) &middot; drag background to pan &middot; mouse wheel zooms (zoom out = more primes appear).</div>
<div id="result"></div>
<div id="view"><svg id="svg"></svg></div>
<div class="legend" style="margin-top:8px">
 <span><svg width="26" height="18" style="display:inline;cursor:default"><rect x="2" y="3" width="22" height="12" rx="4" fill="#ddd" stroke="#000"/></svg> subgroup</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><rect x="2" y="3" width="22" height="12" fill="#ddd" stroke="#000" stroke-width="3"/></svg> normal subgroup</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="7" fill="#ddd" stroke="#000" stroke-width="2" stroke-dasharray="3 2"/></svg> generic point <span class="pf">&#120109;</span>(H,0) (dashed)</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="7" fill="#ddd" stroke="#000" stroke-width="2"/></svg> closed point <span class="pf">&#120109;</span>(H,p) (solid)</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="8" fill="#e57373"/><path d="M13,9 L13,1 A8,8 0 0 1 20.9,10.4 Z" fill="#64b5f6"/><path d="M13,9 L20.9,10.4 A8,8 0 0 1 8,15.5 Z" fill="#81c784"/><circle cx="13" cy="9" r="8" fill="none" stroke="#000" stroke-width="2"/></svg> point shared by several copies (&times;m)</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><rect x="2" y="3" width="22" height="12" fill="none" stroke="#1565c0" stroke-width="3"/></svg> selected K, H</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><rect x="2" y="3" width="22" height="12" fill="none" stroke="#ef6c00" stroke-width="3" stroke-dasharray="4 2"/></svg> O<sup>p</sup>(H)</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="8" fill="none" stroke="#d4a000" stroke-width="3.5"/></svg> resulting point in Spec A(G)</span>
</div>
<div class="notes">
<h2>Reading the picture</h2>
Left: the subgroup lattice of G (colour = conjugacy class). Right: Spec A(G) of the Burnside ring (Dress): one copy of Spec &#8484; per conjugacy class [H] (a row), with generic point
<span class="pf">&#120109;</span>(H,0) and closed points <span class="pf">&#120109;</span>(H,p). Dress: <span class="pf">&#120109;</span>(H,0) = <span class="pf">&#120109;</span>(K,0) iff H ~<sub>G</sub> K;
<span class="pf">&#120109;</span>(H,p) = <span class="pf">&#120109;</span>(K,p) iff O<sup>p</sup>(H) ~<sub>G</sub> O<sup>p</sup>(K) &mdash; such a point is drawn once, in the row of the class of O<sup>p</sup>(H), as a pie chart in the colours of all copies meeting there.
Arrows are inclusions of prime ideals; there are no other inclusions. For p &nmid; |G| = __ORDER__ all closed points of different copies are distinct (O<sup>p</sup>(H) = H). Primes dividing |G|: __GPRIMES__.
O<sup>p</sup>(H) is the intersection of all normal subgroups of H of p-power index (computed as the subgroup generated by all elements of order prime to p).
Spec A(G) has __M__ irreducible components and __NCOMP__ connected component(s) (= number of conjugacy classes of perfect subgroups: __NPERF__).
<h2>Conjugacy classes of subgroups</h2><table id="cls"></table>
</div>
<script>
(function(){
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const ROW = 74, DX = 118, R = 17, MAXP = 200, Y0 = 130;
const SX = D.latW + 150, XG = SX + 250;
const SUPD = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079";
function sup(n){ return String(n).split("").map(c => SUPD[+c]).join(""); }
const SB = ["\u2081", "\u2082"];
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag);
  for(const k in attrs) e.setAttribute(k, attrs[k]); if(parent) parent.appendChild(e); return e; }
function clearEl(g){ while(g.firstChild) g.removeChild(g.firstChild); }
function dark(hex, f){ const c = [1,3,5].map(i => Math.round(parseInt(hex.substr(i,2),16)*f)); return "rgb(" + c.join(",") + ")"; }
const PF = (function(){ try{ const c = document.createElement("canvas").getContext("2d");
  c.font = '16px "Segoe UI Symbol","Cambria Math","STIX Two Math","Noto Sans Math",sans-serif';
  return Math.abs(c.measureText("\u{1D52D}").width - c.measureText("\u{10FFFF}").width) > 0.01 ? "\u{1D52D}" : "p";
  }catch(e){ return "\u{1D52D}"; } })();
if(document.querySelectorAll) document.querySelectorAll(".pf").forEach(e => { e.textContent = PF; });
const PR = []; (function(){ const lim = 2000, s = new Uint8Array(lim+1);
  for(let i=2;i<=lim;i++){ if(!s[i]){ PR.push(i); for(let j=i*i;j<=lim;j+=i) s[j]=1; } } })();

const svg = document.getElementById("svg");
const defs = el("defs", {}, svg);
const world = el("g", {}, svg);
const gLatE = el("g", {}, world), gLatN = el("g", {}, world), gHead = el("g", {}, world), gArr = el("g", {}, world),
      gTail = el("g", {}, world), gNode = el("g", {}, world), gOver = el("g", {}, world);
function marker(id, color, size){ const mk = el("marker", {id, markerWidth:size+2, markerHeight:size+2, refX:size-1, refY:(size+2)/2,
  orient:"auto", markerUnits:"userSpaceOnUse"}, defs); el("path", {d:`M0,0.5 L${size},${(size+2)/2} L0,${size+1.5} z`, fill:color}, mk); }
D.colors.forEach((c,k) => marker("ah"+k, dark(c,0.55), 10));
marker("aho", "#ef6c00", 12); marker("ahsel", "#a87900", 14);

const view = {tx:0, ty:0, s:1};
function applyView(){ world.setAttribute("transform", `translate(${view.tx},${view.ty}) scale(${view.s})`); }
function rect(){ return svg.getBoundingClientRect(); }
function toWorld(e){ const r = rect(); return {x:(e.clientX-r.left-view.tx)/view.s, y:(e.clientY-r.top-view.ty)/view.s}; }
function clipRect(cx, cy, hw, hh, dx, dy){ const t = Math.min(hw/(Math.abs(dx)||1e-9), hh/(Math.abs(dy)||1e-9)); return {x:cx+dx*t, y:cy+dy*t}; }

// ------------------------------------------------------------------ generic movement
let drag = null, pan = null;
function setPos(nd, x, y){ nd.x = x; nd.y = y; nd.g.setAttribute("transform", `translate(${x},${y})`);
  if(nd.arrows) nd.arrows.forEach(updateArrow); if(nd.edges) nd.edges.forEach(updateEdge);
  if(nd.callouts) nd.callouts.forEach(c => c.update()); if(nd.onMove) nd.onMove(); overlay.forEach(o => o.update()); }
function startDrag(e, nd, onClick){
  if(nd.fixed || e.button > 0) return;
  e.stopPropagation(); const w = toWorld(e);
  drag = {nd, ox:w.x-nd.x, oy:w.y-nd.y, sx:e.clientX, sy:e.clientY, moved:false, onClick};
  if(nd.g.setPointerCapture) try{ nd.g.setPointerCapture(e.pointerId); }catch(_){}
}
svg.addEventListener("pointerdown", e => { if(drag || e.button > 0) return;
  pan = {x:e.clientX, y:e.clientY, tx:view.tx, ty:view.ty}; svg.classList.add("panning"); });
window.addEventListener("pointermove", e => {
  if(drag){ if(Math.abs(e.clientX-drag.sx) + Math.abs(e.clientY-drag.sy) > 4) drag.moved = true;
    if(drag.moved){ const w = toWorld(e); setPos(drag.nd, w.x-drag.ox, w.y-drag.oy); } }
  else if(pan){ view.tx = pan.tx + e.clientX - pan.x; view.ty = pan.ty + e.clientY - pan.y; applyView(); autoExtend(); }
});
window.addEventListener("pointerup", () => { const d = drag; drag = null; pan = null; svg.classList.remove("panning");
  if(d && !d.moved && d.onClick) d.onClick(); });
function zoomAt(mx, my, f){ const s2 = Math.min(5, Math.max(0.02, view.s*f)), r = s2/view.s;
  view.tx = mx - (mx-view.tx)*r; view.ty = my - (my-view.ty)*r; view.s = s2; applyView(); autoExtend(); }
svg.addEventListener("wheel", e => { e.preventDefault(); const r = rect();
  zoomAt(e.clientX-r.left, e.clientY-r.top, Math.exp(-e.deltaY*0.0016)); }, {passive:false});

// ------------------------------------------------------------------ lattice
const lat = [], overlay = [];
function makeLat(n){
  const g = el("g", {class:"lnode", transform:`translate(${n.x},${n.y})`}, gLatN);
  const nd = {kind:"lat", id:n.id, cls:n.cls, order:n.order, name:n.name, gens:n.gens, x:n.x, y:n.y, x0:n.x, y0:n.y,
              w:n.w, h:n.h, g, edges:[], tags:[]};
  const ti = el("title", {}, g); ti.textContent = `${n.name}, order ${n.order}` + (n.normal ? ", normal subgroup" : "") + `\ngenerators: ${n.gens}`;
  nd.r2 = el("rect", {x:-n.w/2-7, y:-n.h/2-7, width:n.w+14, height:n.h+14, rx:6, fill:"none", stroke:"#ef6c00",
    "stroke-width":3, "stroke-dasharray":"5 3", display:"none"}, g);
  nd.r1 = el("rect", {x:-n.w/2-3.5, y:-n.h/2-3.5, width:n.w+7, height:n.h+7, rx:n.normal?0:7, fill:"none", stroke:"#1565c0",
    "stroke-width":3.5, display:"none"}, g);
  el("rect", {x:-n.w/2, y:-n.h/2, width:n.w, height:n.h, rx:n.normal?0:6, fill:n.color, stroke:"#000", "stroke-width":n.normal?3:1}, g);
  n.lines.forEach((ln,i) => { const tx = el("text", {x:0, y:(i-(n.lines.length-1)/2)*15 + 4.5, "text-anchor":"middle",
    "font-size":12, fill:n.tcolor}, g); tx.textContent = ln; });
  nd.badge = el("text", {x:0, y:-n.h/2-10, "text-anchor":"middle", "font-size":11, "font-weight":700, fill:"#333"}, g);
  g.addEventListener("pointerdown", e => startDrag(e, nd, () => clickLat(nd.id)));
  g.addEventListener("pointerenter", () => hoverLat(nd, true));
  g.addEventListener("pointerleave", () => hoverLat(nd, false));
  return nd;
}
function updateEdge(E){ E.el.setAttribute("x1", E.a.x); E.el.setAttribute("y1", E.a.y); E.el.setAttribute("x2", E.b.x); E.el.setAttribute("y2", E.b.y); }
D.nodes.forEach(n => lat.push(makeLat(n)));
D.edges.forEach(([a,b]) => { const E = {a:lat[a], b:lat[b], el:el("line", {stroke:"#999", "stroke-width":1.3}, gLatE)};
  lat[a].edges.push(E); lat[b].edges.push(E); updateEdge(E); });
const tl = el("text", {x:D.latW/2, y:20, "text-anchor":"middle", "font-size":17, "font-weight":700, fill:"#333"}, gHead); tl.textContent = "Subgroup lattice of G";
const ts = el("text", {x:XG+DX*3, y:Y0-100, "text-anchor":"middle", "font-size":17, "font-weight":700, fill:"#333"}, gHead); ts.textContent = "Spec A(G) of the Burnside ring";

// ------------------------------------------------------------------ Spec A(G)
const m = D.m, gens = [], tails = [], cols = [], allArrows = [], allClosed = [], colG = [];
let built = 0, shown = 0, tailX = 0, fitS = 1;
function arrowPath(a, b, bend, r1, r2){
  const dx=b.x-a.x, dy=b.y-a.y, L=Math.hypot(dx,dy)||1;
  const cx=(a.x+b.x)/2 + dy/L*bend, cy=(a.y+b.y)/2 - dx/L*bend;
  const u1x=cx-a.x, u1y=cy-a.y, l1=Math.hypot(u1x,u1y)||1, u2x=b.x-cx, u2y=b.y-cy, l2=Math.hypot(u2x,u2y)||1;
  return `M${(a.x+u1x/l1*(r1+2)).toFixed(1)},${(a.y+u1y/l1*(r1+2)).toFixed(1)} Q${cx.toFixed(1)},${cy.toFixed(1)} ${(b.x-u2x/l2*(r2+3)).toFixed(1)},${(b.y-u2y/l2*(r2+3)).toFixed(1)}`;
}
function updateArrow(A){ const L = Math.hypot(A.b.x-A.a.x, A.b.y-A.a.y);
  const bend = A.self ? Math.min(8 + 5*A.j, 46) : (A.tail ? Math.min(8 + 5*shown, 46) : 0.07*L);
  A.el.setAttribute("d", arrowPath(A.a, A.b, bend, A.a.r, A.b.r)); }
function addArrow(a, b, k, j, self, tail, parent){
  const path = el("path", {class:"arrow", fill:"none", "stroke-linecap":"round", stroke:dark(D.colors[k],0.55), "stroke-width":1.8,
    "marker-end":`url(#ah${k})`, opacity: tail ? 0.8 : 0.95}, parent || gArr);
  if(tail) path.setAttribute("stroke-dasharray", "1.5 5");
  const A = {a, b, k, j, self, tail, el:path}; a.arrows.push(A); b.arrows.push(A); allArrows.push(A); updateArrow(A); return A; }
function makeSNode(kind, x, y, extra, parent){
  const g = el("g", {class:"snode", transform:`translate(${x},${y})`}, parent || gNode);
  const nd = Object.assign({kind, x, y, x0:x, y0:y, g, arrows:[], r:R, callouts:[]}, extra);
  g.addEventListener("pointerdown", e => startDrag(e, nd, null));
  g.addEventListener("pointerenter", () => specHover(nd, true)); g.addEventListener("pointerleave", () => specHover(nd, false));
  return nd; }
function wedges(g, members, r){ const n = members.length;
  members.forEach((k,i) => { const a0 = (-90 + i*360/n)*Math.PI/180, a1 = (-90 + (i+1)*360/n)*Math.PI/180;
    el("path", {d:`M0,0 L${(r*Math.cos(a0)).toFixed(2)},${(r*Math.sin(a0)).toFixed(2)} A${r},${r} 0 0 1 ${(r*Math.cos(a1)).toFixed(2)},${(r*Math.sin(a1)).toFixed(2)} Z`, fill:D.colors[k]}, g); }); }
function makeGeneric(k){
  const nd = makeSNode("gen", XG, Y0 + k*ROW, {k});
  nd.ring = el("circle", {r:R+6, fill:"none", stroke:"#1565c0", "stroke-width":3.5, display:"none"}, nd.g);
  el("circle", {r:R, fill:D.colors[k], stroke:"#000", "stroke-width":2.4, "stroke-dasharray":"5 3"}, nd.g);
  const t = el("text", {x:-(R+10), y:5, "text-anchor":"end", "font-size":15, fill:"#222"}, nd.g); t.textContent = `${D.names[k]}`;
  const ti = el("title", {}, nd.g); ti.textContent = `${D.names[k]}: generic point of the copy of Spec Z (dashed)`;
  return nd; }
function makeClosed(x, y, members, t, j, p, parent){
  const r = members.length > 1 ? R*1.18 : R;
  const nd = makeSNode("closed", x, y, {members, t, j, p, r}, parent);
  nd.ring = el("circle", {r:r+7, fill:"none", stroke:"#d4a000", "stroke-width":4, display:"none"}, nd.g);
  if(members.length === 1) el("circle", {r:R, fill:D.colors[members[0]]}, nd.g); else wedges(nd.g, members, r);
  el("circle", {r, fill:"none", stroke:"#000", "stroke-width":2.4}, nd.g);
  if(members.length > 1){ const tx = el("text", {x:r+8, y:5, "font-size":12, fill:"#444"}, nd.g); tx.textContent = "\u00d7" + members.length; }
  const ti = el("title", {}, nd.g);
  ti.textContent = `closed point p(K,${p}) with K in ${D.names[t]}` + (members.length > 1 ? `\nshared by copies: ` + members.map(k => `${D.names[k]}`).join(", ") : "");
  allClosed.push(nd); return nd; }
function buildColumn(j){
  const p = PR[j], x = XG + DX*(j+1), tg = D.tg[p], dv = tg !== undefined, groups = new Map();
  for(let k=0;k<m;k++){ const t = tg ? tg[k] : k; if(!groups.has(t)) groups.set(t, []); groups.get(t).push(k); }
  const gh = el("g", {}, gHead), ga = el("g", {}, gArr), gn = el("g", {}, gNode); colG.push({gh, ga, gn});
  const h1 = el("text", {x, y:Y0-72, "text-anchor":"middle", "font-size":16, "font-weight":dv?700:400}, gh); h1.textContent = "p = " + p;
  const h2 = el("text", {x, y:Y0-52, "text-anchor":"middle", "font-size":13}, gh); h2.textContent = PF + "(H," + p + ")";
  const h3 = el("text", {x, y:Y0-36, "text-anchor":"middle", "font-size":11, fill:"#666"}, gh); h3.textContent = dv ? "p | |G|" : "p \u2224 |G|";
  const col = new Map(); groups.forEach((mem, t) => col.set(t, makeClosed(x, Y0 + t*ROW, mem, t, j, p, gn)));
  for(let k=0;k<m;k++){ const t = tg ? tg[k] : k; addArrow(gens[k], col.get(t), k, j, t === k, false, ga); }
  cols.push(col); built++; }
let tailHead = null;
function placeTail(){
  tailX = XG + DX*(shown + 0.9);
  for(let k=0;k<m;k++){
    if(!tails[k]){ const nd = makeSNode("tail", tailX, Y0 + k*ROW, {k, r:R*0.75, fixed:true}, gTail);
      el("circle", {r:R*0.75, fill:D.colors[k], "fill-opacity":0.45, stroke:"#888", "stroke-width":1.5}, nd.g);
      const t = el("text", {x:R+4, y:6, "font-size":20, fill:"#555"}, nd.g); t.textContent = "\u22ef"; nd.g.style.cursor = "default";
      tails[k] = nd; addArrow(gens[k], nd, k, 0, false, true, gTail); }
    tails[k].x0 = tailX; setPos(tails[k], tailX, Y0 + k*ROW); }
  if(!tailHead) tailHead = el("text", {"text-anchor":"middle", "font-size":14, fill:"#555"}, gHead);
  tailHead.setAttribute("x", tailX); tailHead.setAttribute("y", Y0-60); tailHead.textContent = "further primes"; }
function setShown(n){ n = Math.min(MAXP, Math.max(1, n)); while(built < n) buildColumn(built); shown = n;
  colG.forEach((c, j) => [c.gh, c.ga, c.gn].forEach(g => g.setAttribute("display", j < n ? "inline" : "none"))); placeTail(); }
function autoExtend(){ if(view.s >= fitS*0.98) return; const r = rect(); const xr = (r.width - view.tx)/view.s;
  const need = Math.ceil((xr - XG)/DX) + 1; if(need > shown) setShown(need); }

// ------------------------------------------------------------------ highlighting
function specRow(k, on){ const hl = [gens[k].g];
  allArrows.forEach(A => { if(A.k === k){ hl.push(A.el, A.b.g); } });
  hl.forEach(x => on ? x.classList.add("hl") : x.classList.remove("hl")); if(on) svg.classList.add("dim"); else svg.classList.remove("dim"); }
function specHover(nd, on){ if(drag && on) return; const hl = [];
  if(nd.kind === "gen" || nd.kind === "tail"){ specRow(nd.k, on); return; }
  if(nd.kind === "closed"){ nd.arrows.forEach(A => hl.push(A.el, A.a.g)); hl.push(nd.g); }
  hl.forEach(x => on ? x.classList.add("hl") : x.classList.remove("hl")); if(on) svg.classList.add("dim"); else svg.classList.remove("dim"); }
function hoverLat(nd, on){ if(drag && on) return;
  lat.forEach(n => { if(n.cls === nd.cls){ if(on) n.g.classList.add("lhl"); else n.g.classList.remove("lhl"); } });
  if(on) svg.classList.add("ldim"); else svg.classList.remove("ldim"); specRow(nd.cls, on); }

// ------------------------------------------------------------------ selection, O^p arrows, callouts
const psel = document.getElementById("psel");
D.primes.forEach(p => { const o = document.createElement("option"); o.value = p; o.textContent = p; psel.appendChild(o); });
let sel = [], marks = {gens:[], closed:[], arrows:[]};
function clickLat(id){ if(sel.length === 2) sel = [id]; else if(sel.includes(id)) sel = sel.filter(x => x !== id); else sel.push(id); if(sel.length === 2 && D.nodes[sel[0]].order > D.nodes[sel[1]].order) sel.reverse(); refresh(); }
function wrap(text, n){ const out = []; let cur = ""; text.split(" ").forEach(w => { if((cur + " " + w).trim().length > n){ out.push(cur); cur = w; } else cur = (cur + " " + w).trim(); }); if(cur) out.push(cur); return out; }
function overlayArrow(a, b){
  const path = el("path", {class:"oparrow", fill:"none", stroke:"#ef6c00", "stroke-width":2.4, "stroke-dasharray":"6 4", "marker-end":"url(#aho)"}, gOver);
  const o = {update(){ const dx=b.x-a.x, dy=b.y-a.y; const s = clipRect(a.x, a.y, a.w/2+4, a.h/2+4, dx, dy), e = clipRect(b.x, b.y, b.w/2+8, b.h/2+8, -dx, -dy);
    path.setAttribute("d", `M${s.x.toFixed(1)},${s.y.toFixed(1)} L${e.x.toFixed(1)},${e.y.toFixed(1)}`); }};
  overlay.push(o); o.update(); }
function makeCallout(target, lines, ax, ay){
  const w = Math.max(...lines.map(l => l.length))*6.6 + 22, h = lines.length*16 + 14;
  const g = el("g", {class:"callout", transform:`translate(${ax},${ay})`}, gOver);
  el("rect", {x:-w/2, y:-h/2, width:w, height:h, rx:7, fill:"#fffbe6", stroke:"#d4a000", "stroke-width":2}, g);
  lines.forEach((l,i) => { const t = el("text", {x:0, y:(i-(lines.length-1)/2)*16 + 4.5, "text-anchor":"middle", "font-size":12.5, fill:"#3a3000"}, g); t.textContent = l; });
  const path = el("path", {fill:"none", stroke:"#a87900", "stroke-width":3, "marker-end":"url(#ahsel)"}, gOver);
  const c = {kind:"callout", x:ax, y:ay, w, h, g, target, path, callouts:[]};
  c.update = function(){ const dx = target.x-c.x, dy = target.y-c.y, L = Math.hypot(dx,dy)||1;
    const s = clipRect(c.x, c.y, w/2+2, h/2+2, dx, dy), e = {x:target.x - dx/L*(target.r+12), y:target.y - dy/L*(target.r+12)};
    path.setAttribute("d", `M${s.x.toFixed(1)},${s.y.toFixed(1)} L${e.x.toFixed(1)},${e.y.toFixed(1)}`); };
  c.onMove = c.update;
  g.addEventListener("pointerdown", e => startDrag(e, c, null));
  target.callouts.push(c); c.update(); return c; }
function reveal(c){ const r = rect(), hw = (c.w||2*c.r)/2*view.s, hh = (c.h||2*c.r)/2*view.s;
  const l = c.x*view.s + view.tx - hw, rt = c.x*view.s + view.tx + hw, t = c.y*view.s + view.ty - hh, b = c.y*view.s + view.ty + hh;
  let dx = 0, dy = 0; if(l < 10) dx = 10 - l; else if(rt > r.width - 10) dx = r.width - 10 - rt;
  if(t < 10) dy = 10 - t; else if(b > r.height - 10) dy = r.height - 10 - b;
  if(dx || dy){ view.tx += dx; view.ty += dy; applyView(); } }
function descr(n){ return `<b>${n.name}</b>, order ${n.order}, &#10216;${n.gens}&#10217;`; }
const LAB = ["K", "H"];
function sub(i){ return LAB[i]; }

function refresh(){
  const p = +psel.value, op = D.op[p];
  lat.forEach(n => { n.r1.setAttribute("display","none"); n.r2.setAttribute("display","none"); n.tags = []; });
  clearEl(gOver); overlay.length = 0; lat.concat(gens, allClosed).forEach(n => { n.callouts = []; });
  marks.gens.forEach(n => n.ring.setAttribute("display","none")); marks.closed.forEach(n => n.ring.setAttribute("display","none"));
  marks.arrows.forEach(a => a.el.classList.remove("sel")); marks = {gens:[], closed:[], arrows:[]};
  let html = sel.length === 0 ? "Click a subgroup in the lattice, then a second one." : "";
  sel.forEach((id,i) => {
    const H = lat[id], K = lat[op[id]];
    H.r1.setAttribute("display","inline"); H.tags.push("KH"[i]);
    K.r2.setAttribute("display","inline"); K.tags.push("O" + sup(p) + "(" + "KH"[i] + ")");
    if(K.id !== H.id) overlayArrow(H, K);
    gens[H.cls].ring.setAttribute("display","inline"); marks.gens.push(gens[H.cls]);
    html += `<div>${LAB[i]} = ${descr(H)}<br>O<sup>${p}</sup>(${LAB[i]}) = ${descr(K)}` +
      (K.id === H.id ? ` &nbsp;(${LAB[i]} is p-perfect: O<sup>p</sup>(${LAB[i]}) = ${LAB[i]})` : `, index [${LAB[i]} : O<sup>${p}</sup>(${LAB[i]})] = ${H.order/K.order}`) + `</div>`;
    if(i === 0 && sel.length === 2) html += "<hr style='border:0;border-top:1px solid #e3e6ea;margin:6px 0'>";
  });
  if(sel.length === 1) html += "<div class='hint'>Now pick a second subgroup.</div>";
  if(sel.length === 2){
    const H1 = lat[sel[0]], H2 = lat[sel[1]], K1 = lat[op[sel[0]]], K2 = lat[op[sel[1]]];
    const k1 = H1.cls, k2 = H2.cls, t1 = K1.cls, t2 = K2.cls, same = t1 === t2;
    const O1 = `O<sup>${p}</sup>(K)`, O2 = `O<sup>${p}</sup>(H)`;
    let ans;
    if(K1.id === K2.id) ans = `<span class="yes">Yes</span> &ndash; ${O1} and ${O2} are conjugate in G (they are even equal).`;
    else if(same) ans = `<span class="yes">Yes</span> &ndash; ${O1} and ${O2} are conjugate in G (both in the same conjugacy class, but different subgroups).`;
    else if(K1.order !== K2.order) ans = `<span class="no">No</span> &ndash; ${O1} and ${O2} are not conjugate in G (different orders ${K1.order} and ${K2.order}).`;
    else ans = `<span class="no">No</span> &ndash; ${O1} and ${O2} are not conjugate in G (same order ${K1.order}, but different conjugacy classes &ne; ).`;
    html += `<div>${ans}</div>`;
    const j = PR.indexOf(p);
    if(j >= 0 && j < MAXP){
      if(j >= shown) setShown(j + 1);
      const c1 = cols[j].get(t1), c2 = cols[j].get(t2), s = sup(p), P = PF;
      [[k1,c1],[k2,c2]].forEach(([k,c]) => { c.ring.setAttribute("display","inline"); marks.closed.push(c);
        allArrows.forEach(A => { if(!A.tail && A.j === j && A.k === k && A.b === c){ A.el.classList.add("sel"); marks.arrows.push(A); } }); });
      if(same){
        const txt = (k1 === k2)
          ? `K and H are conjugate, so they give the same copy of Spec \u2124. Since O${s}(K) ~ O${s}(H), the closed point ${P}(K,${p}) = ${P}(H,${p}) is this single point.`
          : `Because O${s}(K) and O${s}(H) are conjugate in G, the point ${P}(K,${p}) = ${P}(H,${p}) is the same point in both copies of Spec \u2124 (rows and ).`;
        const cc = makeCallout(c1, wrap(txt, 46), c1.x + 150, Y0 - 175); reveal(c1); reveal(cc);
        html += `<div class="hint">Spec A(G): the two copies meet in the marked closed point ${PF}(K,${p}) = ${PF}(H,${p}).</div>`;
      } else {
        const ca = makeCallout(c1, wrap(`O${s}(K) and O${s}(H) are not conjugate, so ${P}(K,${p}) \u2260 ${P}(H,${p}). This is the closed point ${P}(K,${p}) of copy .`, 42), c1.x + 150, Y0 - 175);
        const cb = makeCallout(c2, wrap(`And this is the different closed point ${P}(H,${p}) of the second copy.`, 42), c2.x + 150, Y0 + (m-1)*ROW + 130);
        reveal(c1); reveal(ca); reveal(c2); reveal(cb);
        html += `<div class="hint">Spec A(G): the closed points ${PF}(K,${p}) and ${PF}(H,${p}) are two different points (marked).</div>`;
      }
    }
  }
  document.getElementById("result").innerHTML = html;
  lat.forEach(n => n.badge.textContent = n.tags.join(", "));
}

// ------------------------------------------------------------------ view control
function bbox(){ return {x0:-40, y0:-30, x1:tailX + 80, y1:Math.max(D.latH, Y0 + (m-1)*ROW + 60)}; }
function fit(nc){ setShown(nc); const r = rect(), b = bbox();
  const s = Math.min(r.width/(b.x1-b.x0), r.height/(b.y1-b.y0), 1.3);
  view.s = s; fitS = s; view.tx = -b.x0*s + (r.width-(b.x1-b.x0)*s)/2; view.ty = -b.y0*s + (r.height-(b.y1-b.y0)*s)/2; applyView(); }
function resetLayout(){ lat.forEach(n => setPos(n, n.x0, n.y0)); gens.forEach(n => setPos(n, n.x0, n.y0));
  allClosed.forEach(n => setPos(n, n.x0, n.y0)); tails.forEach(n => setPos(n, tailX, n.y0)); refresh(); }
document.getElementById("zin").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1.3); });
document.getElementById("zout").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1/1.3); });
document.getElementById("fit").addEventListener("click", () => fit(D.init));
document.getElementById("go").addEventListener("click", () => { fit(Math.min(MAXP, Math.max(1, parseInt(document.getElementById("np").value) || 5))); });
document.getElementById("reset").addEventListener("click", resetLayout);
document.getElementById("clear").addEventListener("click", () => { sel = []; refresh(); });
psel.addEventListener("change", refresh);
document.getElementById("np").value = D.init;
const tb = document.getElementById("cls");
tb.innerHTML = "<tr><th>Type</th><th>Order</th><th>Count</th><th>Normal</th><th>Presentation</th></tr>";
D.classes.forEach(c => { const r = tb.insertRow(); r.innerHTML = `<td>${c.name}</td><td>${c.order}</td><td>${c.size}</td><td>${c.normal ? "yes" : "no"}</td><td>${c.pres}</td>`; });

for(let k=0;k<m;k++) gens.push(makeGeneric(k));
fit(D.init); refresh();
window.__c = {view, lat, gens, cols, allArrows, overlay, get shown(){return shown;}, get sel(){return sel;}, clickLat, refresh, fit, zoomAt, resetLayout, get fitS(){return fitS;}, marks:()=>marks};
})();
</script></body></html>
"""

def write_combined_html(path, label, subs, classes, edges, cdata, gens_of, elabel, full, op_of,
                        plist, tg, colors, order, ncomp, nperf, init_primes):
    """One interactive page: subgroup lattice + Spec A(G); both movable; pick two subgroups to see
    whether their p-perfect normal subgroups are conjugate and where that point lies in Spec A(G)."""
    import json
    cls_of, rank, lorder = layout_order(subs, classes, edges)
    ids = {H: i for i, H in enumerate(sorted(subs, key=lambda H: (len(H), sorted(H))))}
    nodes = [None] * len(ids)
    for H, i in ids.items():
        k = cls_of[H]
        g = gens_of.get(H) or ()
        gl = ", ".join(elabel(x, "uni") for x in g) if g else "1"
        name = uni_name(cdata[k]["name"])
        lines = [f"{name}"]          # generators: tooltip + result panel
        nodes[i] = dict(id=i, cls=k, name=name, order=len(H), gens=gl, normal=len(classes[k]) == 1,
                        lines=lines, w=max(len(t) for t in lines) * 7.6 + 18,
                        h=24, color=colors[k], tcolor=text_on(colors[k]))
    slot = max(n["w"] for n in nodes) + 22
    R_ = len(lorder)
    widest = max(len(v) for v in lorder.values())
    latW = max(420, widest * slot + 60)
    dy = 95
    for r, Hs in lorder.items():
        for j, H in enumerate(Hs):
            nd = nodes[ids[H]]
            nd["x"] = round(latW / 2 + (j - (len(Hs) - 1) / 2) * slot, 1)
            nd["y"] = round(60 + (R_ - 1 - r) * dy, 1)
    latH = (R_ - 1) * dy + 130
    cl = []
    for k, info in enumerate(cdata):
        pres = "&ndash;"
        if info["rels"] is not None and info["xs"]:
            xs = info["xs"]
            pres = ("&#10216;" + ", ".join(xs) + " | " +
                    ", ".join(fmt_relation(r, xs, "uni") for r in info["rels"]) + "&#10217;")
        elif info["order"] == 1:
            pres = "trivial group"
        cl.append(dict(idx=k, name=uni_name(info["name"]), order=info["order"], size=info["size"],
                       normal=info["normal"], pres=pres))
    inv = sorted(subs, key=lambda H: ids[H])
    op = {str(p): [ids[op_of(H, p)] for H in inv] for p in plist}
    data = dict(m=len(classes), names=[uni_name(info["name"]) for info in cdata], colors=colors,
                tg={str(p): v for p, v in tg.items()}, nodes=nodes,
                edges=[[ids[a], ids[b]] for a, b in edges], op=op, primes=plist,
                classes=cl, latW=latW, latH=latH, init=max(1, min(200, init_primes)))
    html = (COMBINED_TEMPLATE
            .replace("__TITLE__", label.replace("&", "&amp;").replace("<", "&lt;"))
            .replace("__ORDER__", str(order))
            .replace("__GPRIMES__", ", ".join(map(str, plist)) or "none")
            .replace("__M__", str(len(classes))).replace("__NCOMP__", str(ncomp))
            .replace("__NPERF__", str(nperf))
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Combined interactive view saved: {path}")

# =====================================================================
#  main
# =====================================================================

def analyse(spec, label, out, plot=True, labels="auto", want_pres=True, html=None,
            spec_out=None, spec_primes=5, spec_html=None, combined_html=None):
    n = spec.n
    ident = tuple(range(n))
    G = closure(spec.gens, n)
    subs = all_subgroups(G, n)
    classes = subgroup_classes(subs, G)
    edges = hasse_edges(subs)
    normal_classes = [c for c in classes if len(c) == 1]
    orders = {g: element_order(g, ident) for g in G}

    if spec.mode == "word":
        words = element_words(G, spec.gens, n)
        cost = {g: len(words[g]) + 0.1 * sum(l & 1 for l in words[g]) for g in G}
    else:
        words = None
        cost = {g: sum(1 for i in range(n) if g[i] != i) for g in G}

    def elabel(g, tex):
        if spec.mode == "word":
            return fmt_word(words[g], spec.names, tex)
        return cycle_str(g, spec.offset, tex)

    name_of = make_namer(subs, orders, n)
    op_cache = {}

    def op_of(H, p):
        if (H, p) not in op_cache:
            op_cache[(H, p)] = op_subgroup(H, p, orders, n)
        return op_cache[(H, p)]
    colors = class_palette(len(classes))
    cls_idx = {H: i for i, cl in enumerate(classes) for H in cl}

    print(f"Group {label}")
    print(f"|G| = {len(G)},  {len(subs)} subgroups,  "
          f"{len(classes)} conjugacy classes of subgroups,  "
          f"{len(normal_classes)} normal subgroups\n")

    cdata, gens_of = [], {}
    for k, cl in enumerate(classes):
        rep = min(cl, key=lambda H: sorted(H))
        nm = name_of(rep)
        info = dict(name=nm, order=len(rep), size=len(cl), normal=len(cl) == 1,
                    rels=None, xs=None)
        grep = find_gens(rep, n, orders, cost) if len(rep) > 1 else ()
        if grep is None:
            grep = tuple(sorted(rep - {ident})[:1])
        gens_of[rep] = grep
        if want_pres and len(rep) > 1:
            info["rels"] = compute_presentation(grep, n, len(rep))
            info["xs"] = pick_names(len(grep), set(spec.names))
        cdata.append(info)
        for H in cl:
            if H in gens_of:
                continue
            if len(H) == 1:
                gens_of[H] = ()
                continue
            g = None
            if info["rels"] is not None:
                g = find_gens(H, n, orders, cost, rels=info["rels"], k_fixed=len(grep))
                if g is None:                       # Fallback: Konjugierte des Vertreters
                    for c in G:
                        if conj_subgroup(rep, c) == H:
                            ci = inverse(c)
                            g = tuple(compose(compose(c, h), ci) for h in grep)
                            break
            else:
                g = find_gens(H, n, orders, cost)
            gens_of[H] = g

    # ---- Textausgabe (ASCII) ----
    print("Conjugacy classes of subgroups:")
    for k, info in enumerate(cdata):
        tag = "  <- normal" if info["normal"] else ""
        print(f"  [{k:>2}] {info['name']:<12} |H| = {info['order']:>4}   "
              f"class size {info['size']:>3}{tag}")
        if info["rels"] is not None:
            rep = min(classes[k], key=lambda H: sorted(H))
            xs = info["xs"]
            rl = ", ".join(fmt_relation(r, xs, False) for r in info["rels"])
            gl = ", ".join(elabel(g, False) for g in gens_of[rep])
            print(f"        <{','.join(xs)} | {rl}>")
            print(f"        representative: <{gl}>  (" +
                  ", ".join(f"{x} = {elabel(g, False)}" for x, g in zip(xs, gens_of[rep])) + ")")
    print("\nNormal subgroups  (|N|, index |G:N|):")
    nlist = sorted((next(iter(c)) for c in normal_classes), key=len)
    print("  " + ", ".join(f"({len(N)}, {len(G)//len(N)})" for N in nlist))
    ecl = element_classes(G)
    print(f"\nConjugacy classes of elements: {len(ecl)}  "
          f"(sizes: {sorted(len(c) for c in ecl)})")

    # ---- Spec A(G) (Dress) ----
    reps = [min(cl, key=lambda H: sorted(H)) for cl in classes]
    m = len(classes)
    plist = prime_divisors(len(G))
    shown = first_primes(max(1, spec_primes))
    allp = sorted(set(plist) | set(shown))

    def op_class(k, p):
        return cls_idx[op_of(reps[k], p)] if p in plist else k
    groups = spec_structure(m, op_class, allp)
    parent = list(range(m))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in plist:
        for k in range(m):
            parent[find(k)] = find(op_class(k, p))
    ncomp = len({find(k) for k in range(m)})
    nperf = sum(1 for H in reps if is_perfect(H, n))
    print(f"\nSpec A(G) (Dress): {m} generic points p(H,0) (one per conjugacy class), "
          f"{ncomp} connected component(s) (= {nperf} classes of perfect subgroups)")
    print("Closed points: p(H,p) = p(K,p)  <=>  O^p(H) ~ O^p(K). Identifications for p | |G|:")
    for p in plist:
        ids = [f"p([{kk}],{p}) shared by classes " + ",".join(f"[{k}]" for k in mem)
               for kk, mem in sorted(groups[p].items()) if len(mem) > 1]
        print(f"  p = {p}: {len(groups[p])} closed point(s) for {m} classes"
              + (";  " + "; ".join(ids) if ids else ""))
    print(f"  all primes p not dividing |G|: {m} distinct closed points (one per class)")

    if not plot:
        return
    if spec_html:
        write_spec_html(spec_html, label, [cdata[k]["name"] for k in range(m)], colors, plist,
                        {p: [op_class(k, p) for k in range(m)] for p in plist}, len(G), ncomp, nperf,
                        spec_primes)
    if spec_out:
        names = [cdata[k]["name"] for k in range(m)]
        hidden = [p for p in plist if p not in shown]
        draw_spec(spec_out, label, names, colors, shown, {p: groups[p] for p in shown},
                  hidden, set(plist), ncomp)
    big = len(subs) > 40
    full = (labels == "full") or (labels == "auto" and not big)
    cls_of = {H: i for i, cl in enumerate(classes) for H in cl}
    node_label = {}
    for H in subs:
        k = cls_of[H]
        if full:
            g = gens_of.get(H) or ()
            gl = ", ".join(elabel(x, True) for x in g) if g else "1"
            node_label[H] = f"${tex_name(cdata[k]['name'])}$\n$\\langle {gl}\\rangle$"
        else:
            node_label[H] = f"{len(H)}"
    legend = [("Conjugacy classes of subgroups "
               "(generators x,y,.. as in the node, in this order)", True)]
    for k, info in enumerate(cdata):
        t = (f"${tex_name(info['name'])}$   order {info['order']},  "
             f"{info['size']} subgroup{'s' if info['size'] != 1 else ''}"
             + (",  normal" if info["normal"] else ""))
        if info["rels"] is not None:
            xs = info["xs"]
            rl = r",\ ".join(fmt_relation(r, xs, True) for r in info["rels"])
            t += f":    $\\langle {','.join(xs)} \\mid {rl}\\rangle$"
        legend.append((t, False))
    draw(subs, classes, edges, node_label, legend,
         f"Subgroup lattice of {label}", out, big and not full, colors)
    primes = prime_divisors(len(G))
    if html and primes:
        write_html(html, label, subs, classes, edges, cdata, gens_of, elabel, full, op_of, primes,
                   colors)
    if combined_html and primes:
        write_combined_html(combined_html, label, subs, classes, edges, cdata, gens_of, elabel, full,
                            op_of, plist, {p: [op_class(k, p) for k in range(m)] for p in plist},
                            colors, len(G), ncomp, nperf, spec_primes)

def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(
        description="Subgroup lattice with conjugacy classes, normal subgroups, "
                    "isomorphism types, generators and presentations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=LIST_TEXT)
    ap.add_argument("group", nargs="?", help="name, e.g. S4, D4, Z2xZ4, Q8, V4")
    ap.add_argument("--pres", help='presentation, e.g. "a,b | a^4, b^2, (ab)^2"')
    ap.add_argument("--gens", help='permutation generators, e.g. "(0 1 2),(0 1)"')
    ap.add_argument("--list", action="store_true", help="show well-known groups")
    ap.add_argument("--out", default="subgroup_lattice.png")
    ap.add_argument("--max-cosets", type=int, default=200000,
                    help="coset limit for Todd-Coxeter (default 200000)")
    ap.add_argument("--no-plot", action="store_true", help="text only, no image")
    ap.add_argument("--no-pres", action="store_true",
                    help="do not compute presentations of the subgroups (faster)")
    ap.add_argument("--html", help="file name of the interactive HTML view "
                                   "(default: same as --out, extension .html)")
    ap.add_argument("--no-html", action="store_true", help="do not create the HTML view")
    ap.add_argument("--spec-out", help="file name of the Spec A(G) diagram "
                                       "(default: <out>_spec.png; extension .svg/.pdf also works)")
    ap.add_argument("--no-spec", action="store_true", help="do not draw Spec A(G)")
    ap.add_argument("--spec-html", help="file name of the interactive Spec A(G) view "
                                        "(default: <out>_spec.html)")
    ap.add_argument("--no-spec-html", action="store_true",
                    help="do not create the interactive Spec A(G) view")
    ap.add_argument("--combined-html", help="file name of the combined lattice + Spec A(G) view "
                                            "(default: <out>_combined.html)")
    ap.add_argument("--no-combined", action="store_true",
                    help="do not create the combined lattice + Spec A(G) view")
    ap.add_argument("--spec-primes", type=int, default=5,
                    help="number of primes (2,3,5,...) drawn in Spec A(G) (default 5)")
    ap.add_argument("--labels", choices=["auto", "full", "compact"], default="auto",
                    help="node labels: full = type+generators, compact = order+class "
                         "(auto: full up to 40 subgroups)")
    a = ap.parse_args()

    if a.list:
        print(LIST_TEXT)
        return
    if a.pres:
        n, gens, names = group_from_presentation(a.pres, a.max_cosets)
        spec = Spec(n, gens, names)
        label = "<" + a.pres.strip().strip("<>") + ">"
        print("Presentation -> Todd-Coxeter -> regular permutation representation "
              f"(degree {n})")
    elif a.gens:
        spec = parse_perm_gens(a.gens)
        label = f"<{a.gens}>"
    elif a.group:
        spec = named_group(a.group)
        label = a.group.upper()
    else:
        ap.error("give a group name, --pres or --gens (or --list)")
    html = None if a.no_html else (a.html or re.sub(r"\.png$", "", a.out) + ".html")
    spec_out = None if a.no_spec else (a.spec_out or re.sub(r"\.png$", "", a.out) + "_spec.png")
    spec_html = None if (a.no_spec or a.no_spec_html) else (
        a.spec_html or re.sub(r"\.png$", "", a.out) + "_spec.html")
    combined_html = None if (a.no_combined or a.no_html) else (
        a.combined_html or re.sub(r"\.png$", "", a.out) + "_combined.html")
    analyse(spec, label, a.out, plot=not a.no_plot, labels=a.labels,
            want_pres=not a.no_pres, html=html, spec_out=spec_out, spec_primes=a.spec_primes,
            spec_html=spec_html, combined_html=combined_html)

if __name__ == "__main__":
    main()
