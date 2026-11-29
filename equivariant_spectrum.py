#!/usr/bin/env python3
"""
Balmer spectrum Spc(SH(G)^c) of the G-equivariant stable homotopy category of a finite group G,
drawn in the style of balmer_spectrum.py / subgroup_lattice.py (needs subgroup_lattice.py next to it).

Theorem (Balmer-Sanders 2017):  every prime of SH(G)^c is
        P(H,p,n) = (Phi^H)^{-1}( C(p,n) ),   H <= G,  p prime,  1 <= n <= infinity,
Phi^H = geometric H-fixed points,  C(p,n) = ker K(n-1)_* (p-local) in SH^c  (Hopkins-Smith).
P(H,p,m) = P(K,q,n)  <=>  K is G-conjugate to H and C(p,m) = C(q,n)
(i.e. m = n and, if m = n > 1, also p = q).  So: for every CONJUGACY CLASS [H] there is one copy of the
chromatic picture Spc(SH^c): a dense point P(H,*,1) and, for every prime p, a tower
        P(H,p,inf) < ... < P(H,p,3) < P(H,p,2) < P(H,*,1).
Inclusions between different copies (Balmer-Sanders; Barthel-Hausmann-Naumann-Nikolaus-Noel-Stapleton):
        P(K,p,n) <= P(H,p,m)   =>   K is G-conjugate to a p-subnormal subgroup of H
                                    (i.e. O^p(H) <= K^g <= H)   and   n >= m (+1 if K^g != H),
        K normal of index p in H:   P(K,p,n+1) <= P(H,p,n)      (Thm 8.2 with s = 1),
        tower of length s (8.2):    P(K,p,n) <= P(H,p,n-s) for n > s;   Prop 8.1: P(K,p,n) not<= P(H,p,n) unless K ~ H,
        H abelian:                  P(K,p,n) <= P(H,p,m)  <=>  O^p(H) <= K  and  n >= m + rank_p(H/K).
In general (and used for every pair here):  P(K,p,n) <= P(H,p,m)  <=>  K^g p-subnormal in H and n >= m + l(K^g,H),
where l(K,H) is the length of the shortest subnormal chain K = K_0 < ... < K_r = H with cyclic quotients;
for abelian H, l(K,H) = rank_p(H/K).

Output:  <out>.png   static picture
         <out>.html  interactive picture (drag points / whole copies, pan, zoom; zooming out adds primes
                     and chromatic heights; click two points: does one prime contain the other?)

Usage:   python equivariant_spectrum.py S4
         python equivariant_spectrum.py --pres "a,b | a^4, b^2, (ab)^2" --primes 3 --heights 3
"""
import argparse
import colorsys
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subgroup_lattice as SL

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge, FancyArrowPatch, FancyBboxPatch

TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
         "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def prime_colour(j):
    if j < 10:
        return TAB10[j]
    k = j - 10
    h = (k * 0.61803398875) % 1.0
    l = (0.55, 0.42, 0.68)[k % 3]
    s = (0.75, 0.90, 0.60)[(k // 3) % 3]
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return "#%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255))


def first_primes(k):
    out, n = [], 2
    while len(out) < k:
        if all(n % q for q in out if q * q <= n):
            out.append(n)
        n += 1
    return out


def text_on(hexcol):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return "#000000" if 0.299 * r + 0.587 * g + 0.114 * b > 135 else "#ffffff"


def dark(hexcol, f=0.55):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return (r * f / 255, g * f / 255, b * f / 255)


# =====================================================================
#  group theory: conjugacy classes, p-subnormal pairs, chromatic shifts
# =====================================================================

def is_abelian(H):
    L = list(H)
    return all(SL.compose(a, b) == SL.compose(b, a) for i, a in enumerate(L) for b in L[i + 1:])


def log_p(m, p):
    r = 0
    while m % p == 0:
        m //= p
        r += 1
    return r if m == 1 else None


def rank_p(K, H, p, n):
    """p-rank of the abelian p-group H/K: log_p |H : <K, h^p>|"""
    pw = set(K)
    for h in H:
        x = h
        for _ in range(p - 1):
            x = SL.compose(x, h)
        pw.add(x)
    Hp = SL.closure(list(pw), n)
    return log_p(len(H) // len(Hp), p)


_CYC_CACHE = {}


def cyc_lengths(subs):
    """l(K,H) = length of the shortest subnormal chain K = K_0 < K_1 < ... < K_r = H with K_{i-1} normal in K_i and
    K_i/K_{i-1} cyclic (BFS downwards from H).  Returns {(K,H): l}.  Quotients are automatically p-groups when
    O^p(H) <= K.  For abelian H/K this is the minimal number of cyclic factors, i.e. rank_p(H/K)."""
    key = frozenset(subs)          # (not id(subs): ids are reused after garbage collection)
    if key in _CYC_CACHE:
        return _CYC_CACHE[key]
    from collections import deque
    lst = sorted(subs, key=len)
    down = {}
    for L in lst:
        out = []
        for N in lst:
            if len(N) < len(L) and len(L) % len(N) == 0 and N < L:
                if any(SL.conj_subgroup(N, h) != N for h in L):
                    continue
                idx = len(L) // len(N)
                cyc = False
                for g in L:
                    x, m = g, 1
                    while x not in N:
                        x = SL.compose(x, g)
                        m += 1
                    if m == idx:
                        cyc = True
                        break
                if cyc:
                    out.append(N)
        down[L] = out
    res = {}
    for H in lst:
        dist, dq = {H: 0}, deque([H])
        while dq:
            L = dq.popleft()
            for N in down[L]:
                if N not in dist:
                    dist[N] = dist[L] + 1
                    dq.append(N)
        for K, d in dist.items():
            if K != H:
                res[(K, H)] = d
    _CYC_CACHE[key] = res
    return res


def shifts_for_prime(p, subs, op_of, n):
    """for all pairs K < H with O^p(H) <= K: the chromatic shift d with  P(K,p,m+d) <= P(H,p,m)  (m >= 1), i.e.
          P(K,p,n) <= P(H,p,m)  <=>  n >= m + d,        d = l(K,H) = length of the shortest subnormal chain
    from K to H with cyclic quotients.  For abelian H, d = rank_p(H/K) (BHNNNS 2019, Thm 2.3); for index p, d = 1.
    Returned as (d, d)."""
    cyc = cyc_lengths(subs)
    opH = {H: op_of(H, p) for H in subs}
    ab = {H: is_abelian(H) for H in subs}
    pairs = {}
    for (K, H), d in cyc.items():
        if not opH[H] <= K:
            continue
        if ab[H]:
            r = rank_p(K, H, p, n)
            assert r == d, (r, d)           # sanity check: for abelian H/K both descriptions agree
        pairs[(K, H)] = (d, d)
    return pairs


def prepare(spec, label, want_pres=True):
    n = spec.n
    ident = tuple(range(n))
    G = SL.closure(spec.gens, n)
    subs = SL.all_subgroups(G, n)
    classes = SL.subgroup_classes(subs, G)
    orders = {g: SL.element_order(g, ident) for g in G}
    if spec.mode == "word":
        words = SL.element_words(G, spec.gens, n)
        cost = {g: len(words[g]) + 0.1 * sum(l & 1 for l in words[g]) for g in G}
    else:
        words = None
        cost = {g: sum(1 for i in range(n) if g[i] != i) for g in G}

    def elabel(g):
        if spec.mode == "word":
            return SL.fmt_word(words[g], spec.names, False)
        return SL.cycle_str(g, spec.offset, False)

    name_of = SL.make_namer(subs, orders, n)
    cache = {}

    def op_of(H, p):
        if (H, p) not in cache:
            cache[(H, p)] = SL.op_subgroup(H, p, orders, n)
        return cache[(H, p)]

    reps = [min(cl, key=lambda H: sorted(H)) for cl in classes]
    cls_of = {H: i for i, cl in enumerate(classes) for H in cl}
    info = []
    for k, rep in enumerate(reps):
        d = dict(name=name_of(rep), order=len(rep), size=len(classes[k]), normal=len(classes[k]) == 1,
                 pres="", gens="")
        if len(rep) > 1:
            g = SL.find_gens(rep, n, orders, cost)
            if g is None:
                g = tuple(sorted(rep - {ident})[:1])
            d["gens"] = ", ".join(elabel(x) for x in g)
            if want_pres:
                rels = SL.compute_presentation(g, n, len(rep))
                xs = SL.pick_names(len(g), set(spec.names))
                d["pres"] = "<" + ",".join(xs) + " | " + ", ".join(SL.fmt_relation(r, xs, False) for r in rels) + ">"
        info.append(d)
        print(f"  [{k:>2}] {d['name']:<10} |H| = {d['order']:>3}  class size {d['size']:>3}"
              + ("  normal" if d["normal"] else "") + (f"   {d['pres']}" if d["pres"] else ""))

    plist = SL.prime_divisors(len(G))
    m = len(classes)
    rel = {}                                     # (p,k,l) -> (lo,hi): P(K_k,p,n+d) <= P(H_l,p,n)
    for p in plist:
        pairs = shifts_for_prime(p, subs, op_of, n)
        for (K, H), (lo, hi) in pairs.items():
            l = cls_of[H]
            if H != reps[l]:
                continue
            k = cls_of[K]
            if k == l:
                continue
            old = rel.get((p, k, l))
            rel[(p, k, l)] = (lo, hi) if old is None else (min(old[0], lo), min(old[1], hi))
    # conjugates K' of [K] inside rep(H) handled above because H runs over all subgroups, K over all
    edges = []
    for (p, k, l), (lo, hi) in sorted(rel.items()):
        red = False
        for (q, a, b), (lo2, hi2) in rel.items():
            if q == p and a == k and b != l and b != k and (p, b, l) in rel:
                if hi2 + rel[(p, b, l)][1] == hi:
                    red = True
                    break
        edges.append(dict(p=p, k=k, l=l, lo=lo, hi=hi, red=red))
    op = {str(p): [cls_of[op_of(reps[k], p)] for k in range(m)] for p in plist}
    # subgroup lattice (for the Burnside view): nodes, Hasse edges, O^p of every subgroup
    hedges = SL.hasse_edges(subs)
    _c, _r, lorder = SL.layout_order(subs, classes, hedges)
    ids = {H: i for i, H in enumerate(sorted(subs, key=lambda H: (len(H), sorted(H))))}
    lnodes = [None] * len(ids)
    for H, i in ids.items():
        k = cls_of[H]
        lnodes[i] = dict(id=i, cls=k, name=info[k]["name"], order=len(H), normal=len(classes[k]) == 1,
                         w=max(44, len(info[k]["name"]) * 8 + 18), h=24)
    slot = max(nd["w"] for nd in lnodes) + 20
    widest = max(len(v) for v in lorder.values())
    latW = max(300, widest * slot)
    dyl = 70
    Rr = len(lorder)
    for r_, Hs in lorder.items():
        for j, H in enumerate(Hs):
            nd = lnodes[ids[H]]
            nd["x"] = round(latW / 2 + (j - (len(Hs) - 1) / 2) * slot, 1)
            nd["y"] = round((Rr - 1 - r_) * dyl, 1)
    inv = sorted(subs, key=lambda H: ids[H])
    lat = dict(nodes=lnodes, edges=[[ids[a], ids[b]] for a, b in hedges], W=latW, H=(Rr - 1) * dyl,
               op={str(p): [ids[op_of(H, p)] for H in inv] for p in plist})
    return dict(label=label, G=len(G), nsub=len(subs), classes=info, plist=plist, edges=edges, op=op, lat=lat,
                rel={f"{p}:{k}:{l}": [lo, hi] for (p, k, l), (lo, hi) in rel.items()})


# =====================================================================
#  layout (same numbers as in the HTML)
# =====================================================================

DXP, DYH, GAPX, GAPY = 84, 62, 50, 70
Y_INF, Y_TOP = 78, 150
R, RD = 17, 25


def block_w(P):
    return 96 + P * DXP


def block_h(H):
    return Y_TOP + H * DYH + 50


def make_layout(data, P, H):
    cl = data["classes"]
    layers = {}
    for k, c in enumerate(cl):
        layers.setdefault(c["order"], []).append(k)
    bw, bh = block_w(P), block_h(H)
    pos = {}
    maxw = max(len(v) for v in layers.values()) * (bw + GAPX) - GAPX
    for i, o in enumerate(sorted(layers)):
        ks = layers[o]
        x0 = (maxw - (len(ks) * (bw + GAPX) - GAPX)) / 2
        for t, k in enumerate(ks):
            pos[k] = (x0 + t * (bw + GAPX), i * (bh + GAPY))
    return pos, maxw, len(layers) * (bh + GAPY) - GAPY


def node_xy(bx, by, j, n, H):
    """n = 1 dense, 2..H+1 tower, 0 = infinity"""
    if n == 1:
        return bx + 36, by + Y_TOP + H * DYH
    x = bx + 104 + j * DXP
    if n == 0:
        return x, by + Y_INF
    return x, by + Y_TOP + (H + 1 - n) * DYH


# =====================================================================
#  static picture
# =====================================================================

def draw_png(out, data, P, H, all_heights=False):
    primes = first_primes(P)
    cols = [prime_colour(j) for j in range(P)]
    pos, W, Ht = make_layout(data, P, H)
    pad = 60
    dpi = 80
    W = max(W, 1000)
    fig = plt.figure(figsize=((W + 2 * pad) / dpi, (Ht + 2 * pad + 110) / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-pad, W + pad)
    ax.set_ylim(Ht + pad, -pad - 110)
    ax.axis("off")
    pt = 72.0 / dpi
    ax.text(0, -pad - 70, f"Balmer spectrum of SH({data['label']})$^c$:  primes $P(H,p,n)$,  one copy of "
            f"Spc$(SH^c)$ per conjugacy class $[H]$", fontsize=15, fontweight="bold", va="center")
    ax.text(0, -pad - 40, "arrows $P\\to Q$ are inclusions $P\\subset Q$; dense points at the bottom of each copy, closed points "
            "$P(H,p,\\infty)$ on top", fontsize=10.5, va="center", color="0.3")

    def arrow(p, q, col, r1, r2, rad=0.0, ls="-", lw=1.4, alpha=0.9, z=2):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=col, lw=lw, alpha=alpha,
                                     linestyle=ls, shrinkA=(r1 + 1) * pt, shrinkB=(r2 + 2) * pt,
                                     connectionstyle=f"arc3,rad={rad}", zorder=z))

    def point(x, y, fc, ls, lw, r, label, tc):
        ax.add_patch(Circle((x, y), r, fc=fc, ec="black", lw=lw, ls=ls, zorder=5))
        if label:
            ax.text(x, y, label, ha="center", va="center", fontsize=8, color=tc, zorder=6)

    for k, c in enumerate(data["classes"]):
        bx, by = pos[k]
        ax.add_patch(FancyBboxPatch((bx, by), block_w(P), block_h(H), boxstyle="round,pad=0,rounding_size=14",
                                    fc="#f6f7f9", ec="#c9cfd8", lw=1.2, zorder=0))
        ax.text(bx + 12, by + 20, f"{c['name']}", fontsize=12, fontweight="bold", va="center")
        sub = f"|H| = {c['order']},  {c['size']} conjugate{'s' if c['size'] != 1 else ''}" + (", normal" if c["normal"] else "")
        ax.text(bx + 12, by + 40, sub, fontsize=8.5, va="center", color="0.35")
        for j, p in enumerate(primes):
            col = cols[j]
            x, ytop = node_xy(bx, by, j, 0, H)
            ax.text(x, by + 56, f"p={p}", fontsize=8.5, ha="center", color=dark(col, 0.8), fontweight="bold")
            ax.add_patch(plt.Rectangle((x - 24, by + Y_INF - 24), 48, Y_TOP + H * DYH - Y_INF + 46, fc=col,
                                       alpha=0.07, ec="none", zorder=0.5))
            xy_dense = node_xy(bx, by, j, 1, H)
            arrow((x, by + Y_INF), node_xy(bx, by, j, H + 1, H), dark(col), R, R, ls=(0, (1.2, 2.8)), lw=1.6)
            for n in range(H + 1, 1, -1):
                tgt = node_xy(bx, by, j, n - 1, H)
                arrow(node_xy(bx, by, j, n, H), tgt, dark(col), R, RD if n == 2 else R, lw=1.5)
            point(x, by + Y_INF, col, "-", 2.4, R, r"$\infty$", text_on(col))
            for n in range(2, H + 2):
                xx, yy = node_xy(bx, by, j, n, H)
                point(xx, yy, col, (0, (1, 2.2)), 1.7, R, str(n), text_on(col))
        gx, gy = node_xy(bx, by, 0, 1, H)
        pie = cols + ["#c8c8c8"]
        for i, colr in enumerate(pie):
            ax.add_patch(Wedge((gx, gy), RD, -90 + i * 360 / len(pie), -90 + (i + 1) * 360 / len(pie),
                               fc=colr, ec="white", lw=0.8, zorder=4))
        ax.add_patch(Circle((gx, gy), RD, fill=False, ec="black", lw=2.2, ls=(0, (4, 2.5)), zorder=5))
        ax.text(gx, gy + RD + 16, "dense", fontsize=8.5, ha="center", color="0.25")
    # cross arrows between copies
    for e in data["edges"]:
        if e["p"] not in primes:
            continue
        j = primes.index(e["p"])
        col = dark(prime_colour(j), 0.6)
        bxk, byk = pos[e["k"]]
        bxl, byl = pos[e["l"]]
        ls = (0, (1.5, 2.5)) if e["red"] else ("-" if e["lo"] == e["hi"] else (0, (5, 3)))
        d = e["hi"]
        for n in (range(1, H + 2) if all_heights else [1]):
            if n + d <= H + 1:
                tgt = node_xy(bxl, byl, j, n, H)
                src = node_xy(bxk, byk, j, n + d, H)
                arrow(src, tgt, col, R, RD if n == 1 else R, rad=0.05, ls=ls, lw=1.25, alpha=0.6, z=1)
        arrow(node_xy(bxk, byk, j, 0, H), node_xy(bxl, byl, j, 0, H), col, R, R, rad=0.05, ls=ls, lw=1.25, alpha=0.6, z=1)
    note = ("Dense point P(H,*,1) = P(H,p,1) for all p (dashed, pie); P(H,p,n), 2 <= n < inf (dotted); closed points "
            "P(H,p,inf) (solid).  Colour = prime p.  Between copies: P(K,p,n+d) -> P(H,p,n) when O^p(H) <= K^g <= H.\n"
            "Cross arrows are drawn at the dense point and between the closed points (the same shift d holds at every height).  Shift d = l(K,H): shortest subnormal chain with cyclic quotients (= rank_p(H/K) for abelian H, BHNNNS Thm 2.3).")
    ax.text(0, Ht + pad - 6, note, fontsize=9.5, va="bottom", color="0.2")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"Static picture saved: {out}")


# =====================================================================
#  interactive HTML
# =====================================================================

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Balmer spectrum of the equivariant stable homotopy category</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:12px;color:#222}
 h1{font-size:19px;margin:0 0 6px} h2{font-size:15px;margin:14px 0 4px}
 #bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0;padding:7px 10px;background:#f3f5f8;
   border:1px solid #d5dbe3;border-radius:6px}
 #bar button,#bar input{font-size:14px;padding:3px 9px} #bar input{width:58px}
 .hint{color:#555;font-size:13px}
 #info{min-height:3.6em;margin:6px 0;padding:8px 12px;border:1px solid #d5dbe3;border-radius:6px;background:#fff;line-height:1.5;font-size:14px}
 #info .yes{color:#0a7d2a;font-weight:700} #info .no{color:#b3261e;font-weight:700} #info .open{color:#9a6700;font-weight:700}
 .node.up{filter:drop-shadow(0 0 5px #ef6c00)} .arrow.hl{stroke:#ef6c00 !important;opacity:1 !important}
 #hov{position:absolute;left:8px;top:8px;max-width:400px;max-height:55%;overflow:auto;background:#fffbf3;border:1.5px solid #ef6c00;border-radius:6px;padding:6px 10px;font-size:12.5px;line-height:1.45;display:none;pointer-events:none;z-index:5;box-shadow:0 2px 6px rgba(0,0,0,.15)}
 #view{border:1px solid #cfd6df;border-radius:6px;background:#fff;height:74vh;position:relative;overflow:hidden}
 svg{width:100%;height:100%;display:block;touch-action:none;cursor:grab} svg.panning{cursor:grabbing}
 .node{cursor:move} .blk{cursor:move} .arrow{fill:none;stroke-linecap:round}
 svg.dim .arrow:not(.hl){opacity:.05} svg.dim .node:not(.hl){opacity:.18}
 svg text{font-family:Segoe UI,"Segoe UI Symbol","Cambria Math",Arial,sans-serif;pointer-events:none}
 .legend span{display:inline-block;margin-right:16px;font-size:13px;vertical-align:middle}
 .notes{font-size:13px;line-height:1.55;color:#333;max-width:1150px}
</style></head><body>
<h1>Balmer spectrum of SH(__LABEL__)<sup>c</sup> &mdash; one copy of Spc(SH<sup>c</sup>) per conjugacy class of subgroups</h1>
<div id="bar">
 <button id="zin">Zoom +</button><button id="zout">Zoom &minus;</button><button id="fit">Fit</button>
 <label>primes <input id="np" type="number" min="1" max="__MAXP__" value="__P0__"></label>
 <label>heights <input id="nh" type="number" min="1" max="__MAXH__" value="__H0__"></label><button id="go">Go</button>
 <label><input type="checkbox" id="allh"> cross arrows at all heights</label> <label title="inclusions that follow by composing two others (dotted) are hidden"><input type="checkbox" id="hideimp"> hide implied (composite) inclusions</label> <button id="reset">Reset layout</button><button id="clear">Clear selection</button>
</div>
<div class="hint">Drag a point, or a whole copy by its background &middot; drag the background to pan &middot; wheel: zoom out and more primes / chromatic heights appear
 &middot; click two points (no dragging) to test whether one prime contains the other &middot; hover a point: all primes containing it are highlighted and listed, with the inclusion arrows in orange.</div>
<div id="info"></div>
<div id="view"><div id="hov"></div><svg id="svg"></svg></div>
<div class="legend" style="margin-top:8px">
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="8" fill="#ddd" stroke="#000" stroke-width="2" stroke-dasharray="3 2"/></svg> dense point P(H,*,1)</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="8" fill="#ddd" stroke="#000" stroke-width="1.8" stroke-dasharray="1 2.4" stroke-linecap="round"/></svg> P(H,p,n), 2 &le; n &lt; &infin;</span>
 <span><svg width="26" height="18" style="display:inline;cursor:default"><circle cx="13" cy="9" r="8" fill="#ddd" stroke="#000" stroke-width="2.6"/></svg> closed point P(H,p,&infin;)</span>
 <span>arrow P &rarr; Q: inclusion P &sub; Q</span>
 <span><svg width="34" height="14" style="display:inline;cursor:default"><line x1="2" y1="7" x2="30" y2="7" stroke="#555" stroke-width="1.8"/></svg> inclusion between copies, shift d = l(K,H)</span>
 <span>colour = prime p</span>
</div>
<div class="notes">
<h2>What the picture shows</h2>
By Balmer&ndash;Sanders every prime of SH(G)<sup>c</sup> is P(H,p,n) = (&Phi;<sup>H</sup>)<sup>&minus;1</sup>(C(p,n)) for a subgroup H, a prime p and 1 &le; n &le; &infin;,
where &Phi;<sup>H</sup> is the geometric H-fixed point functor and C(p,n) = {X : K(n&minus;1)<sub>*</sub>(X<sub>(p)</sub>) = 0} is the prime of SH<sup>c</sup> of chromatic height n&minus;1.
P(H,p,m) = P(K,q,n) holds iff K is G-conjugate to H and C(p,m) = C(q,n), i.e. m = n and (if n &gt; 1) p = q.
Hence the spectrum consists of one copy of Spc(SH<sup>c</sup>) for each conjugacy class [H]: a dense point P(H,*,1) (the same for all p) and a tower P(H,p,&infin;) &sub; &hellip; &sub; P(H,p,2) &sub; P(H,*,1) for every prime p.<br>
<b>Inclusions between different copies</b> (Balmer&ndash;Sanders 2017, Barthel&ndash;Hausmann&ndash;Naumann&ndash;Nikolaus&ndash;Noel&ndash;Stapleton 2019):
P(K,p,n) &sub; P(H,p,m) forces that K is G-conjugate to a <i>p-subnormal</i> subgroup of H, i.e. O<sup>p</sup>(H) &le; K<sup>g</sup> &le; H, and n &ge; m (n &gt; m if K<sup>g</sup> &ne; H).
If K &lhd; H has index p then P(K,p,n+1) &sub; P(H,p,n). If H is abelian, P(K,p,n) &sub; P(H,p,m) &hArr; O<sup>p</sup>(H) &le; K and n &ge; m + rank<sub>p</sub>(H/K).
In general the shift is d = l(K,H), the length of the shortest subnormal chain K = K<sub>0</sub> &lhd; &hellip; &lhd; K<sub>r</sub> = H with cyclic quotients (for abelian H this is rank<sub>p</sub>(H/K)): P(K,p,n) &sub; P(H,p,m) &hArr; K<sup>g</sup> p-subnormal in H and n &ge; m + l(K<sup>g</sup>,H).
The closure of a point P is {Q : Q &sub; P}. Primes p not dividing |G| give no arrows between different copies.
<h2>References</h2>
P. Balmer, B. Sanders, <i>The spectrum of the equivariant stable homotopy category of a finite group</i>, Invent. Math. 208 (2017) &middot;
T. Barthel, M. Hausmann, N. Naumann, T. Nikolaus, J. Noel, N. Stapleton, <i>The Balmer spectrum of the equivariant homotopy category of a finite abelian group</i>, Invent. Math. 216 (2019) &middot;
N. Kuhn, C. Lloyd, <i>Chromatic fixed point theory and the Balmer spectrum for extraspecial 2-groups</i> (2020) &middot;
M. Hopkins, J. Smith, <i>Nilpotence and stable homotopy theory II</i>, Ann. of Math. 148 (1998) &middot;
P. Balmer, <i>Spectra, spectra, spectra</i>, Algebr. Geom. Topol. 10 (2010).
</div>
<script>
(function(){
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const DXP = __DXP__, DYH = __DYH__, GAPX = __GAPX__, GAPY = __GAPY__, Y_INF = __YINF__, Y_TOP = __YTOP__, R = __R__, RD = __RD__;
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag);
  for(const k in attrs) e.setAttribute(k, attrs[k]); if(parent) parent.appendChild(e); return e; }
function clearEl(g){ while(g.firstChild) g.removeChild(g.firstChild); }
function rgb(hex){ return [1,3,5].map(i => parseInt(hex.substr(i,2),16)); }
function dark(hex, f){ return "rgb(" + rgb(hex).map(v => Math.round(v*f)).join(",") + ")"; }
function textOn(hex){ const c = rgb(hex); return 0.299*c[0] + 0.587*c[1] + 0.114*c[2] > 135 ? "#000" : "#fff"; }
const TAB10 = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf"];
function hls2hex(h, l, s){ function f(n){ const k = (n + h*12) % 12, a = s*Math.min(l, 1-l); return l - a*Math.max(-1, Math.min(k-3, 9-k, 1)); }
  return "#" + [f(0), f(8), f(4)].map(v => ("0" + Math.round(v*255).toString(16)).slice(-2)).join(""); }
function colour(j){ if(j < 10) return TAB10[j]; const k = j - 10;
  return hls2hex(((k*0.61803398875) % 1.0), [0.55,0.42,0.68][k%3], [0.75,0.90,0.60][Math.floor(k/3)%3]); }
const PR = []; (function(){ const lim = 2000, s = new Uint8Array(lim+1);
  for(let i=2;i<=lim;i++){ if(!s[i]){ PR.push(i); for(let j=i*i;j<=lim;j+=i) s[j]=1; } } })();

const svg = document.getElementById("svg"), defs = el("defs", {}, svg), world = el("g", {}, svg);
const gBg = el("g", {}, world), gLab = el("g", {}, world), gArr = el("g", {}, world), gNode = el("g", {}, world);
const markers = {};
function marker(id, color, size){ const mk = el("marker", {id, markerWidth:size+2, markerHeight:size+2, refX:size-1, refY:(size+2)/2,
  orient:"auto", markerUnits:"userSpaceOnUse"}, defs); el("path", {d:`M0,0.5 L${size},${(size+2)/2} L0,${size+1.5} z`, fill:color}, mk); }
function markerFor(j){ if(!markers[j]){ marker("m"+j, dark(colour(j),0.55), 9); markers[j] = true; } return "url(#m"+j+")"; }
const view = {tx:0, ty:0, s:1};
function applyView(){ world.setAttribute("transform", `translate(${view.tx},${view.ty}) scale(${view.s})`); }
function rect(){ return svg.getBoundingClientRect(); }
function toWorld(e){ const r = rect(); return {x:(e.clientX-r.left-view.tx)/view.s, y:(e.clientY-r.top-view.ty)/view.s}; }

// ---------------------------------------------------------------- layout
const layers = {}; D.classes.forEach((c,k) => { (layers[c.order] = layers[c.order] || []).push(k); });
const orders = Object.keys(layers).map(Number).sort((a,b) => a-b);
const blockW = P => 96 + P*DXP, blockH = H => Y_TOP + H*DYH + 50;
function basePos(P, H){ const bw = blockW(P), bh = blockH(H), pos = {};
  const maxw = Math.max.apply(null, orders.map(o => layers[o].length)) * (bw+GAPX) - GAPX;
  orders.forEach((o,i) => { const ks = layers[o], x0 = (maxw - (ks.length*(bw+GAPX) - GAPX))/2;
    ks.forEach((k,t) => { pos[k] = [x0 + t*(bw+GAPX), i*(bh+GAPY)]; }); });
  return {pos, w:maxw, h:orders.length*(bh+GAPY)-GAPY}; }
function nodeBase(bx, by, j, n, H){ // n: 1 dense, 2..H+1, 0 infinity
  if(n === 1) return [bx+36, by+Y_TOP+H*DYH];
  const x = bx + 104 + j*DXP; if(n === 0) return [x, by+Y_INF];
  return [x, by+Y_TOP+(H+1-n)*DYH]; }

// ---------------------------------------------------------------- state
let P = D.p0, H = D.h0, lastS = 1, fitS = 1;
const boff = {}, noff = {};           // block offsets / node offsets (kept across rebuilds)
let nodes = {}, allNodes = [], allArrows = [], blocks = {};
let sel = [], drag = null, pan = null;

function arrowPath(a, b, bend, r1, r2){
  const dx=b.x-a.x, dy=b.y-a.y, L=Math.hypot(dx,dy)||1;
  const cx=(a.x+b.x)/2 + dy/L*bend*L, cy=(a.y+b.y)/2 - dx/L*bend*L;
  const u1x=cx-a.x, u1y=cy-a.y, l1=Math.hypot(u1x,u1y)||1, u2x=b.x-cx, u2y=b.y-cy, l2=Math.hypot(u2x,u2y)||1;
  return `M${(a.x+u1x/l1*(r1+2)).toFixed(1)},${(a.y+u1y/l1*(r1+2)).toFixed(1)} Q${cx.toFixed(1)},${cy.toFixed(1)} ${(b.x-u2x/l2*(r2+3)).toFixed(1)},${(b.y-u2y/l2*(r2+3)).toFixed(1)}`; }
function updateArrow(A){ A.el.setAttribute("d", arrowPath(A.a, A.b, A.bend || 0, A.a.r, A.b.r)); }
function addArrow(a, b, o){
  const e = el("path", {class:"arrow", fill:"none", "stroke-linecap":"round", stroke:o.stroke, "stroke-width":o.w || 1.8,
    "marker-end":o.marker, opacity:o.op || 0.95}, gArr);
  if(o.dash) e.setAttribute("stroke-dasharray", o.dash);
  const A = {a, b, el:e, bend:o.bend, k:o.k, j:o.j, cross:!!o.cross}; a.arrows.push(A); b.arrows.push(A); allArrows.push(A); updateArrow(A); return A; }

function setPos(nd, x, y){ nd.x = x; nd.y = y; nd.g.setAttribute("transform", `translate(${x},${y})`); nd.arrows.forEach(updateArrow); }
function key(nd){ return nd.k + "|" + nd.j + "|" + nd.n; }
function startDrag(e, nd, onClick){ if(e.button > 0) return; e.stopPropagation(); const w = toWorld(e);
  drag = {nd, ox:w.x-nd.x, oy:w.y-nd.y, sx:e.clientX, sy:e.clientY, moved:false, onClick};
  if(nd.g.setPointerCapture) try{ nd.g.setPointerCapture(e.pointerId); }catch(_){} }
function startBlockDrag(e, k){ if(e.button > 0) return; e.stopPropagation(); const w = toWorld(e);
  drag = {blk:k, wx:w.x, wy:w.y, sx:e.clientX, sy:e.clientY, moved:false, onClick:null}; }
svg.addEventListener("pointerdown", e => { if(drag || e.button > 0) return;
  pan = {x:e.clientX, y:e.clientY, tx:view.tx, ty:view.ty}; svg.classList.add("panning"); });
window.addEventListener("pointermove", e => {
  if(drag){ if(Math.abs(e.clientX-drag.sx) + Math.abs(e.clientY-drag.sy) > 4) drag.moved = true;
    if(!drag.moved) return; const w = toWorld(e);
    if(drag.nd){ const nd = drag.nd; setPos(nd, w.x-drag.ox, w.y-drag.oy); const o = noff[key(nd)] = noff[key(nd)] || [0,0];
      o[0] = nd.x - nd.bx0 - (boff[nd.k]||[0,0])[0]; o[1] = nd.y - nd.by0 - (boff[nd.k]||[0,0])[1]; }
    else { const dx = w.x-drag.wx, dy = w.y-drag.wy; drag.wx = w.x; drag.wy = w.y;
      const o = boff[drag.blk] = boff[drag.blk] || [0,0]; o[0] += dx; o[1] += dy;
      blocks[drag.blk].nodes.forEach(nd => setPos(nd, nd.x+dx, nd.y+dy)); moveBlockDecor(drag.blk); } }
  else if(pan){ view.tx = pan.tx + e.clientX - pan.x; view.ty = pan.ty + e.clientY - pan.y; applyView(); } });
window.addEventListener("pointerup", () => { const d = drag; drag = null; pan = null; svg.classList.remove("panning");
  if(d && !d.moved && d.onClick) d.onClick(); });
function zoomAt(mx, my, f){ const s2 = Math.min(4, Math.max(0.01, view.s*f)), r = s2/view.s;
  view.tx = mx - (mx-view.tx)*r; view.ty = my - (my-view.ty)*r; view.s = s2; applyView(); autoExtend(); }
svg.addEventListener("wheel", e => { e.preventDefault(); const r = rect(); zoomAt(e.clientX-r.left, e.clientY-r.top, Math.exp(-e.deltaY*0.0016)); }, {passive:false});

// ---------------------------------------------------------------- build
function nOf(nd){ return nd.n === 0 ? Infinity : nd.n; }
function nameC(k){ return D.classes[k].name; }
function lbl(nd){ const n = nd.n === 0 ? "∞" : nd.n; return nd.n === 1 ? `P(${nameC(nd.k)},*,1)` : `P(${nameC(nd.k)},${PR[nd.j]},${n})`; }
function titleOf(nd){ const c = D.classes[nd.k];
  if(nd.n === 1) return `P(H,*,1) = P(H,p,1) for all p, H = ${c.name}: dense point of this copy.`;
  if(nd.n === 0) return `P(H,${PR[nd.j]},∞), H = ${c.name}: closed point.`;
  return `P(H,${PR[nd.j]},${nd.n}) = (Φ^H)^-1 C(${PR[nd.j]},${nd.n}), H = ${c.name}: chromatic height ${nd.n-1}.`; }
function makeNode(k, j, n, x, y, r){
  const g = el("g", {class:"node", transform:`translate(${x},${y})`}, gNode);
  const nd = {k, j, n, x, y, g, arrows:[], r, bx0:x, by0:y};
  nd.ring = el("circle", {r:r+7, fill:"none", stroke:"#1565c0", "stroke-width":4, display:"none"}, g);
  const t = el("title", {}, g); t.textContent = titleOf(nd);
  g.addEventListener("pointerdown", e => startDrag(e, nd, () => clickNode(nd)));
  g.addEventListener("pointerenter", () => hover(nd, true)); g.addEventListener("pointerleave", () => hover(nd, false));
  allNodes.push(nd); nodes[k+"|"+j+"|"+n] = nd; blocks[k].nodes.push(nd); return nd; }
function place(nd, bx, by, k, j, n){ const b = nodeBase(bx, by, j, n, H), bo = boff[k] || [0,0], no = noff[k+"|"+j+"|"+n] || [0,0];
  nd.bx0 = b[0]; nd.by0 = b[1]; setPos(nd, b[0]+bo[0]+no[0], b[1]+bo[1]+no[1]); }
function moveBlockDecor(k){ const B = blocks[k], bo = boff[k] || [0,0];
  B.bg.setAttribute("x", B.x+bo[0]); B.bg.setAttribute("y", B.y+bo[1]);
  B.t1.setAttribute("x", B.x+bo[0]+12); B.t1.setAttribute("y", B.y+bo[1]+22);
  B.t2.setAttribute("x", B.x+bo[0]+12); B.t2.setAttribute("y", B.y+bo[1]+41);
  B.heads.forEach(h => { h.t.setAttribute("x", h.x+bo[0]); h.t.setAttribute("y", B.y+bo[1]+58); });
  B.bands.forEach(b => { b.setAttribute("transform", `translate(${bo[0]},${bo[1]})`); }); }
function build(newP, newH){
  P = Math.min(D.maxp, Math.max(1, newP)); H = Math.min(D.maxh, Math.max(1, newH));
  [gBg, gLab, gArr, gNode].forEach(clearEl);
  nodes = {}; allNodes = []; allArrows = []; blocks = {};
  const L = basePos(P, H), bw = blockW(P), bh = blockH(H);
  D.classes.forEach((c, k) => {
    const [bx, by] = L.pos[k]; const B = blocks[k] = {x:bx, y:by, nodes:[], heads:[], bands:[]};
    B.bg = el("rect", {class:"blk", x:bx, y:by, width:bw, height:bh, rx:14, fill:"#f6f7f9", stroke:"#c9cfd8", "stroke-width":1.2}, gBg);
    B.bg.addEventListener("pointerdown", e => startBlockDrag(e, k));
    B.t1 = el("text", {"font-size":15, "font-weight":700, fill:"#222"}, gLab); B.t1.textContent = `${c.name}`;
    B.t2 = el("text", {"font-size":11, fill:"#666"}, gLab);
    B.t2.textContent = `|H| = ${c.order}, ${c.size} conjugate${c.size!==1?"s":""}${c.normal?", normal":""}`;
    for(let j=0;j<P;j++){ const col = colour(j), x = nodeBase(bx, by, j, 0, H)[0];
      const band = el("rect", {x:x-24, y:by+Y_INF-24, width:48, height:Y_TOP+H*DYH-Y_INF+46, fill:col, opacity:0.07}, gBg); B.bands.push(band);
      const t = el("text", {"text-anchor":"middle", "font-size":11, "font-weight":700, fill:dark(col,0.8)}, gLab); t.textContent = "p=" + PR[j];
      B.heads.push({t, x}); }
    // dense point
    const dn = makeNode(k, 0, 1, 0, 0, RD); dn.wedges = el("g", {}, dn.g);
    const pc = []; for(let j=0;j<Math.min(P,12);j++) pc.push(colour(j)); pc.push("#c8c8c8");
    pc.forEach((cc,i) => { const a0 = (-90+i*360/pc.length)*Math.PI/180, a1 = (-90+(i+1)*360/pc.length)*Math.PI/180;
      el("path", {d:`M0,0 L${(RD*Math.cos(a0)).toFixed(2)},${(RD*Math.sin(a0)).toFixed(2)} A${RD},${RD} 0 0 1 ${(RD*Math.cos(a1)).toFixed(2)},${(RD*Math.sin(a1)).toFixed(2)} Z`, fill:cc, stroke:"#fff", "stroke-width":0.8}, dn.wedges); });
    el("circle", {r:RD, fill:"none", stroke:"#000", "stroke-width":2.6, "stroke-dasharray":"5 3"}, dn.g);
    const dl = el("text", {x:0, y:RD+16, "text-anchor":"middle", "font-size":11, fill:"#444"}, dn.g); dl.textContent = "dense";
    place(dn, bx, by, k, 0, 1);
    for(let j=0;j<P;j++){ const col = colour(j);
      for(let n=2;n<=H+1;n++){ const nd = makeNode(k, j, n, 0, 0, R);
        el("circle", {r:R, fill:col, stroke:"#000", "stroke-width":1.9, "stroke-dasharray":"1 3", "stroke-linecap":"round"}, nd.g);
        const t = el("text", {x:0, y:4.5, "text-anchor":"middle", "font-size":12, fill:textOn(col)}, nd.g); t.textContent = String(n);
        place(nd, bx, by, k, j, n); }
      const inf = makeNode(k, j, 0, 0, 0, R);
      el("circle", {r:R, fill:col, stroke:"#000", "stroke-width":3}, inf.g);
      const t = el("text", {x:0, y:5, "text-anchor":"middle", "font-size":15, fill:textOn(col)}, inf.g); t.textContent = "∞";
      place(inf, bx, by, k, j, 0);
      addArrow(inf, nodes[k+"|"+j+"|"+(H+1)], {stroke:dark(col,0.55), marker:markerFor(j), dash:"1.5 5", w:2, j, k});
      for(let n=H+1;n>=2;n--) addArrow(nodes[k+"|"+j+"|"+n], n === 2 ? dn : nodes[k+"|"+j+"|"+(n-1)],
        {stroke:dark(col,0.55), marker:markerFor(j), w:1.8, j, k, bend: n === 2 ? 0.03 : 0}); }
    moveBlockDecor(k);
  });
  D.edges.forEach(e => { const j = PR.indexOf(e.p); if(j < 0 || j >= P || (e.red && document.getElementById("hideimp").checked)) return;
    const col = colour(j), d = e.hi, dash = e.lo === e.hi ? null : "6 3";
    const st = {stroke:dark(col,0.6), marker:markerFor(j), w:e.red ? 1.1 : 1.4, op:e.red ? 0.4 : 0.6, dash: e.red ? "2 3" : dash, cross:true, j, bend:e.red ? 0.1 : 0.04};
    const all = document.getElementById("allh").checked;
    for(let n=1;n+d<=H+1;n+= (all ? 1 : 1000)) addArrow(nodes[e.k+"|"+j+"|"+(n+d)], nodes[e.l+"|"+(n === 1 ? 0 : j)+"|"+n], st);
    addArrow(nodes[e.k+"|"+j+"|0"], nodes[e.l+"|"+j+"|0"], st); });
  sel = sel.map(s => nodes[s.k+"|"+s.j+"|"+s.n]).filter(Boolean); refresh();
  return L; }
function hover(nd, on){ svg.classList.toggle("dim", on); allNodes.forEach(n => n.g.classList.remove("hl","up")); allArrows.forEach(A => A.el.classList.remove("hl"));
  const hv = document.getElementById("hov"); if(!on){ hv.style.display = "none"; return; }
  nd.g.classList.add("hl");
  // primes containing nd: every Q with nd ⊆ Q (decided by the inclusion rule), plus everything reachable along drawn arrows
  const up = new Set(); allNodes.forEach(n => { if(n !== nd && !(false) && incl(tupleOf(nd), tupleOf(n)).st === "yes") up.add(n); });
  const seen = new Set([nd]), queue = [nd];
  while(queue.length){ const x = queue.shift(); x.arrows.forEach(A => { if(A.a !== x || A.temp || (false)) return; A.el.classList.add("hl");
    if(!seen.has(A.b)){ seen.add(A.b); up.add(A.b); queue.push(A.b); } }); }
  up.forEach(n => n.g.classList.add("hl","up"));
  const L = [...up].sort((x,y) => (x.k - y.k) || (nOf(y) - nOf(x))).map(n => nm(tupleOf(n)));
  hv.innerHTML = `<b>${nm(tupleOf(nd))}</b> is contained in ${L.length} other prime${L.length === 1 ? "" : "s"}` + (L.length ? ":<br>" + L.join(", ") : " (it is a maximal point here)") +
    `<br><span style="color:#777">orange arrows: inclusions along drawn arrows</span>`;
  hv.style.display = "block"; }

function relOf(p, k, l){ return D.rel[p+":"+k+":"+l]; }
function tupleOf(nd){ return {k:nd.k, p: nd.n === 1 ? 0 : PR[nd.j], n: nOf(nd)}; }
function nm(a){ return a.n === 1 ? `P(${nameC(a.k)},*,1)` : `P(${nameC(a.k)},${a.p},${a.n === Infinity ? "∞" : a.n})`; }
// does A contain-in B ?  returns {st:"yes"|"no"|"open", why:string}
function incl(A, B){
  const a = nm(A), b = nm(B);
  if(A.k === B.k && A.n === B.n && (A.n === 1 || A.p === B.p)) return {st:"yes", why:"it is the same point."};
  if(A.n === 1) return {st:"no", why:`${a} is a dense point; P(K,p,n) ⊆ P(H,q,m) needs n ≥ m, and n > m unless K ~ H, so a dense point (n = 1) is contained in nothing but itself.`};
  if(B.n !== 1 && A.p !== B.p) return {st:"no", why:`n, m ≥ 2 and different primes (${A.p} vs ${B.p}): towers of different primes are incomparable (their images under ρ in Spec ℤ differ).`};
  const p = A.p;
  if(A.k === B.k){ if(A.n >= B.n) return {st:"yes", why:`same copy, same tower: P(H,${p},n) ⊆ P(H,${p},m) for n ≥ m.`};
    return {st:"no", why:`same copy: P(H,${p},n) ⊆ P(H,${p},m) only if n ≥ m.`}; }
  const r = relOf(p, A.k, B.k);
  if(!r) return {st:"no", why:`no conjugate of ${nameC(A.k)} is p-subnormal in ${nameC(B.k)} for p = ${p} (needs O^${p}(${nameC(B.k)}) ≤ K^g ≤ ${nameC(B.k)}), so there is no inclusion between different copies.`};
  const lo = r[0], hi = r[1], m = B.n === 1 ? 1 : B.n, ex = lo === hi;
  const shift = ex ? `the chromatic shift is d = ${hi}${hi===1?" (index-p step)":""} for this pair of classes` : `the chromatic shift satisfies 1 ≤ d ≤ ${hi}`;
  if(A.n === Infinity){ if(B.n === Infinity || true) return {st:"yes", why:`O^${p}(${nameC(B.k)}) ≤ ${nameC(A.k)}^g ≤ ${nameC(B.k)}; P(K,${p},∞) ⊆ P(H,${p},m) for every m (including ∞).`}; }
  if(B.n === Infinity) return {st:"no", why:`P(K,${p},n) ⊆ P(H,${p},∞) needs n = ∞ for finite n (n ≥ ∞ + d fails).`};
  if(A.n >= m + hi) return {st:"yes", why:`O^${p}(${nameC(B.k)}) ≤ ${nameC(A.k)}^g ≤ ${nameC(B.k)} and ${shift}; ${A.n} ≥ ${m} + ${hi}.`};
  if(A.n < m + lo) return {st:"no", why:`p-subnormal, but ${shift}, so one needs n ≥ ${m} + ${lo}, and ${A.n} < ${m+lo}.`};
  return {st:"open", why:`p-subnormal, and ${shift}; ${A.n} lies between ${m}+${lo} and ${m}+${hi}−1: for non-abelian ${nameC(B.k)} the exact shift is not determined by the known theorems.`}; }

// ---------------------------------------------------------------- selection / info
function describe(nd){ const c = D.classes[nd.k], t = tupleOf(nd);
  const head = nd.n === 1 ? `P(H,*,1) = P(H,p,1) (all p)` : `P(H,${t.p},${nd.n === 0 ? "∞" : nd.n}) = (Φ^H)⁻¹ C(${t.p},${nd.n === 0 ? "∞" : nd.n})`;
  const det = `H = ${c.name} (${c.size} conjugate${c.size!==1?"s":""}${c.pres ? ", " + c.pres : ""})`;
  return `${head}, ${det}` + (nd.n >= 2 || nd.n === 0 ? `; chromatic height ${nd.n === 0 ? "∞" : nd.n-1}` : "; chromatic height 0"); }
function clickNode(nd){ if(sel.length === 2) sel = [nd]; else if(sel.includes(nd)) sel = sel.filter(x => x !== nd); else sel.push(nd); refresh(); }
function refresh(){
  allNodes.forEach(n => n.ring.setAttribute("display", "none")); sel.forEach(n => n.ring.setAttribute("display", "inline"));
  let html = sel.length === 0 ? "Click a point of the spectrum; click a second one to compare." : sel.map((n,i) => `<div>Q${i+1} = ${describe(n)}</div>`).join("");
  if(sel.length === 2){ const A = tupleOf(sel[0]), B = tupleOf(sel[1]), a = nm(A), b = nm(B);
    const r1 = incl(A,B), r2 = incl(B,A); let ans;
    if(r1.st === "yes" && r2.st === "yes") ans = `<span class="yes">Same point</span> &ndash; Q1 = Q2 (${r1.why})`;
    else if(r1.st === "yes") ans = `<span class="yes">Yes</span> &ndash; ${a} &sub; ${b}: ${r1.why} Hence Q1 lies in the closure of Q2.`;
    else if(r2.st === "yes") ans = `<span class="yes">Yes</span> &ndash; ${b} &sub; ${a}: ${r2.why} Hence Q2 lies in the closure of Q1.`;
    else if(r1.st === "open" || r2.st === "open"){ const o = r1.st === "open" ? [a,b,r1] : [b,a,r2];
      ans = `<span class="open">Undecided by the known theorems</span> &ndash; ${o[0]} &sub; ${o[1]}?  ${o[2].why}`; }
    else ans = `<span class="no">No</span> &ndash; neither contains the other. ${a} &sub; ${b}: ${r1.why} &nbsp; ${b} &sub; ${a}: ${r2.why}`;
    html += `<hr style="border:0;border-top:1px solid #e3e6ea;margin:6px 0"><div>${ans}</div>`; }
  document.getElementById("info").innerHTML = html; }

// ---------------------------------------------------------------- view control
function fit(p, h){ const Lo = build(p, h), r = rect();
  const x0 = -40, x1 = Lo.w + 40, y0 = -40, y1 = Lo.h + 40;
  const s = Math.min(r.width/(x1-x0), r.height/(y1-y0), 1.2);
  view.s = s; fitS = lastS = s; view.tx = -x0*s + (r.width-(x1-x0)*s)/2; view.ty = -y0*s + (r.height-(y1-y0)*s)/2; applyView(); }
function autoExtend(){ if(view.s >= lastS*0.62) return;
  if(P >= D.maxp && H >= D.maxh) return; lastS = view.s; build(P+2, H+1); }
document.getElementById("zin").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1.3); });
document.getElementById("zout").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1/1.3); });
document.getElementById("fit").addEventListener("click", () => fit(D.p0, D.h0));
document.getElementById("go").addEventListener("click", () => fit(parseInt(document.getElementById("np").value) || D.p0, parseInt(document.getElementById("nh").value) || D.h0));
document.getElementById("reset").addEventListener("click", () => { for(const k in boff) delete boff[k]; for(const k in noff) delete noff[k]; build(P, H); });
document.getElementById("allh").addEventListener("change", () => build(P, H));
document.getElementById("hideimp").addEventListener("change", () => build(P, H));
document.getElementById("clear").addEventListener("click", () => { sel = []; refresh(); });
fit(D.p0, D.h0);
})();
</script></body></html>
"""


def write_html(path, data, p0, h0, maxp=40, maxh=12):
    d = dict(data)
    d.update(p0=p0, h0=h0, maxp=maxp, maxh=maxh)
    html = (HTML.replace("__DATA__", json.dumps(d, ensure_ascii=False))
            .replace("__LABEL__", data["label"].replace("<", "&lt;").replace(">", "&gt;"))
            .replace("__P0__", str(p0)).replace("__H0__", str(h0))
            .replace("__MAXP__", str(maxp)).replace("__MAXH__", str(maxh))
            .replace("__DXP__", str(DXP)).replace("__DYH__", str(DYH)).replace("__GAPX__", str(GAPX))
            .replace("__GAPY__", str(GAPY)).replace("__YINF__", str(Y_INF)).replace("__YTOP__", str(Y_TOP))
            .replace("__R__", str(R)).replace("__RD__", str(RD)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Interactive picture saved: {path}")


# =====================================================================

def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(
        description="Balmer spectrum of the G-equivariant stable homotopy category of a finite group G",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SL.LIST_TEXT)
    ap.add_argument("group", nargs="?", help="name, e.g. S3, Z4, D4, Z2xZ2, A4")
    ap.add_argument("--pres", help='presentation, e.g. "a,b | a^4, b^2, (ab)^2"')
    ap.add_argument("--gens", help='permutation generators, e.g. "(0 1 2),(0 1)"')
    ap.add_argument("--list", action="store_true", help="show well-known groups")
    ap.add_argument("--out", default="equivariant_spectrum.png")
    ap.add_argument("--html", help="interactive HTML (default: same as --out, extension .html)")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument("--no-pres", action="store_true", help="skip presentations of the subgroups (faster)")
    ap.add_argument("--primes", type=int, default=0, help="number of primes shown (default: automatic)")
    ap.add_argument("--heights", type=int, default=3, help="number of chromatic heights shown (default 3)")
    ap.add_argument("--all-heights", action="store_true", help="draw cross arrows at every chromatic height")
    ap.add_argument("--max-cosets", type=int, default=200000)
    a = ap.parse_args()
    if a.list:
        print(SL.LIST_TEXT)
        return
    if a.pres:
        n, gens, names = SL.group_from_presentation(a.pres, a.max_cosets)
        spec = SL.Spec(n, gens, names)
        label = "<" + a.pres.strip().strip("<>") + ">"
    elif a.gens:
        spec = SL.parse_perm_gens(a.gens)
        label = f"<{a.gens}>"
    elif a.group:
        spec = SL.named_group(a.group)
        label = a.group.upper()
    else:
        ap.error("give a group name, --pres or --gens (or --list)")
    print(f"Group {label}\nConjugacy classes of subgroups (= copies of Spc(SH^c)):")
    data = prepare(spec, label, want_pres=not a.no_pres)
    print(f"\n|G| = {data['G']}, {data['nsub']} subgroups, {len(data['classes'])} conjugacy classes; "
          f"primes dividing |G|: {data['plist']}")
    names = [c["name"] for c in data["classes"]]
    print("Inclusions between different copies  P(K,p,n+d) <= P(H,p,n)   (d = chromatic shift):")
    for e in data["edges"]:
        d = str(e["hi"]) if e["lo"] == e["hi"] else f"{e['lo']}..{e['hi']} (only upper bound {e['hi']} guaranteed)"
        print(f"  p={e['p']}:  [{e['k']}] {names[e['k']]} -> [{e['l']}] {names[e['l']]}   d = {d}"
              + ("   (implied by the others)" if e["red"] else ""))
    P = a.primes or min(6, max(3, len([1 for q in first_primes(12) if q <= max(data["plist"] or [2])])))
    H = max(1, a.heights)
    if not a.no_png:
        draw_png(a.out, data, P, H, a.all_heights)
    if not a.no_html:
        write_html(a.html or re.sub(r"\.png$", "", a.out) + ".html", data, P, H)


if __name__ == "__main__":
    main()
