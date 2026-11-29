#!/usr/bin/env python3
"""
The orbit category O_G of a finite group G  (needs subgroup_lattice.py in the same folder).

Objects:    the orbits G/H, H <= G a subgroup.
Morphisms:  G-equivariant maps  f : G/H -> G/K.  Such an f is determined by f(eH) = gK, and this is
            well defined iff  H.gK = gK, i.e.   g^-1 H g <= K.   Hence
                    Hom_G(G/H, G/K)  =  (G/K)^H  =  { gK : g^-1 H g <= K }.
            (The arrow G/H -> G/K corresponds to the elements g with g^-1 H g contained in K.)
Isomorphisms:  f is an isomorphism iff g^-1 H g = K; so G/H ~ G/K iff H and K are conjugate.
Endomorphisms: End(G/H) = (G/H)^H = N_G(H)/H = W_G(H), the Weyl group of H in G (all of them are
            automorphisms).
Skeleton:   one object G/H for every conjugacy class [H] of subgroups.  There is a morphism
            G/H -> G/K iff H is subconjugate to K, i.e. some conjugate of H lies in K.

Output (HTML, self-contained):
  * view 1  "Whole category" (default): ALL objects G/H (one per subgroup, conjugate subgroups share their
                          colour) with ALL morphisms, isomorphisms marked with the congruence sign
  * view 2  "Skeleton"    one object per conjugacy class only
  * small groups: every morphism is drawn as an own arrow and labelled with an element g
    (g^-1 H g <= K); big groups: one arrow per pair with a morphism (the number of morphisms is the label)
  * click an arrow: scrollable list of all its morphisms (g, g^-1 H g, iso or not, the whole coset gK)
  * click an object: generators / presentation of H, class, N_G(H), Weyl group W_G(H)
  * the checkbox "composites" (default on) draws all arrows; switched off only the covering arrows
    (those that do not factor through a third object) remain.
  * <out>.png  static picture of the whole category, <out>_skeleton.png the skeleton

Input as in subgroup_lattice.py: a name (Z3, A4, S4, D4, Q8, Z2xZ4, S3xZ2, ...), --pres "a,b | a^4, b^2, (ab)^2",
or --gens "(0 1 2),(0 1)".

Usage:  python orbit_category.py S3
        python orbit_category.py Z2xZ4 --out orbit_Z2xZ4.html
        python orbit_category.py --pres "a,b | a^4, b^2, (ab)^2"
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subgroup_lattice as SL


# =====================================================================
#  data
# =====================================================================
def weyl_info(rep, G, n, ident):
    """order and name of W_G(H) = N_G(H)/H (name via the subgroup namer of the regular representation)"""
    N = [g for g in G if SL.conj_subgroup(rep, g) == rep]
    cosets, seen = [], set()
    for g in sorted(N):
        if g in seen:
            continue
        c = frozenset(SL.compose(g, h) for h in rep)
        seen |= c
        cosets.append((g, c))
    m = len(cosets)
    out = dict(norder=len(N), order=m, name=str(m))
    if m == 1:
        out["name"] = "1"
        return out
    try:
        where = {}
        for i, (_, c) in enumerate(cosets):
            for x in c:
                where[x] = i
        perms = []
        for g, _ in cosets:
            perms.append(tuple(where[SL.compose(g, cosets[i][0])] for i in range(m)))
        Wg = frozenset(SL.closure(perms, m))
        idm = tuple(range(m))
        ords = {x: SL.element_order(x, idm) for x in Wg}
        out["name"] = SL.make_namer([Wg], ords, m)(Wg)
    except Exception:
        out["name"] = f"group of order {m}"
    return out


def prepare(spec, label, want_pres=True, quiet=False):
    n = spec.n
    ident = tuple(range(n))
    G = sorted(SL.closure(spec.gens, n))
    Gset = set(G)
    subs = SL.all_subgroups(set(G), n)
    classes = SL.subgroup_classes(subs, set(G))
    orders = {g: SL.element_order(g, ident) for g in G}
    if spec.mode == "word":
        words = SL.element_words(set(G), spec.gens, n)
        cost = {g: len(words[g]) + 0.1 * sum(l & 1 for l in words[g]) for g in G}
    else:
        words = None
        cost = {g: sum(1 for i in range(n) if g[i] != i) for g in G}

    def elabel(g):
        if g == ident:
            return "e"
        if spec.mode == "word":
            return SL.fmt_word(words[g], spec.names, False)
        return SL.cycle_str(g, spec.offset, False)

    gi = {g: i for i, g in enumerate(G)}
    E = [elabel(g) for g in G]
    inv = {g: SL.inverse(g) for g in G}
    name_of = SL.make_namer(subs, orders, n)

    ids_sorted = sorted(subs, key=lambda H: (len(H), sorted(H)))
    sid = {H: i for i, H in enumerate(ids_sorted)}
    cls_of = {H: i for i, cl in enumerate(classes) for H in cl}
    reps = [min(cl, key=lambda H: sorted(H)) for cl in classes]
    m = len(classes)

    # generators of every subgroup, presentation of the class representatives
    gens_of = {}
    for H in ids_sorted:
        if len(H) == 1:
            gens_of[H] = ""
            continue
        g = SL.find_gens(H, n, orders, cost)
        if g is None:
            g = tuple(sorted(H - {ident})[:1])
        gens_of[H] = ", ".join(elabel(x) for x in g)
    cinfo = []
    for k, rep in enumerate(reps):
        d = dict(name=name_of(rep), order=len(rep), size=len(classes[k]), normal=len(classes[k]) == 1,
                 pres="", rep=sid[rep])
        if len(rep) > 1 and want_pres:
            g = SL.find_gens(rep, n, orders, cost)
            if g is None:
                g = tuple(sorted(rep - {ident})[:1])
            rels = SL.compute_presentation(g, n, len(rep))
            xs = SL.pick_names(len(g), set(spec.names))
            d["pres"] = "<" + ",".join(xs) + " | " + ", ".join(SL.fmt_relation(r, xs, False) for r in rels) + ">"
        d["weyl"] = weyl_info(rep, G, n, ident)
        cinfo.append(d)
        if not quiet:
            print(f"  [{k:>2}] {d['name']:<10} |H| = {d['order']:>3}  conjugates {d['size']:>3}"
                  f"  W_G(H) = {d['weyl']['name']}" + (f"   {d['pres']}" if d["pres"] else ""))
    nodes = []
    for H in ids_sorted:
        k = cls_of[H]
        nodes.append(dict(cls=k, name=cinfo[k]["name"], order=len(H), gens=gens_of[H],
                          normal=cinfo[k]["normal"], elems=sorted(gi[x] for x in H)))

    # ---- Hom(G/H, G/K) = { gK : g^-1 H g <= K }
    ups = defaultdict(list)                       # subgroup S -> all K >= S
    for S in ids_sorted:
        for K in ids_sorted:
            if len(K) >= len(S) and len(K) % len(S) == 0 and S <= K:
                ups[S].append(K)
    crep = {}                                     # K -> {g: representative of gK}
    key = lambda x: (cost[x], x)
    for K in ids_sorted:
        mp = {}
        for g in G:
            if g not in mp:
                c = [SL.compose(g, k) for k in K]
                r = min(c, key=key)
                for x in c:
                    mp[x] = r
        crep[K] = mp
    homs = defaultdict(list)
    for H in ids_sorted:
        for g in G:
            S = SL.conj_subgroup(H, inv[g])       # g^-1 H g
            for K in ups[S]:
                if crep[K][g] == g:
                    homs[(sid[H], sid[K])].append([gi[g], sid[S]])
    homs = {f"{a}|{b}": sorted(v) for (a, b), v in homs.items()}

    # ---- poset of conjugacy classes (subconjugacy) and its covering relation
    le = [[False] * m for _ in range(m)]
    for a in range(m):
        for b in range(m):
            le[a][b] = (a == b) or f"{sid[reps[a]]}|{sid[reps[b]]}" in homs
    cover = []
    for a in range(m):
        for b in range(m):
            if a != b and le[a][b] and not any(c != a and c != b and le[a][c] and le[c][b] for c in range(m)):
                cover.append([a, b])
    rank = [0] * m
    for a in sorted(range(m), key=lambda a: cinfo[a]["order"]):
        rank[a] = max([rank[c] + 1 for (c, b) in cover if b == a] or [0])
    below, above = defaultdict(list), defaultdict(list)
    for a, b in cover:
        below[b].append(a)
        above[a].append(b)
    rows = defaultdict(list)
    for a in sorted(range(m), key=lambda a: (cinfo[a]["order"], cinfo[a]["name"])):
        rows[rank[a]].append(a)
    R = len(rows)
    for sweep in range(8):
        rng = range(1, R) if sweep % 2 == 0 else range(R - 2, -1, -1)
        for r in rng:
            nb = below if sweep % 2 == 0 else above
            pos = {a: i for rr in rows for i, a in enumerate(rows[rr])}
            rows[r].sort(key=lambda a: (sum(pos[c] for c in nb[a]) / len(nb[a]) if nb[a] else pos[a], a))
    slot, dy = 120, 120
    pos_cls = {}
    for r, lst in rows.items():
        for i, a in enumerate(lst):
            pos_cls[a] = [round((i - (len(lst) - 1) / 2) * slot, 1), round(-r * dy, 1)]

    # ---- positions of all subgroups (rows = rank in the subgroup lattice)
    hedges = SL.hasse_edges(subs)
    _c, _r, lorder = SL.layout_order(subs, classes, hedges)
    for nd in nodes:
        nd["w"] = max(44, len(nd["name"]) * 8 + 18)
        nd["h"] = 26
    slotw = max(nd["w"] for nd in nodes) + 62
    pos_all = {}
    Rr = len(lorder)
    for r_, Hs in lorder.items():
        for j, H in enumerate(Hs):
            pos_all[sid[H]] = [round((j - (len(Hs) - 1) / 2) * slotw, 1), round(-r_ * 150, 1)]
    mul = None
    if len(G) <= 150:
        mul = [[gi[SL.compose(a, b)] for b in G] for a in G]
    data = dict(label=label, order=len(G), E=E, nodes=nodes, classes=cinfo, homs=homs, cover=cover,
                le=[[1 if x else 0 for x in row] for row in le], pos_cls=pos_cls, pos_all=pos_all, mul=mul, slot=slotw,
                identity=gi[ident], colors=SL.class_palette(m))
    return data


# =====================================================================
#  static picture of the skeleton
# =====================================================================
def draw_png(out, data, dpi=130):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    cl, cols = data["classes"], data["colors"]
    pos = {int(a): [p[0], -p[1]] for a, p in data["pos_cls"].items()}   # picture: bottom = trivial group
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    fig, ax = plt.subplots(figsize=(max(7, (max(xs) - min(xs)) / 95 + 3), max(5, (max(ys) - min(ys)) / 95 + 2.5)))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(min(xs) - 90, max(xs) + 90)
    ax.set_ylim(min(ys) - 90, max(ys) + 90)
    reps = [c["rep"] for c in cl]
    for a, b in data["cover"]:
        key = f"{reps[a]}|{reps[b]}"
        cnt = len(data["homs"][key])
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.add_patch(FancyArrowPatch((x0, y0 + 14), (x1, y1 - 14), arrowstyle="-|>", mutation_scale=12, lw=1.4,
                                     color="#555", shrinkA=2, shrinkB=2, zorder=1))
        ax.text((x0 + x1) / 2 + 6, (y0 + y1) / 2, str(cnt), fontsize=8, color="#222", zorder=4,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    for a, (x, y) in pos.items():
        nm = cl[a]["name"]
        w = max(44, len(nm) * 8 + 18)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 13), w, 26, boxstyle="round,pad=0,rounding_size=6",
                                    fc=cols[a], ec="black", lw=2.6 if cl[a]["normal"] else 1.0, zorder=3))
        ax.text(x, y, nm, ha="center", va="center", fontsize=9, color=SL.text_on(cols[a]), zorder=4)
        ax.text(x + w / 2 + 4, y - 8, f"W = {cl[a]['weyl']['name']}", ha="left", va="center", fontsize=7, color="0.35",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85), zorder=4)
    ax.set_title(f"Skeleton of the orbit category of {data['label']}: one object G/H per conjugacy class; "
                 f"arrow label = number of morphisms |(G/K)^H|; W = Weyl group = End(G/H)", fontsize=9)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Static picture saved: {out}")


def draw_png_all(out, data, dpi=130):
    """the whole category: every orbit G/H as an object; one arrow per pair with a morphism (covering arrows
    in grey, label = number of morphisms; isomorphisms between conjugate subgroups in green, marked with a congruence sign)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    nd, cols = data["nodes"], data["colors"]
    pos = {int(a): (p[0], -p[1]) for a, p in data["pos_all"].items()}
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    fig, ax = plt.subplots(figsize=(max(8, (max(xs) - min(xs)) / 85 + 3), max(5, (max(ys) - min(ys)) / 85 + 2.5)))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(min(xs) - 90, max(xs) + 90)
    ax.set_ylim(min(ys) - 70, max(ys) + 70)
    covers = {(a, b) for a, b in data["cover"]}
    for key, L in data["homs"].items():
        a, b = map(int, key.split("|"))
        ca, cb = nd[a]["cls"], nd[b]["cls"]
        (x0, y0), (x1, y1) = pos[a], pos[b]
        if a == b:
            continue
        if ca == cb:
            if a > b:
                continue
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="<|-|>", mutation_scale=9, lw=1.6, color="#0a7d2a",
                                         connectionstyle="arc3,rad=%.2f" % (0.0 if abs(x0 - x1) < 140 else 0.35),
                                         shrinkA=14, shrinkB=14, zorder=1))
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (0 if abs(x0 - x1) < 140 else 22), "\u2245" + (f" x{len(L)}" if len(L) > 1 else ""),
                    fontsize=9, color="#0a7d2a", ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
        elif (ca, cb) in covers:
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1.0, color="#555",
                                         shrinkA=14, shrinkB=14, alpha=0.8, zorder=1))
            ax.text(x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0), str(len(L)), fontsize=7, color="#222", ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.8))
    for i, (x, y) in pos.items():
        w = nd[i]["w"]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 13), w, 26, boxstyle="round,pad=0,rounding_size=6", fc=cols[nd[i]["cls"]],
                                    ec="black", lw=2.6 if nd[i]["normal"] else 1.0, zorder=3))
        ax.text(x, y, nd[i]["name"], ha="center", va="center", fontsize=9, color=SL.text_on(cols[nd[i]["cls"]]), zorder=4)
    ax.set_title(f"Orbit category of {data['label']}: all objects G/H; arrow label = number of morphisms |(G/K)^H|; "
                 f"green = isomorphisms (conjugate H, K); only covering arrows drawn", fontsize=9)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Static picture saved: {out}")


# =====================================================================
#  HTML
# =====================================================================
HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Orbit category of __LABELESC__</title>
<style>
 html,body{height:100%} body{font-family:Segoe UI,Arial,sans-serif;margin:0;color:#222;display:flex;flex-direction:column}
 #top{padding:8px 12px;background:#f3f5f8;border-bottom:1px solid #d5dbe3}
 h1{font-size:18px;margin:0 0 5px} h1 small{font-weight:400;color:#555;font-size:13px}
 #bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:14px} #bar button{font-size:14px;padding:3px 9px}
 #bar .seg button{border-radius:0;margin:0} #bar .seg button.on{background:#1565c0;color:#fff;border-color:#1565c0}
 .hint{color:#555;font-size:12.5px;margin-top:4px}
 #main{flex:1;display:flex;min-height:0}
 #view{flex:1;position:relative;overflow:hidden;background:#fff} svg{width:100%;height:100%;display:block;touch-action:none;cursor:grab}
 svg.panning{cursor:grabbing} .node{cursor:move} .edge{cursor:pointer}
 svg text{font-family:Segoe UI,"Segoe UI Symbol","Cambria Math",Arial,sans-serif;pointer-events:none}
 #panel{width:400px;border-left:1px solid #d5dbe3;overflow:auto;padding:10px 12px;font-size:13.5px;line-height:1.45;background:#fcfcfd}
 #panel h2{font-size:15px;margin:0 0 6px} #panel table{border-collapse:collapse;width:100%;margin-top:6px}
 #panel td,#panel th{border-bottom:1px solid #e3e6ea;padding:3px 5px;text-align:left;vertical-align:top;font-size:13px}
 #panel tr.iso td{background:#eef7ee} .ref{color:#1a4f9c;font-size:12.5px} .cong{font-weight:700;color:#0a7d2a}
 #panel code{font-family:Consolas,monospace;font-size:12.5px;background:#f0f2f5;padding:0 3px;border-radius:3px}
 #panel summary{cursor:pointer;color:#1a4f9c;font-size:12.5px} .dim{opacity:.12}
 .legend{font-size:12.5px;color:#444;margin-top:12px;line-height:1.6}
</style></head><body>
<div id="top"><h1>Orbit category of __LABELHTML__ <small>|G| = __ORDER__, __NCLS__ conjugacy classes of subgroups &middot; objects G/H &middot; Hom(G/H,G/K) = (G/K)<sup>H</sup> = { gK : g<sup>-1</sup>Hg &sube; K }</small></h1>
 <div id="bar">
  <span class="seg"><button id="vall" class="on" title="the whole category: one object G/H for every subgroup H">Whole category (all orbits G/H)</button><button id="vskel" title="skeleton: one object per conjugacy class">Skeleton (conjugacy classes)</button></span>
  <label title="draw every morphism as its own arrow, labelled with g"><input type="checkbox" id="indiv"> individual morphisms</label>
  <label title="also draw the arrows that factor through a third object"><input type="checkbox" id="comp" checked> composites</label>
  <label title="endomorphisms = Weyl group W_G(H)"><input type="checkbox" id="loops" checked> endomorphisms (loops)</label>
  <button id="zin">Zoom +</button><button id="zout">Zoom &minus;</button><button id="fit">Fit</button><button id="reset">Reset layout</button>
 </div>
 <div class="hint">drag objects &middot; drag background to pan &middot; wheel zooms &middot; click an arrow: list of its morphisms &middot; click an object: details &middot; colour = conjugacy class, bold frame = normal subgroup &middot;
 <span class="cong">&cong;</span> = isomorphism (arrows between conjugate subgroups; all endomorphisms are automorphisms).</div></div>
<div id="main"><div id="view"><svg id="svg"></svg></div><div id="panel"></div></div>
<script>
(function(){
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent){ const e = document.createElementNS(NS, tag); for(const k in attrs) e.setAttribute(k, attrs[k]); if(parent) parent.appendChild(e); return e; }
function clearEl(g){ while(g.firstChild) g.removeChild(g.firstChild); }
function esc(s){ return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }
function textOn(hex){ const c=[1,3,5].map(i=>parseInt(hex.substr(i,2),16)); return 0.299*c[0]+0.587*c[1]+0.114*c[2] > 135 ? "#000" : "#fff"; }
const svg = document.getElementById("svg"), defs = el("defs",{},svg), world = el("g",{},svg);
const gEdge = el("g",{},world), gLab = el("g",{},world), gNode = el("g",{},world);
function marker(id, color){ const m = el("marker",{id, markerWidth:11, markerHeight:11, refX:10, refY:5.5, orient:"auto-start-reverse", markerUnits:"userSpaceOnUse"},defs);
  el("path",{d:"M0,1 L10,5.5 L0,10 z", fill:color}, m); }
marker("ma","#444"); marker("mi","#0a7d2a"); marker("ms","#1565c0");
const view = {tx:0,ty:0,s:1}; let lastFit = null;
function applyView(){ world.setAttribute("transform",`translate(${view.tx},${view.ty}) scale(${view.s})`); }
function rect(){ return svg.getBoundingClientRect(); }
function toWorld(e){ const r = rect(); return {x:(e.clientX-r.left-view.tx)/view.s, y:(e.clientY-r.top-view.ty)/view.s}; }
const n = D.nodes, m = D.classes.length, repOf = D.classes.map(c => c.rep);
let mode = "all", nodes = {}, edges = [], selEdge = null, selNode = null, drag = null, pan = null;
const noff = {skel:{}, all:{}};
const nodeOfCls = {};

// ---------------------------------------------------------------- geometry
function bp(nd, ang, extra){ const hw = nd.w/2 + (extra||0), hh = nd.h/2 + (extra||0), c = Math.cos(ang), s = Math.sin(ang);
  const t = Math.min(Math.abs(c) < 1e-9 ? 1e9 : hw/Math.abs(c), Math.abs(s) < 1e-9 ? 1e9 : hh/Math.abs(s)); return [nd.x + c*t, nd.y + s*t]; }
function ptToward(nd, tx, ty, extra){ return bp(nd, Math.atan2(ty-nd.y, tx-nd.x), extra); }
function arcPath(E){
  const a = E.a, b = E.b;
  if(E.loop){ const th = E.ang, d = 0.2;
    const p0 = bp(a, th-d, 2), p1 = bp(a, th+d, 2), L = 36 + (E.k%2)*0, r0 = Math.hypot(p0[0]-a.x,p0[1]-a.y);
    const c0 = [a.x + (r0+L)*Math.cos(th-0.5*d*3), a.y + (r0+L)*Math.sin(th-0.5*d*3)], c1 = [a.x + (r0+L)*Math.cos(th+0.5*d*3), a.y + (r0+L)*Math.sin(th+0.5*d*3)];
    E.lx = a.x + (r0+L*0.95)*Math.cos(th); E.ly = a.y + (r0+L*0.95)*Math.sin(th);
    return `M${p0[0]},${p0[1]} C${c0[0]},${c0[1]} ${c1[0]},${c1[1]} ${p1[0]},${p1[1]}`; }
  const mx = (a.x+b.x)/2, my = (a.y+b.y)/2, dx = b.x-a.x, dy = b.y-a.y, L = Math.hypot(dx,dy) || 1;
  const off = E.bend || 0, cx = mx - dy/L*off*2, cy = my + dx/L*off*2;
  const p0 = ptToward(a, cx, cy, 2), p1 = ptToward(b, cx, cy, 3);
  E.lx = (p0[0] + 2*cx + p1[0])/4; E.ly = (p0[1] + 2*cy + p1[1])/4;
  return `M${p0[0]},${p0[1]} Q${cx},${cy} ${p1[0]},${p1[1]}`; }
function updateEdge(E){ const d = arcPath(E); E.path.setAttribute("d", d); E.hit.setAttribute("d", d);
  if(E.lab){ E.lab.setAttribute("x", E.lx); E.lab.setAttribute("y", E.ly + 4); if(E.labBg){ E.labBg.setAttribute("x", E.lx); E.labBg.setAttribute("y", E.ly + 4); } } }
function setPos(nd, x, y){ nd.x = x; nd.y = y; nd.g.setAttribute("transform",`translate(${x},${y})`); nd.edges.forEach(updateEdge); }

// ---------------------------------------------------------------- build
function homList(a, b){ return D.homs[a+"|"+b] || []; }
function sname(id){ return n[id].name; }
function short(s){ return s.length > 11 ? s.slice(0,10) + "…" : s; }
function build(){
  [gEdge,gLab,gNode].forEach(clearEl); nodes = {}; edges = [];
  const ids = mode === "skel" ? repOf.slice() : n.map((_,i) => i);
  ids.forEach(id => { const nd = n[id], p = (mode === "skel" ? D.pos_cls[nd.cls] : D.pos_all[id]), o = noff[mode][id] || [0,0];
    const g = el("g",{class:"node",transform:`translate(${p[0]+o[0]},${p[1]+o[1]})`},gNode);
    const N = {id, cls:nd.cls, x:p[0]+o[0], y:p[1]+o[1], bx:p[0], by:p[1], w:nd.w, h:nd.h, g, edges:[]};
    N.ring = el("rect",{x:-nd.w/2-5,y:-nd.h/2-5,width:nd.w+10,height:nd.h+10,rx:9,fill:"none",stroke:"#1565c0","stroke-width":3.5,display:"none"},g);
    el("rect",{x:-nd.w/2,y:-nd.h/2,width:nd.w,height:nd.h,rx:7,fill:D.colors[nd.cls],stroke:"#000","stroke-width":nd.normal ? 3 : 1},g);
    const t = el("text",{x:0,y:4.5,"text-anchor":"middle","font-size":13,fill:textOn(D.colors[nd.cls])},g); t.textContent = nd.name;
    const ti = el("title",{},g); ti.textContent = `G/H, H = ${nd.name}` + (nd.gens ? " = <" + nd.gens + ">" : "") + `, |H| = ${nd.order}`;
    g.addEventListener("pointerdown", e => { if(e.button > 0) return; e.stopPropagation(); const w = toWorld(e); drag = {N, ox:w.x-N.x, oy:w.y-N.y, sx:e.clientX, sy:e.clientY, moved:false};
      if(g.setPointerCapture) try{ g.setPointerCapture(e.pointerId); }catch(_){} });
    nodes[id] = N; });
  const indiv = document.getElementById("indiv").checked, comp = document.getElementById("comp").checked, loops = document.getElementById("loops").checked;
  const mk = (a, b, o) => { const E = Object.assign({a:nodes[a], b:nodes[b], ia:a, ib:b}, o);
    E.path = el("path",{fill:"none","stroke-linecap":"round",stroke:o.iso ? "#0a7d2a" : "#444","stroke-width":o.iso ? 2.6 : 1.6,opacity:0.9,
      "marker-end":"url(#" + (o.iso ? "mi" : "ma") + ")"},gEdge);
    if(o.iso && !o.loop && !o.single) E.path.setAttribute("marker-start","url(#mi)");
    if(o.iso && o.loop) E.path.setAttribute("stroke-width", 2.2);
    E.hit = el("path",{fill:"none",stroke:"transparent","stroke-width":13,class:"edge"},gEdge);
    E.hit.addEventListener("click", () => selectEdge(E)); E.hit.addEventListener("pointerdown", e => e.stopPropagation());
    const ti = el("title",{},E.hit); ti.textContent = o.tip || "";
    if(o.label){ E.labBg = el("text",{"text-anchor":"middle","font-size":o.iso ? 12.5 : 11,"font-weight":o.iso ? 700 : 500,stroke:"#fff","stroke-width":4,"stroke-linejoin":"round",fill:"#fff"},gLab); E.labBg.textContent = o.label;
      E.lab = el("text",{"text-anchor":"middle","font-size":o.iso ? 12.5 : 11,"font-weight":o.iso ? 700 : 500,fill:o.iso ? "#0a7d2a" : "#222"},gLab); E.lab.textContent = o.label; }
    E.a.edges.push(E); if(E.b !== E.a) E.b.edges.push(E); edges.push(E); updateEdge(E); return E; };
  const covers = {}; D.cover.forEach(([a,b]) => { covers[a+"|"+b] = 1; });
  // ---- arrows between different objects
  const pairs = [];
  const idl = Object.keys(nodes).map(Number);
  idl.forEach(a => idl.forEach(b => { if(a === b) return; const L = homList(a,b); if(!L.length) return;
    const ca = n[a].cls, cb = n[b].cls;
    if(ca === cb){ if(a < b) pairs.push({a,b,iso:true}); return; }
    if(!(covers[ca+"|"+cb] || comp)) return;
    pairs.push({a,b,iso:false}); }));
  const total = pairs.reduce((s,p) => s + homList(p.a,p.b).length * (p.iso ? 2 : 1), 0);
  const cb = document.getElementById("indiv"); cb.disabled = total > 400; cb.title = total > 400 ? "too many morphisms to draw each separately (" + total + ")" : "";
  const useIndiv = indiv && !cb.disabled;
  pairs.forEach(p => {
    const L = homList(p.a,p.b);
    if(p.iso && useIndiv){ [[p.a,p.b],[p.b,p.a]].forEach(([x,y]) => { const Lx = homList(x,y);
        Lx.forEach(([g,S], i) => mk(x, y, {iso:true, key:x+"|"+y, idx:i, label:"≅ " + short(D.E[g]), bend:(i-(Lx.length-1)/2)*18 + 14 + 34*(Math.max(1, Math.round(Math.abs(nodes[x].bx-nodes[y].bx)/D.slot)) - 1), single:true,
          tip:`isomorphism g = ${D.E[g]}: g⁻¹Hg = K  (G/${sname(x)} ≅ G/${sname(y)})`})); }); return; }
    if(p.iso){ const L2 = homList(p.b,p.a);
      mk(p.a, p.b, {iso:true, label:"≅" + (L.length > 1 ? " ×" + L.length : ""), key:p.a+"|"+p.b, key2:p.b+"|"+p.a, bend:30*(Math.max(1, Math.round(Math.abs(nodes[p.a].bx-nodes[p.b].bx)/D.slot)) - 1),
        tip:`${L.length} isomorphisms G/${sname(p.a)} → G/${sname(p.b)} (and as many back); click for the list`}); return; }
    if(useIndiv){ L.forEach(([g,S], i) => mk(p.a, p.b, {key:p.a+"|"+p.b, idx:i, label:short(D.E[g]), bend:(i-(L.length-1)/2)*20,
        tip:`g = ${D.E[g]}:  g⁻¹Hg = ${sname(S)} ⊆ K  (morphism ${i+1} of ${L.length})`})); }
    else mk(p.a, p.b, {key:p.a+"|"+p.b, label:L.length > 1 ? String(L.length) : "1", bend:0,
      tip:`${L.length} morphism${L.length > 1 ? "s" : ""} G/${sname(p.a)} → G/${sname(p.b)}; click for the list`}); });
  // ---- endomorphisms = Weyl group
  if(loops) idl.forEach(a => { const L = homList(a,a); if(!L.length) return; const W = D.classes[n[a].cls].weyl;
    const k = L.length, ind = useIndiv && k <= 3 && k > 1;
    const base = -Math.PI/2 + 0.55;
    if(ind) L.forEach(([g,S], i) => mk(a, a, {loop:true, iso:true, ang:base + (i - (k-1)/2)*0.62, k:i, key:a+"|"+a, idx:i, label:short(D.E[g]),
      tip:`endomorphism g = ${D.E[g]} (an automorphism, element of W_G(H) = N_G(H)/H)`}));
    else mk(a, a, {loop:true, iso:true, ang:base, k:0, key:a+"|"+a, label:k === 1 ? "id" : "W = " + W.name,
      tip:`End(G/${sname(a)}) = W_G(H) = N_G(H)/H, order ${k}; click for the list`}); });
  if(selNode !== null && !nodes[selNode]) selNode = null;
  paintSel(); }

// ---------------------------------------------------------------- panel
function elems(list){ return list.map(i => esc(D.E[i])).join(", "); }
function cosetOf(g, K){ if(!D.mul) return null; return D.nodes[K].elems.map(k => D.mul[g][k]).sort((x,y) => x-y); }
function homTable(a, b){
  const L = homList(a,b), H = n[a], K = n[b]; let s = "";
  s += `<h2>Hom(G/${esc(H.name)}, G/${esc(K.name)}) &nbsp;(${L.length} morphism${L.length !== 1 ? "s" : ""})</h2>`;
  s += `<div>H = <b>${esc(H.name)}</b>${H.gens ? " = &lang;" + esc(H.gens) + "&rang;" : ""}, K = <b>${esc(K.name)}</b>${K.gens ? " = &lang;" + esc(K.gens) + "&rang;" : ""}.<br>`;
  s += `A morphism f(eH) = gK exists iff g<sup>-1</sup>Hg &sube; K; Hom = (G/K)<sup>H</sup>${a === b ? " = N<sub>G</sub>(H)/H = W<sub>G</sub>(H)" : ""}.</div>`;
  s += `<table><tr><th>#</th><th>g (f(eH)=gK)</th><th>g<sup>-1</sup>Hg</th><th></th></tr>`;
  L.forEach(([g,S], i) => { const iso = S === b, T = n[S];
    let co = ""; const cs = cosetOf(g, b); if(cs) co = `<details><summary>gK (${cs.length} elements)</summary>${elems(cs)}</details>`;
    s += `<tr class="${iso ? "iso" : ""}"><td>${i+1}</td><td><code>${esc(D.E[g])}</code>${co}</td><td>${esc(T.name)}${T.gens ? " = &lang;" + esc(T.gens) + "&rang;" : ""}</td><td>${iso ? '<span class="cong">&cong;</span>' : ""}</td></tr>`; });
  return s + "</table>"; }
function panelEdge(E){
  let s = homTable(E.ia, E.ib);
  if(E.iso && E.ia !== E.ib) s += "<hr>" + homTable(E.ib, E.ia);
  if(E.ia !== E.ib && !E.iso) s += `<div class="ref" style="margin-top:6px">arrow exists because H is subconjugate to K (some conjugate of H lies in K).</div>`;
  if(E.iso) s += `<div class="ref" style="margin-top:6px">isomorphism iff g⁻¹Hg = K, i.e. H and K are conjugate.</div>`;
  document.getElementById("panel").innerHTML = s; }
function panelNode(id){
  const nd = n[id], c = D.classes[nd.cls], W = c.weyl;
  let s = `<h2>G/H with H = ${esc(nd.name)}</h2>`;
  s += `<div>generators: ${nd.gens ? "<code>" + esc(nd.gens) + "</code>" : "trivial group"}<br>`;
  if(c.pres) s += `presentation: <code>${esc(c.pres)}</code><br>`;
  s += `|H| = ${nd.order}; conjugacy class of H: ${c.size} subgroup${c.size !== 1 ? "s" : ""}${c.normal ? " (normal)" : ""}<br>`;
  s += `|N<sub>G</sub>(H)| = ${W.norder}; End(G/H) = N<sub>G</sub>(H)/H = W<sub>G</sub>(H) &cong; <b>${esc(W.name)}</b> (order ${W.order})</div>`;
  let out = 0, inc = 0; Object.keys(D.homs).forEach(k => { const [a,b] = k.split("|").map(Number); if(mode === "skel"){ if(a === id && repOf.includes(b)) out++; if(b === id && repOf.includes(a)) inc++; } else { if(a === id) out++; if(b === id) inc++; } });
  s += `<div style="margin-top:6px">${out} objects receive a morphism from G/H, ${inc} objects map to G/H (counting itself).</div>`;
  if(mode === "all") s += `<div>G/H &cong; G/K exactly for the ${c.size} conjugates K of H (same colour).</div>`;
  document.getElementById("panel").innerHTML = s; }
function panelHelp(){ document.getElementById("panel").innerHTML =
  `<h2>Orbit category O<sub>G</sub></h2><div>Objects: G/H. Morphisms G/H &rarr; G/K: G-maps, f(eH) = gK with g<sup>-1</sup>Hg &sube; K, i.e. Hom(G/H,G/K) = (G/K)<sup>H</sup>.<br>
  End(G/H) = N<sub>G</sub>(H)/H = W<sub>G</sub>(H) (Weyl group).<br>The skeleton keeps one object per conjugacy class.</div>
  <div class="legend"><span class="cong">&cong;</span> green: isomorphisms (f invertible &hArr; g<sup>-1</sup>Hg = K).<br>Grey arrow: morphism between non-conjugate subgroups.<br>Arrow label: number of morphisms, or &mdash; in &laquo;individual&raquo; mode &mdash; the element g.</div>`; }
function selectEdge(E){ selEdge = E; selNode = null; paintSel(); panelEdge(E); }
function selectNode(id){ selNode = id; selEdge = null; paintSel(); panelNode(id); }
function paintSel(){ Object.values(nodes).forEach(N => N.ring.setAttribute("display", N.id === selNode ? "inline" : "none"));
  edges.forEach(E => { const on = selEdge && E.key === selEdge.key && (E.idx === undefined || selEdge.idx === undefined || E.idx === selEdge.idx) && E.ia === selEdge.ia && E.ib === selEdge.ib;
    E.path.setAttribute("stroke", on ? "#1565c0" : (E.iso ? "#0a7d2a" : "#444")); E.path.setAttribute("stroke-width", on ? 3.6 : (E.iso ? (E.loop ? 2.2 : 2.6) : 1.6)); }); }

// ---------------------------------------------------------------- interaction
svg.addEventListener("pointerdown", e => { if(drag || e.button > 0) return; pan = {x:e.clientX,y:e.clientY,tx:view.tx,ty:view.ty,moved:false}; svg.classList.add("panning"); });
window.addEventListener("pointermove", e => {
  if(drag){ if(Math.abs(e.clientX-drag.sx)+Math.abs(e.clientY-drag.sy) > 4) drag.moved = true;
    if(drag.moved){ const w = toWorld(e); setPos(drag.N, w.x-drag.ox, w.y-drag.oy); noff[mode][drag.N.id] = [drag.N.x-drag.N.bx, drag.N.y-drag.N.by]; } }
  else if(pan){ if(Math.abs(e.clientX-pan.x)+Math.abs(e.clientY-pan.y) > 3) pan.moved = true; view.tx = pan.tx + e.clientX - pan.x; view.ty = pan.ty + e.clientY - pan.y; applyView(); } });
window.addEventListener("pointerup", () => { const d = drag, p = pan; drag = null; pan = null; svg.classList.remove("panning");
  if(d && !d.moved) selectNode(d.N.id); else if(p && !p.moved){ selEdge = null; selNode = null; paintSel(); panelHelp(); } });
function zoomAt(mx, my, f){ const s2 = Math.min(4, Math.max(0.05, view.s*f)), r = s2/view.s; view.tx = mx - (mx-view.tx)*r; view.ty = my - (my-view.ty)*r; view.s = s2; applyView(); }
svg.addEventListener("wheel", e => { e.preventDefault(); const r = rect(); zoomAt(e.clientX-r.left, e.clientY-r.top, Math.exp(-e.deltaY*0.0016)); }, {passive:false});
function fit(){ const r = rect(); let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9; Object.values(nodes).forEach(N => { x0=Math.min(x0,N.bx-N.w/2); x1=Math.max(x1,N.bx+N.w/2); y0=Math.min(y0,N.by-N.h/2); y1=Math.max(y1,N.by+N.h/2); });
  x0 -= 70; x1 += 70; y0 -= 80; y1 += 70; const s = Math.min(r.width/(x1-x0), r.height/(y1-y0), 1.4); view.s = s;
  view.tx = -x0*s + (r.width-(x1-x0)*s)/2; view.ty = -y0*s + (r.height-(y1-y0)*s)/2; applyView(); }
function setMode(md){ mode = md; selEdge = null; selNode = null; document.getElementById("vskel").classList.toggle("on", md === "skel"); document.getElementById("vall").classList.toggle("on", md === "all");
  initIndiv(); build(); fit(); panelHelp(); }
function initIndiv(){ // default: individual arrows when the picture is small
  const covers = {}; D.cover.forEach(([a,b]) => { covers[a+"|"+b] = 1; }); const comp = document.getElementById("comp").checked; let tot = 0;
  Object.keys(D.homs).forEach(k => { const [a,b] = k.split("|").map(Number); if(a === b) return; const ca = n[a].cls, cb = n[b].cls;
    if(mode === "skel" && !(repOf[ca] === a && repOf[cb] === b)) return;
    if(ca === cb || covers[ca+"|"+cb] || comp) tot += D.homs[k].length; });
  document.getElementById("indiv").checked = tot <= 90; }
document.getElementById("vskel").addEventListener("click", () => setMode("skel"));
document.getElementById("vall").addEventListener("click", () => setMode("all"));
["indiv","comp","loops"].forEach(id => document.getElementById(id).addEventListener("change", () => { const se = selEdge; if(id === "comp") initIndiv(); build(); selEdge = se; paintSel(); }));
document.getElementById("zin").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1.3); });
document.getElementById("zout").addEventListener("click", () => { const r = rect(); zoomAt(r.width/2, r.height/2, 1/1.3); });
document.getElementById("fit").addEventListener("click", fit);
document.getElementById("reset").addEventListener("click", () => { noff[mode] = {}; build(); fit(); });
initIndiv(); build(); fit(); panelHelp();
window.addEventListener("resize", () => {});
})();
</script></body></html>
"""


def write_html(path, data):
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = (HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__LABELESC__", esc(data["label"]).replace('"', "&quot;"))
            .replace("__LABELHTML__", esc(data["label"]))
            .replace("__ORDER__", str(data["order"])).replace("__NCLS__", str(len(data["classes"]))))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Interactive picture saved: {path}  ({len(html) // 1024} KB)")


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Orbit category O_G of a finite group (interactive HTML + PNG)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SL.LIST_TEXT)
    ap.add_argument("group", nargs="?", help="name, e.g. Z3, A4, S4, D4, Z2xZ4, S3xZ2, Q8")
    ap.add_argument("--pres", help='presentation, e.g. "a,b | a^4, b^2, (ab)^2"')
    ap.add_argument("--gens", help='permutation generators, e.g. "(0 1 2),(0 1)"')
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", help="output base name or .html path (default: <group>_orbit_category)")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--no-pres", action="store_true")
    ap.add_argument("--max-cosets", type=int, default=200000)
    a = ap.parse_args()
    if a.list:
        print(SL.LIST_TEXT)
        return
    if a.pres:
        n, gens, names = SL.group_from_presentation(a.pres, a.max_cosets)
        spec = SL.Spec(n, gens, names)
        label = "<" + a.pres.strip().strip("<>") + ">"
        stem = "group"
    elif a.gens:
        spec = SL.parse_perm_gens(a.gens)
        label = f"<{a.gens}>"
        stem = "group"
    elif a.group:
        spec = SL.named_group(a.group)
        label = a.group.upper().replace("X", "×") if re.fullmatch(r"[A-Za-z0-9 xX×]+", a.group) else a.group
        stem = re.sub(r"\W+", "_", a.group)
    else:
        ap.error("give a group name, --pres or --gens (or --list)")
    out = a.out or f"{stem}_orbit_category"
    base = out[:-5] if out.lower().endswith(".html") else out
    print(f"Orbit category of {label}")
    data = prepare(spec, label, want_pres=not a.no_pres)
    nm = sum(len(v) for v in data["homs"].values())
    print(f"|G| = {data['order']},  {len(data['nodes'])} subgroups,  {len(data['classes'])} conjugacy classes,  "
          f"{len(data['homs'])} pairs (G/H,G/K) with a morphism,  {nm} morphisms in total")
    write_html(base + ".html", data)
    if not a.no_png:
        draw_png_all(base + ".png", data)
        draw_png(base + "_skeleton.png", data)


if __name__ == "__main__":
    main()
