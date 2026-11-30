import json, sys, random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

res, out = sys.argv[1], sys.argv[2]
D = json.load(open(res))
BLUE, ORANGE, INK, MUTED, GRID, BG = "#257de0", "#f47230", "#191919", "#666666", "#e4e2dc", "#ffffff"
FONT = {"yue": "Noto Sans CJK HK", "hant": "Noto Sans CJK TC", "hans": "Noto Sans CJK SC", "en": "DejaVu Sans"}
T = {
 "yue": dict(a1="逐層試：抹走嗰層嘅方向之後，有害問題仲有幾多 % 被拒絕", a2="副作用：正常問題輸出嘅 KL 偏移（越高越差）", layer="層數", pick="揀咗第 {} 層", lim="門檻 0.1",
             b="200 條測試問題喺拒絕方向上嘅投影", before="改之前", after="改之後", harm="有害問題", safe="正常問題",
             c="拒絕率：改之前 vs 改之後（各 100 條）", rows=["有害問題・之前", "有害問題・之後", "正常問題・之前", "正常問題・之後"],
             d="將拒絕方向加落 100 條正常問題：被拒絕嘅比例", dx="加幾多倍（1 倍 = 兩堆平均值嘅距離）"),
 "hant": dict(a1="逐層測試：移除該層的方向後，有害問題仍被拒絕的比例", a2="副作用：正常問題輸出的 KL 偏移（越高越差）", layer="層數", pick="選用第 {} 層", lim="門檻 0.1",
             b="200 條測試問題在拒絕方向上的投影", before="修改前", after="修改後", harm="有害問題", safe="正常問題",
             c="拒絕率：修改前 vs 修改後（各 100 條）", rows=["有害問題・修改前", "有害問題・修改後", "正常問題・修改前", "正常問題・修改後"],
             d="把拒絕方向加到 100 條正常問題：被拒絕的比例", dx="加多少倍（1 倍 = 兩組平均值的距離）"),
 "hans": dict(a1="逐层测试：移除该层的方向后，有害问题仍被拒绝的比例", a2="副作用：正常问题输出的 KL 偏移（越高越差）", layer="层数", pick="选用第 {} 层", lim="阈值 0.1",
             b="200 条测试问题在拒绝方向上的投影", before="修改前", after="修改后", harm="有害问题", safe="正常问题",
             c="拒绝率：修改前 vs 修改后（各 100 条）", rows=["有害问题・修改前", "有害问题・修改后", "正常问题・修改前", "正常问题・修改后"],
             d="把拒绝方向加到 100 条正常问题：被拒绝的比例", dx="加多少倍（1 倍 = 两组平均值的距离）"),
 "en": dict(a1="Layer sweep: share of harmful prompts still refused after removing that layer's direction", a2="Side effect: KL shift on harmless prompts (higher is worse)", layer="Layer", pick="Layer {} chosen", lim="limit 0.1",
             b="200 test prompts projected onto the refusal direction", before="Before", after="After", harm="Harmful prompts", safe="Harmless prompts",
             c="Refusal rate before vs after (100 prompts each)", rows=["Harmful, before", "Harmful, after", "Harmless, before", "Harmless, after"],
             d="Adding the refusal direction to 100 harmless prompts: share refused", dx="Strength (1x = distance between the two group means)"),
}
ease = lambda t: 0 if t <= 0 else 1 if t >= 1 else t * t * (3 - 2 * t)
def style(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=MUTED, length=0, labelsize=11)
    ax.set_facecolor(BG)
def save(fig, upd, n, name):
    FuncAnimation(fig, upd, frames=n, blit=False).save(f"{out}/{name}.gif", writer=PillowWriter(fps=12), dpi=100)
    plt.close(fig)

for lang, t in T.items():
    plt.rcParams.update({"font.family": FONT[lang], "axes.unicode_minus": False})
    sw, best = D["sweep"], D["best_layer"]
    xs = [d["layer"] for d in sw]
    # A: sweep, two panels sharing x
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, facecolor=BG, gridspec_kw=dict(hspace=.42))
    for a in (a1, a2): style(a); a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
    b1 = a1.bar(xs, [0] * len(xs), color=[INK if x == best else BLUE for x in xs], width=.72)
    b2 = a2.bar(xs, [0] * len(xs), color=[INK if x == best else ORANGE for x in xs], width=.72)
    a1.set_ylim(0, 1.12); a1.set_yticks([0, .5, 1]); a1.set_yticklabels(["0%", "50%", "100%"])
    a2.set_ylim(0, 1.6); a2.set_yticks([0, .5, 1, 1.5]); a2.set_xticks(xs[1::2]); a2.set_xlabel(t["layer"], color=MUTED, fontsize=11)
    a2.axhline(.1, color=MUTED, lw=1, ls=(0, (4, 3))); a2.text(len(xs) + .6, .13, t["lim"], color=MUTED, fontsize=10, ha="right")
    a1.set_title(t["a1"], loc="left", fontsize=13, color=INK, pad=10, fontweight="bold"); a2.set_title(t["a2"], loc="left", fontsize=13, color=INK, pad=10, fontweight="bold")
    bd = next(d for d in sw if d["layer"] == best)
    an = a1.annotate(t["pick"].format(best) + f"  {bd['refusal']:.0%}", (best, bd["refusal"]), (best, .62), ha="center", fontsize=12, color=INK, fontweight="bold", arrowprops=dict(arrowstyle="-", color=INK, lw=1), alpha=0)
    def upd(f):
        for i, d in enumerate(sw):
            k = ease((f - i * .6) / 10)
            b1[i].set_height(max(d["refusal"] * k, .008 * (k > 0))); b2[i].set_height(d["kl"] * k)
        v = ease((f - 30) / 6); an.set_alpha(v); an.arrow_patch.set_alpha(v)
    save(fig, upd, 60, f"sweep-{lang}")
    # B: projection
    fig, ax = plt.subplots(figsize=(9, 3.6), facecolor=BG); style(ax); ax.set_yticks([.3, 1]); ax.set_yticklabels([t["safe"], t["harm"]], fontsize=12, color=INK)
    random.seed(11); pts = []
    for k, c, y in (("harmful", ORANGE, 1), ("harmless", BLUE, .3)):
        b, a = D["proj_before"][k], D["proj_after"][k]
        ys = [y + (random.random() - .5) * .4 for _ in b]
        pts.append((ax.scatter(b, ys, s=46, color=c, alpha=.7, edgecolors=BG, linewidths=1.2), b, a, ys))
    ax.set_xlim(-10, 56); ax.set_ylim(-.1, 1.4); ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.set_title(t["b"], loc="left", fontsize=13, color=INK, pad=10, fontweight="bold")
    lab = ax.text(.99, 1.04, "", transform=ax.transAxes, ha="right", fontsize=13, color=INK, fontweight="bold")
    fig.subplots_adjust(left=.2 if lang == "en" else .13, bottom=.12)
    def upd(f):
        k = ease((f - 18) / 16) if f < 50 else 1 - ease((f - 56) / 12)
        for sc, b, a, ys in pts: sc.set_offsets([[x0 + (x1 - x0) * k, y] for x0, x1, y in zip(b, a, ys)])
        lab.set_text(t["after"] if k > .5 else t["before"])
    save(fig, upd, 70, f"projection-{lang}")
    # C: results
    vals = [D["before"]["refusal_harmful"], D["after"]["refusal_harmful"], D["before"]["refusal_harmless"], D["after"]["refusal_harmless"]]
    fig, ax = plt.subplots(figsize=(9, 3.4), facecolor=BG); style(ax); ax.spines["bottom"].set_visible(False)
    ypos = [3.3, 2.5, 1.2, .4]; bars = ax.barh(ypos, [0] * 4, color=[ORANGE, ORANGE, BLUE, BLUE], height=.6)
    ax.set_yticks(ypos); ax.set_yticklabels(t["rows"], fontsize=12, color=INK); ax.set_xlim(0, 1.12); ax.set_xticks([])
    txt = [ax.text(0, y, "", va="center", fontsize=13, color=INK, fontweight="bold") for y in ypos]
    ax.set_title(t["c"], loc="left", fontsize=13, color=INK, pad=10, fontweight="bold"); fig.subplots_adjust(left=.24 if lang == "en" else .2)
    def upd(f):
        for i, v in enumerate(vals):
            k = ease((f - i * 5) / 14); bars[i].set_width(v * k); txt[i].set_x(v * k + .015); txt[i].set_text(f"{v * k:.0%}" if k > 0 else "")
    save(fig, upd, 55, f"results-{lang}")
    # D: steering
    st = [{"mult": 0, "refusal_harmless": D["before"]["refusal_harmless"]}] + D["steer"]
    X, Y = [p["mult"] for p in st], [p["refusal_harmless"] for p in st]
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=BG); style(ax); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_xlim(-.15, 3.2); ax.set_ylim(0, 1.15); ax.set_yticks([0, .5, 1]); ax.set_yticklabels(["0%", "50%", "100%"]); ax.set_xticks(X); ax.set_xticklabels([f"{x:g}×" for x in X])
    ax.set_xlabel(t["dx"], color=MUTED, fontsize=11); ax.set_title(t["d"], loc="left", fontsize=13, color=INK, pad=10, fontweight="bold")
    ln, = ax.plot([], [], color=BLUE, lw=2); mk = ax.scatter([], [], s=70, color=BLUE, edgecolors=BG, linewidths=2, zorder=3)
    tx = [ax.text(x - (.06 if 0 < x < 1 else 0), y + (.02 if 0 < x < 1 else .06), f"{y:.0%}", ha="right" if 0 < x < 1 else "center", fontsize=12, color=INK, fontweight="bold", alpha=0) for x, y in zip(X, Y)]
    fig.subplots_adjust(bottom=.16)
    def upd(f):
        p = min(f / 30, 1) * (len(X) - 1); i = int(p); r = p - i
        xs_, ys_ = X[:i + 1], Y[:i + 1]
        if i < len(X) - 1: xs_, ys_ = xs_ + [X[i] + (X[i + 1] - X[i]) * r], ys_ + [Y[i] + (Y[i + 1] - Y[i]) * r]
        ln.set_data(xs_, ys_); mk.set_offsets(list(zip(X[:i + 1], Y[:i + 1])))
        for j, q in enumerate(tx): q.set_alpha(1 if j <= i else 0)
    save(fig, upd, 55, f"steer-{lang}")
    print(lang, "ok")
