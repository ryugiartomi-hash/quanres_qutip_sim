"""
Animated versions of the QuTiP runs in quanres_qutip_sim_en.py.

Same models and parameters; the pore model and the rate equation are imported from
that file, so keep both in one folder. Nothing is shown on screen, three mp4 files
are written to the current folder (gif instead if ffmpeg is not installed).

    python quanres_qutip_video.py

Circle areas in the level and node diagrams are proportional to population. They are
bookkeeping pictures, not spatial maps; the models have no geometry.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import qutip as qt

from quanres_qutip_sim_en import build_pore_model, pauli_prediction, solve, UNIT_FS, PORE

FPS = 20
DPI = 110


def save(anim, name, fig):
    if animation.writers.is_available("ffmpeg"):
        out = name + ".mp4"
        anim.save(out, writer=animation.FFMpegWriter(fps=FPS, bitrate=2800), dpi=DPI)
    else:
        out = name + ".gif"
        anim.save(out, writer=animation.PillowWriter(fps=FPS), dpi=DPI)
    print("wrote", out)
    plt.close(fig)


def clock(t_units):
    ps = t_units * UNIT_FS * 1e-3
    return "t = %.2f ps" % ps if ps < 1000 else "t = %.2f ns" % (ps / 1000)


def video_zeno(frames=160):
    Om = 1.0
    sz = qt.sigmaz()
    H = 0.5 * Om * qt.sigmax()
    Z = qt.basis(2, 1) * qt.basis(2, 1).dag() - qt.basis(2, 0) * qt.basis(2, 0).dag()
    psi0 = qt.basis(2, 0)

    zeno = []
    for r, col in zip([3, 10, 30, 100], ["tab:red", "tab:orange", "tab:green", "tab:blue"]):
        g = r * Om
        Geff = Om ** 2 / (2 * g)
        t = np.linspace(0, 4.0 / Geff, 250)
        z = -np.array(solve(H, psi0, t, [np.sqrt(g) * sz], [Z]).expect[0])
        zeno.append((Geff * t, z, col, r))
    under = []
    for r, col in zip([0.05, 0.3], ["tab:purple", "tab:brown"]):
        g = r * Om
        t = np.linspace(0, 5.0 / g, 900)
        z = np.array(solve(H, psi0, t, [np.sqrt(g) * sz], [Z]).expect[0])
        under.append((g * t, z, col, r))

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    a = ax[0]
    xs = np.linspace(0, 4, 100)
    a.plot(xs, np.exp(-xs), "k--", lw=1.3, label=r"$e^{-\Gamma_{eff}t}$")
    lines = [a.plot([], [], color=c, lw=2, label=r"$\gamma/\Omega$ = %g" % r)[0] for _, _, c, r in zeno]
    a.set_xlim(0, 4)
    a.set_ylim(0, 1.05)
    a.set_xlabel(r"$\Gamma_{eff}\,t$")
    a.set_ylabel(r"$Z(t)/Z(0)$")
    a.set_title(r"Zeno regime $\gamma\gg\Omega$: slow, exponential")
    a.legend(fontsize=8)
    a.grid(alpha=.3)
    b = ax[1]
    ulines = [b.plot([], [], color=c, lw=1.3, label=r"$\gamma/\Omega$ = %g" % r)[0] for _, _, c, r in under]
    for x, z, c, r in under:
        b.plot(x, np.exp(-x), "--", color=c, lw=.8)
        b.plot(x, -np.exp(-x), "--", color=c, lw=.8)
    b.set_xlim(0, 5)
    b.set_ylim(-1.05, 1.05)
    b.set_xlabel(r"$\gamma\,t$")
    b.set_ylabel(r"$Z(t)$")
    b.set_title(r"$\gamma<\Omega$: oscillation under $e^{-\gamma t}$, no Zeno suppression")
    b.legend(fontsize=8)
    b.grid(alpha=.3)
    fig.suptitle("Two-level module (Sec. V): the quantum Zeno effect only slows transitions", fontweight="bold")
    fig.tight_layout()

    def upd(f):
        for ln, (x, z, c, r) in zip(lines, zeno):
            k = int(f / (frames - 1) * (len(x) - 1)) + 1
            ln.set_data(x[:k], z[:k])
        for ln, (x, z, c, r) in zip(ulines, under):
            k = int(f / (frames - 1) * (len(x) - 1)) + 1
            ln.set_data(x[:k], z[:k])
        return lines + ulines

    save(animation.FuncAnimation(fig, upd, frames=frames, blit=False), "quanres_video1_zeno", fig)


def video_pore(npts=240):
    eps_r, eps_o = PORE["eps_r"], PORE["eps_o"]      # same parameters as Fig. 2 (shared dict in quanres_qutip_sim_en.py)
    g_o, g_r, kappa, T = PORE["g_o"], PORE["g_r"], PORE["kappa"], PORE["T"]
    scen = [(1.0, "no gradient ($T_o=T$)"), (0.8, "organic sink 20% colder"), (0.6, "organic sink much colder")]
    t = np.concatenate(([0.0], np.geomspace(0.05, 2e4, npts)))
    runs = []
    for To, label in scen:
        H, psi0, c_ops, e_ops = build_pore_model(eps_r, eps_o, g_o, g_r, kappa, T, To * T)
        P = np.array(solve(H, psi0, t, c_ops, e_ops).expect)
        Pp, _, _ = pauli_prediction(t, eps_r, eps_o, g_o, g_r, kappa, T, To * T)
        runs.append((To, label, P, Pp))

    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
    cols = ["tab:gray", "tab:blue", "tab:red"]            # rock, precursor, organic
    ypos = [-eps_r, 0.0, -eps_o]
    xpos = [0.5, 1.5, 2.5]
    names = ["rock", "precursor", "organic"]
    scats, texts, curves, cursors, clocks = [], [], [], [], []
    for i, (To, label, P, Pp) in enumerate(runs):
        a = fig.add_subplot(gs[0, i])
        for x, y in zip(xpos, ypos):
            a.plot([x - .35, x + .35], [y, y], "k-", lw=2)
        sc = a.scatter(xpos, ypos, s=[10, 10, 10], c=cols, edgecolors="k", zorder=3, alpha=.85)
        tx = [a.text(x, y + 0.95, "", ha="center", fontsize=9) for x, y in zip(xpos, ypos)]
        for x, nm in zip(xpos, names):
            a.text(x, -3.75, nm, ha="center", fontsize=9)
        a.set_xlim(0, 3)
        a.set_ylim(-4.0, 1.2)
        a.set_xticks([])
        a.set_ylabel(r"energy [$k_BT$]" if i == 0 else "")
        a.set_title(label, fontsize=10)
        clocks.append(a.text(0.5, 0.5, "", transform=a.transAxes, ha="center", va="center", fontsize=10))
        scats.append(sc)
        texts.append(tx)
        b = fig.add_subplot(gs[1, i])
        ls = []
        for k, (c, nm) in enumerate(zip(["tab:blue", "gray", "tab:red"], ["|0> precursor", "|1> rock", "|2> organic"])):
            b.semilogx(t[1:], Pp[k][1:], "--", color=c, lw=.8, alpha=.6)
            ls.append(b.semilogx([], [], color=c, lw=2, label=nm)[0])
        cur = b.axvline(t[1], color="k", lw=.8)
        b.set_xlim(t[1], t[-1])
        b.set_ylim(0, 1.02)
        b.set_xlabel(r"time [$\hbar/k_BT$ = 21.8 fs]")
        b.set_ylabel("population" if i == 0 else "")
        b.grid(alpha=.3)
        if i == 0:
            b.legend(fontsize=7, loc="center left")
        curves.append(ls)
        cursors.append(cur)
    fig.suptitle("Sec. VI: vibrational heat sink. Kinetic organic selection first, equilibrium later (dashed: rate equation)", fontweight="bold")
    fig.tight_layout()

    def upd(f):
        k = f + 1
        for i, (To, label, P, Pp) in enumerate(runs):
            pops = [P[1][f], P[0][f], P[2][f]]             # rock, precursor, organic
            scats[i].set_sizes([max(6.0, 5200 * p) for p in pops])
            for tx, p in zip(texts[i], pops):
                tx.set_text("%.0f%%" % (100 * p))
            for j, ln in enumerate(curves[i]):
                ln.set_data(t[1:k + 1], P[j][1:k + 1])
            cursors[i].set_xdata([t[max(f, 1)]] * 2)
            clocks[i].set_text(clock(t[f]))
        return []

    save(animation.FuncAnimation(fig, upd, frames=len(t), blit=False), "quanres_video2_pore", fig)


def video_transport(npts=300, t_end=300.0):
    gphis = [0.0, 1.4, 100.0]
    titles = ["no dephasing: localized", "intermediate dephasing: transport", "strong dephasing: Zeno freezing"]
    Gtrap, Gloss, J, E = 0.5, 0.02, 1.0, (1.5, 0.0, -1.0)
    d = 5

    def op(i, j):
        return qt.basis(d, i) * qt.basis(d, j).dag()

    def run(gphi, tend, n):
        H = E[0] * op(0, 0) + E[1] * op(1, 1) + E[2] * op(2, 2) + J * (op(0, 1) + op(1, 0) + op(1, 2) + op(2, 1))
        c = [np.sqrt(Gtrap) * op(3, 2)] + [np.sqrt(Gloss) * op(4, i) for i in range(3)]
        if gphi > 0:
            c += [np.sqrt(gphi) * op(i, i) for i in range(3)]
        t = np.linspace(0, tend, n)
        return t, np.array(solve(H, qt.basis(d, 0), t, c, [op(i, i) for i in range(d)]).expect)

    t = np.linspace(0, t_end, npts)
    data = [run(g, t_end, npts)[1] for g in gphis]
    final = [run(g, max(400.0, 60 * g / J ** 2), 300)[1][3][-1] for g in gphis]   # efficiency at t -> infinity

    xy = np.array([[0, 0], [1, 0], [2, 0], [3.1, 0.7], [3.1, -0.7]])
    ncol = ["tab:blue", "tab:blue", "tab:blue", "tab:green", "gray"]
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    scats, trapt, clk = [], [], []
    for i in range(3):
        a = fig.add_subplot(gs[0, i])
        for p, q in [(0, 1), (1, 2), (2, 3)]:
            a.plot(*zip(xy[p], xy[q]), color="k", lw=1.2, zorder=1)
        for p in range(3):
            a.plot(*zip(xy[p], xy[4]), color="gray", lw=.6, ls=":", zorder=1)
        sc = a.scatter(xy[:, 0], xy[:, 1], s=[10] * 5, c=ncol, edgecolors="k", zorder=3, alpha=.85)
        for (x, y), nm in zip(xy, ["site 1", "site 2", "site 3", "trap", "loss"]):
            a.text(x, y - 0.45 if nm != "trap" else y + 0.62, nm, ha="center", fontsize=8)
        a.set_xlim(-0.7, 3.8)
        a.set_ylim(-1.3, 1.5)
        a.axis("off")
        a.set_title(r"%s  ($\gamma_\phi$ = %g J)" % (titles[i], gphis[i]), fontsize=10)
        trapt.append(a.text(0.5, 0.02, "", transform=a.transAxes, ha="center", fontsize=10))
        clk.append(a.text(0.5, 0.97, "", transform=a.transAxes, ha="center", va="top", fontsize=9))
        scats.append(sc)
    b = fig.add_subplot(gs[1, :])
    blines = [b.plot([], [], lw=2, label=r"$\gamma_\phi$ = %g J (final efficiency %.2f)" % (g, fe))[0]
              for g, fe in zip(gphis, final)]
    b.set_xlim(0, t_end)
    b.set_ylim(0, 0.95)
    b.set_xlabel(r"time [$\hbar/J$]")
    b.set_ylabel("trap population")
    b.legend(fontsize=9, loc="upper left")
    b.grid(alpha=.3)
    fig.suptitle("Assembly efficiency vs dephasing (Sec. IV.E, prediction d): the best transport is at intermediate dephasing", fontweight="bold")
    fig.tight_layout()

    def upd(f):
        for i in range(3):
            pops = data[i][:, f]
            scats[i].set_sizes([max(6.0, 4200 * p) for p in pops])
            trapt[i].set_text("trap %.2f   loss %.2f" % (pops[3], pops[4]))
            clk[i].set_text("t = %.0f / J" % t[f])
            blines[i].set_data(t[:f + 1], data[i][3][:f + 1])
        return []

    save(animation.FuncAnimation(fig, upd, frames=npts, blit=False), "quanres_video3_transport", fig)


if __name__ == "__main__":
    video_zeno()
    video_pore()
    video_transport()
