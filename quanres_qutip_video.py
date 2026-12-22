"""
Animated visualizations for Quantum Resolution, synchronized with
quanres_qutip_sim.py.

Keep this file in the same directory as quanres_qutip_sim.py.
The simulation models, parameters, solver, and rate-equation prediction are
imported from that module so the video does not silently use the older V1
parameter set.

Outputs:
  quanres_video1_zeno.mp4/.gif
  quanres_video2_pore.mp4/.gif
  quanres_video3_transport.mp4/.gif
  quanres_video4_robustness.mp4/.gif

MP4 is used when ffmpeg is available; otherwise GIF is used.
The diagrams are bookkeeping visualizations, not spatial maps.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
import qutip as qt

import quanres_qutip_sim as sim

FPS = 20
DPI = 110
SAVE_DIR = Path(".")
PORE = sim.PORE
NFOCK = sim.NFOCK
UNIT_FS = sim.UNIT_FS


def save(anim_obj, stem, fig):
    """Save an animation as MP4 when ffmpeg exists, otherwise GIF."""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    if animation.writers.is_available("ffmpeg"):
        path = SAVE_DIR / (stem + ".mp4")
        writer = animation.FFMpegWriter(fps=FPS, bitrate=2800)
    else:
        path = SAVE_DIR / (stem + ".gif")
        writer = animation.PillowWriter(fps=FPS)
    anim_obj.save(str(path), writer=writer, dpi=DPI)
    print("wrote", path)
    plt.close(fig)


def clock(t_units):
    fs = t_units * UNIT_FS
    if fs < 1e3:
        return "t = %.2f fs" % fs
    if fs < 1e6:
        return "t = %.2f ps" % (fs / 1e3)
    return "t = %.2f ns" % (fs / 1e6)


def video_zeno(frames=160):
    """Animate the strong-dephasing and underdamped two-level regimes."""
    Om = 1.0
    sz = qt.sigmaz()
    H = 0.5 * Om * qt.sigmax()
    Z = qt.basis(2, 1) * qt.basis(2, 1).dag() - qt.basis(2, 0) * qt.basis(2, 0).dag()
    psi0 = qt.basis(2, 0)

    zeno, under = [], []
    for ratio in (3, 10, 30, 100):
        g = ratio * Om
        geff = Om**2 / (2 * g)
        t = np.linspace(0, 4.0 / geff, 250)
        z = -np.asarray(sim.solve(H, psi0, t, [np.sqrt(g) * sz], [Z]).expect[0])
        zeno.append((geff * t, z, ratio))
    for ratio in (0.05, 0.3):
        g = ratio * Om
        t = np.linspace(0, 5.0 / g, 900)
        z = np.asarray(sim.solve(H, psi0, t, [np.sqrt(g) * sz], [Z]).expect[0])
        under.append((g * t, z, ratio))

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    xref = np.linspace(0, 4, 100)
    ax[0].plot(xref, np.exp(-xref), "k--", lw=1.3, label=r"$e^{-\Gamma_{\rm eff}t}$")
    lines = [ax[0].plot([], [], lw=2, label=r"$\gamma/\Omega$ = %g" % r)[0]
             for _, _, r in zeno]
    ax[0].set(xlim=(0, 4), ylim=(0, 1.05), xlabel=r"$\Gamma_{\rm eff}t$",
              ylabel=r"$Z(t)/Z(0)$",
              title=r"Strong dephasing: $\Gamma_{\rm eff}=\Omega^2/(2\gamma)$")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)

    ulines = [ax[1].plot([], [], lw=1.5, label=r"$\gamma/\Omega$ = %g" % r)[0]
              for _, _, r in under]
    for x, _, r in under:
        ax[1].plot(x, np.exp(-x), "--", lw=.8)
        ax[1].plot(x, -np.exp(-x), "--", lw=.8)
    ax[1].set(xlim=(0, 5), ylim=(-1.05, 1.05), xlabel=r"$\gamma t$",
              ylabel=r"$Z(t)$", title=r"Underdamped regime: $\gamma<\Omega$")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=.3)
    fig.suptitle("Quantum Zeno dynamics: suppression is a slow-transition regime",
                 fontweight="bold")
    fig.tight_layout()

    def update(frame):
        for line, (x, z, _) in zip(lines, zeno):
            k = max(2, int(frame / max(frames - 1, 1) * (len(x) - 1)) + 1)
            line.set_data(x[:k], z[:k])
        for line, (x, z, _) in zip(ulines, under):
            k = max(2, int(frame / max(frames - 1, 1) * (len(x) - 1)) + 1)
            line.set_data(x[:k], z[:k])
        return lines + ulines

    movie = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    save(movie, "quanres_video1_zeno", fig)


def video_pore(npts=240):
    """Animate the V2 pore model using the exact parameters in sim.PORE."""
    eps_r, eps_o = PORE["eps_r"], PORE["eps_o"]
    g_o, g_r, kappa, temp = PORE["g_o"], PORE["g_r"], PORE["kappa"], PORE["T"]
    scenarios = [
        (1.0, r"No gradient: $T_o/T=1.0$"),
        (0.8, r"Organic bath colder: $T_o/T=0.8$"),
        (0.6, r"Organic bath colder: $T_o/T=0.6$"),
    ]
    t = np.concatenate(([0.0], np.geomspace(0.05, 2e4, npts)))
    runs = []
    for to_ratio, label in scenarios:
        H, psi0, c_ops, e_ops = sim.build_pore_model(
            eps_r, eps_o, g_o, g_r, kappa, temp, to_ratio * temp, nf=NFOCK)
        result = sim.solve(H, psi0, t, c_ops, e_ops)
        populations = np.real(np.asarray(result.expect))
        rate_pop, go, gr = sim.pauli_prediction(
            t, eps_r, eps_o, g_o, g_r, kappa, temp, to_ratio * temp)
        denom = populations[1] + populations[2]
        selectivity = np.divide(populations[2], denom,
                                out=np.zeros_like(denom), where=denom > 1e-14)
        runs.append((to_ratio, label, populations, rate_pop, selectivity))
    print("Pore video: NFOCK=%d, G_org=%.4f, G_rock=%.4f, ratio=%.2f" %
          (NFOCK, go, gr, go / gr))

    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=(1.1, 1.0))
    xlevels = [0.5, 1.5, 2.5]
    ylevels = [-eps_r, 0.0, -eps_o]
    colors = ["gray", "tab:blue", "tab:red"]  # rock, precursor, organic
    names = ["rock", "precursor", "organic"]
    scatters, labels, curves, cursors, clocks = [], [], [], [], []
    for idx, (to_ratio, label, pops, rate_pop, selectivity) in enumerate(runs):
        top = fig.add_subplot(gs[0, idx])
        for x, y in zip(xlevels, ylevels):
            top.plot([x - .35, x + .35], [y, y], "k-", lw=2)
        scatter = top.scatter(xlevels, ylevels, s=[10, 10, 10], c=colors,
                              edgecolors="k", zorder=3, alpha=.85)
        texts = [top.text(x, y + .95, "", ha="center", fontsize=9)
                 for x, y in zip(xlevels, ylevels)]
        for x, name in zip(xlevels, names):
            top.text(x, -3.75, name, ha="center", fontsize=9)
        top.set(xlim=(0, 3), ylim=(-4.0, 1.2), xticks=[],
                ylabel=r"energy [$k_BT$]" if idx == 0 else "",
                title=label)
        clock_text = top.text(.5, .5, "", transform=top.transAxes,
                              ha="center", va="center", fontsize=10)
        scatters.append(scatter)
        labels.append(texts)
        clocks.append(clock_text)

        bottom = fig.add_subplot(gs[1, idx])
        line_set = []
        for state, (color, name) in enumerate(zip(
                ["tab:blue", "gray", "tab:red"],
                ["precursor", "rock", "organic"])):
            bottom.semilogx(t[1:], rate_pop[state, 1:], "--",
                            color=color, lw=.8, alpha=.55)
            line_set.append(bottom.semilogx([], [], color=color, lw=2,
                                            label=name)[0])
        cursor = bottom.axvline(t[1], color="k", lw=.8)
        bottom.set(xlim=(t[1], t[-1]), ylim=(0, 1.02),
                   xlabel=r"time [$\hbar/k_BT$; 21.8 fs per unit]",
                   ylabel="population" if idx == 0 else "")
        bottom.grid(alpha=.3)
        if idx == 0:
            bottom.legend(fontsize=7, loc="center left")
        curves.append(line_set)
        cursors.append(cursor)

    fig.suptitle("Pore model: transient kinetic selection and temperature-dependent relaxation",
                 fontweight="bold")
    fig.tight_layout()

    def update(frame):
        k = frame + 1
        for idx, (_, _, pops, _, _) in enumerate(runs):
            # Top diagram order is rock, precursor, organic.
            values = [pops[1, frame], pops[0, frame], pops[2, frame]]
            scatters[idx].set_sizes([max(6.0, 5200 * p) for p in values])
            for text_obj, value in zip(labels[idx], values):
                text_obj.set_text("%.0f%%" % (100 * value))
            for state, line in enumerate(curves[idx]):
                line.set_data(t[1:k + 1], pops[state, 1:k + 1])
            cursors[idx].set_xdata([t[max(frame, 1)]] * 2)
            clocks[idx].set_text(clock(t[frame]))
        return []

    movie = animation.FuncAnimation(fig, update, frames=len(t), blit=False)
    save(movie, "quanres_video2_pore", fig)


def _transport_trajectory(gphi, npts, t_end, Gtrap=.5, Gloss=.02, J=1.0,
                          E=(1.5, 0.0, -1.0)):
    """Return all five populations for the V2 absorbing-trap chain."""
    d = 5

    def op(i, j):
        return qt.basis(d, i) * qt.basis(d, j).dag()

    H = sum(E[i] * op(i, i) for i in range(3))
    H += J * (op(0, 1) + op(1, 0) + op(1, 2) + op(2, 1))
    c_ops = [np.sqrt(Gtrap) * op(3, 2)]
    c_ops += [np.sqrt(Gloss) * op(4, i) for i in range(3)]
    if gphi > 0:
        c_ops += [np.sqrt(gphi) * op(i, i) for i in range(3)]
    times = np.linspace(0.0, t_end, npts)
    populations = np.real(np.asarray(
        sim.solve(H, qt.basis(d, 0), times, c_ops, [op(i, i) for i in range(d)]).expect))
    return times, populations


def video_transport(npts=300, t_end=300.0):
    """Animate the no/intermediate/strong-dephasing ENAQT comparison."""
    gphis = [0.0, 1.4, 100.0]
    titles = ["No dephasing: localized/disordered",
              "Intermediate dephasing: transport assisted",
              "Strong dephasing: Zeno suppression"]
    runs = [_transport_trajectory(g, npts, t_end) for g in gphis]
    final_eff = [sim.enaqt_efficiency(g) for g in gphis]

    xy = np.array([[0, 0], [1, 0], [2, 0], [3.1, .7], [3.1, -.7]])
    node_colors = ["tab:blue", "tab:blue", "tab:blue", "tab:green", "gray"]
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=(1, 1))
    scatters, trap_texts, clocks = [], [], []
    for idx, gphi in enumerate(gphis):
        top = fig.add_subplot(gs[0, idx])
        for p, q in ((0, 1), (1, 2), (2, 3)):
            top.plot(*zip(xy[p], xy[q]), color="k", lw=1.2, zorder=1)
        for p in range(3):
            top.plot(*zip(xy[p], xy[4]), color="gray", lw=.6, ls=":", zorder=1)
        scatter = top.scatter(xy[:, 0], xy[:, 1], s=[10] * 5,
                              c=node_colors, edgecolors="k", zorder=3)
        for (x, y), name in zip(xy, ["site 1", "site 2", "site 3", "trap", "loss"]):
            top.text(x, y - .45 if name != "trap" else y + .62,
                     name, ha="center", fontsize=8)
        top.set(xlim=(-.7, 3.8), ylim=(-1.3, 1.5))
        top.axis("off")
        top.set_title("%s\n$\\gamma_\\phi$ = %g J" % (titles[idx], gphi), fontsize=9)
        trap_texts.append(top.text(.5, .02, "", transform=top.transAxes,
                                   ha="center", fontsize=9))
        clocks.append(top.text(.5, .97, "", transform=top.transAxes,
                               ha="center", va="top", fontsize=9))
        scatters.append(scatter)

    bottom = fig.add_subplot(gs[1, :])
    lines = [bottom.plot([], [], lw=2,
                         label=r"$\gamma_\phi$=%g J; asymptotic efficiency %.3f" %
                         (g, eff))[0] for g, eff in zip(gphis, final_eff)]
    bottom.set(xlim=(0, t_end), ylim=(0, 1.0), xlabel=r"time [$\hbar/J$]",
               ylabel="absorbing-trap population")
    bottom.legend(fontsize=8, loc="upper left")
    bottom.grid(alpha=.3)
    fig.suptitle("ENAQT: intermediate dephasing can improve transport in a disordered chain",
                 fontweight="bold")
    fig.tight_layout()

    def update(frame):
        for idx, (times, populations) in enumerate(runs):
            p = populations[:, frame]
            scatters[idx].set_sizes([max(6.0, 4200 * value) for value in p])
            trap_texts[idx].set_text("trap %.2f   loss %.2f" % (p[3], p[4]))
            clocks[idx].set_text("t = %.0f / J" % times[frame])
            lines[idx].set_data(times[:frame + 1], populations[3, :frame + 1])
        return []

    movie = animation.FuncAnimation(fig, update, frames=npts, blit=False)
    save(movie, "quanres_video3_transport", fig)


def video_robustness(npts=180):
    """Animate the V2 ENAQT sensitivity variants and the ordered control."""
    gp = np.logspace(-3, 2.5, npts)
    variants = [
        ("Default", dict()),
        ("Weaker trap", dict(Gtrap=.1)),
        ("Stronger loss", dict(Gloss=.1)),
        ("Reversed disorder", dict(E=(-1.0, .5, 1.5))),
        # Symmetry check, not an independent variant: E' = 0.5 - E (sign flip
        # plus uniform shift) leaves all site populations unchanged, so this
        # curve coincides exactly with "Default". Expected, not a bug.
        ("J = 2", dict(J=2.0)),
    ]
    data = []
    for label, kwargs in variants:
        vals = np.asarray([sim.enaqt_efficiency(g, **kwargs) for g in gp])
        data.append((label, vals))
    ordered = np.asarray([sim.enaqt_efficiency(g, disorder=False) for g in gp])
    data.append(("No-disorder control", ordered))

    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    lines = [ax.semilogx([], [], lw=1.8, marker="o", ms=2.2, label=label)[0]
             for label, _ in data]
    ax.set(xlim=(gp[0], gp[-1]), ylim=(0, 1.0),
           xlabel=r"dephasing rate $\gamma_\phi/J$",
           ylabel="absorbing-trap efficiency",
           title="Robustness: disordered variants and the ordered control")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8)
    status = ax.text(.02, .03, "", transform=ax.transAxes, va="bottom",
                     bbox=dict(facecolor="white", alpha=.8, edgecolor="0.7"))
    fig.tight_layout()

    def update(frame):
        end = max(2, int((frame + 1) / npts * len(gp)))
        for line, (_, values) in zip(lines, data):
            line.set_data(gp[:end], values[:end])
        status.set_text("Parameter sweep: %d / %d points" % (end, len(gp)))
        return lines + [status]

    movie = animation.FuncAnimation(fig, update, frames=npts, blit=False)
    save(movie, "quanres_video4_robustness", fig)


if __name__ == "__main__":
    print("Quantum Resolution video")
    print("QuTiP", getattr(qt, "__version__", "?"),
          "| NFOCK =", NFOCK, "| PORE =", PORE)
    print("Using model definitions from quanres_qutip_sim.py")
    video_zeno()
    video_pore()
    video_transport()
    video_robustness()
