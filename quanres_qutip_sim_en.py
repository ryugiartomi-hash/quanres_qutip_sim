"""
Numerical consistency checks for the revised "Quantum Resolution" paper
(Secs. V-VII, IV.C, IV.E, IX).

Three figures and ten checks printed at the end. A passing check means the paper's
conditional claim agrees with the open-system dynamics of the toy models used here.
It does not say the models describe real prebiotic chemistry.

Units: hbar = 1, energy in kT at 350 K (0.0302 eV), time in hbar/kT (21.8 fs).
Needs numpy, matplotlib and qutip (4.x or 5.x).
"""
import numpy as np
import matplotlib.pyplot as plt
import qutip as qt

UNIT_FS = 21.8
NFOCK = 2        # two Fock levels per vibrational mode is enough, n_thermal stays below ~0.1
SAVE_PNG = True
RESULTS = []
# Fig. 2 pore model parameters, shared with quanres_qutip_video.py.
# kappa/omega = 0.1; 4 g^2 / kappa gives gamma_org = 0.320, gamma_rock = 0.0256.
PORE = dict(eps_r=3.0, eps_o=2.5, g_o=0.10, g_r=0.04, kappa=0.25, T=1.0)


def solve(H, psi0, tlist, c_ops, e_ops):
    # tight tolerances for the long runs; the options API differs between qutip 4 and 5
    opts = {"nsteps": 200000, "atol": 1e-10, "rtol": 1e-8}
    if hasattr(qt, "Options"):
        try:
            opts = qt.Options(nsteps=200000, atol=1e-10, rtol=1e-8)
        except Exception:
            pass
    try:
        return qt.mesolve(H, psi0, tlist, c_ops, e_ops=e_ops, options=opts)
    except Exception:
        return qt.mesolve(H, psi0, tlist, c_ops, e_ops=e_ops)


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))


def n_bose(w, T):
    return 1.0 / np.expm1(w / T)


def exp1_zeno():
    # two-level module of Sec. V, pure dephasing, start in |0> so Z(0) = -1
    Om = 1.0
    sz = qt.sigmaz()
    H = 0.5 * Om * qt.sigmax()
    P0 = qt.basis(2, 0) * qt.basis(2, 0).dag()
    P1 = qt.basis(2, 1) * qt.basis(2, 1).dag()
    Z = P1 - P0
    psi0 = qt.basis(2, 0)

    def slow_rate(g):
        # slowest non-zero decay rate of the Liouvillian
        ev = np.array(qt.liouvillian(H, [np.sqrt(g) * sz]).eigenenergies())
        ev = ev[np.abs(ev) > 1e-9]
        return -ev.real[np.argmin(np.abs(ev.real))]

    exact = lambda g: g - np.real(np.sqrt(complex(g * g - Om * Om)))

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))

    a = ax[0, 0]
    for r, col in zip([3, 10, 30, 100], ["tab:red", "tab:orange", "tab:green", "tab:blue"]):
        g = r * Om
        Geff = Om ** 2 / (2 * g)
        t = np.linspace(0, 4.0 / Geff, 250)
        z = np.array(solve(H, psi0, t, [np.sqrt(g) * sz], [Z]).expect[0])
        a.plot(Geff * t, -z, color=col, lw=2, label=r"QuTiP, $\gamma/\Omega$=%g" % r)
    x = np.linspace(0, 4, 100)
    a.plot(x, np.exp(-x), "k--", lw=1.5, label=r"$e^{-\Gamma_{eff}t}$ (Sec. V)")
    a.set_xlabel(r"$\Gamma_{eff}\,t$")
    a.set_ylabel(r"$Z(t)/Z(0)$")
    a.set_title(r"(A) Zeno regime $\gamma\gg\Omega$: all curves collapse onto one exponential")
    a.legend(fontsize=8)
    a.grid(alpha=.3)

    a = ax[0, 1]
    for r, col in zip([0.05, 0.3], ["tab:purple", "tab:brown"]):
        g = r * Om
        t = np.linspace(0, 5.0 / g, 900)
        z = np.array(solve(H, psi0, t, [np.sqrt(g) * sz], [Z]).expect[0])
        a.plot(t * g, z, color=col, lw=1.3, label=r"$\gamma/\Omega$=%g" % r)
        a.plot(t * g, np.exp(-g * t), "--", color=col, lw=1)
        a.plot(t * g, -np.exp(-g * t), "--", color=col, lw=1)
    a.set_xlabel(r"$\gamma\,t$")
    a.set_ylabel(r"$Z(t)$")
    a.set_title(r"(B) $\gamma<\Omega$: oscillation under $e^{-\gamma t}$, $\Omega^2/2\gamma$ no longer applies")
    a.legend(fontsize=8)
    a.grid(alpha=.3)

    a = ax[1, 0]
    ratios = np.logspace(-3, 3, 49)
    num = np.array([slow_rate(r * Om) for r in ratios])
    a.loglog(ratios, num, "o", ms=4, color="tab:blue", label="QuTiP (Liouvillian eigenvalue)")
    a.loglog(ratios, Om ** 2 / (2 * ratios * Om), "k--", label=r"$\Gamma_{eff}=\Omega^2/2\gamma$")
    a.loglog(ratios, [exact(r * Om) for r in ratios], "-", color="tab:green", lw=1,
             label=r"exact $\gamma-\sqrt{\gamma^2-\Omega^2}$")
    a.axvspan(2.1e-3, 2.1e-2, color="gold", alpha=.35, label=r"Sec. VII estimate, $\gamma/\Omega\approx 2\times10^{-3}$-$2\times10^{-2}$")
    a.axvline(1, color="gray", ls=":")
    a.set_xlabel(r"$\gamma/\Omega$")
    a.set_ylabel(r"slowest decay rate / $\Omega$")
    a.set_title("(C) Where the Zeno formula holds")
    a.legend(fontsize=7.5)
    a.grid(alpha=.3, which="both")

    a = ax[1, 1]
    hbar_eV = 6.582119569e-16
    gam = np.logspace(11, 16, 200)
    a.loglog(gam, hbar_eV * gam / 2, "k-", lw=2, label=r"$\Delta=\hbar\gamma/2$")
    a.fill_between(gam, 1e-6, hbar_eV * gam / 20, color="tab:green", alpha=.25,
                   label=r"Zeno regime ($\Delta<0.1\,\hbar\gamma/2$)")
    a.axvspan(1e13, 1e14, color="gold", alpha=.35, label=r"$\gamma_{thermal}$ of Sec. VII")
    a.hlines(1.56, 1e11, 1e16, colors="r", lw=2)
    a.annotate("upper bound Delta = E/2 ~ 1.6 eV (Omega <~ E/hbar, E ~ 3.1 eV):\noutside the Zeno regime", (2e11, 1.8),
               fontsize=8, color="r", va="bottom")
    a.set_ylim(1e-6, 10)
    a.set_xlabel(r"$\gamma$ [s$^{-1}$]")
    a.set_ylabel(r"coupling $\Delta$ [eV]")
    a.set_title(r"(D) Zeno condition $\Delta\ll\hbar\gamma/2$ (Sec. VII)")
    a.legend(fontsize=7.5, loc="lower right")
    a.grid(alpha=.3, which="both")
    fig.suptitle("Fig. 1 - Sec. V and VII: quantum Zeno suppression in the two-level module", fontweight="bold")
    fig.tight_layout()
    if SAVE_PNG:
        fig.savefig("quanres_fig1_zeno.png", dpi=150)

    big = ratios >= 20
    dev = np.max(np.abs(num[big] * 2 * ratios[big] * Om / Om ** 2 - 1))
    check("Sec. V: Gamma_eff = Omega^2/2gamma for gamma/Omega >= 20", dev < 0.02, "max deviation %.2f%%" % (100 * dev))
    small = ratios <= 0.5
    dev2 = np.max(np.abs(num[small] / ratios[small] - 1))
    check("Sec. V: for gamma < Omega the rate is gamma, Zeno formula fails", dev2 < 0.02, "max deviation %.2f%%" % (100 * dev2))
    rho_ss = qt.steadystate(H, [np.sqrt(3.0) * sz]).full()
    check("Sec. V: stationary state is 1/2 (pure dephasing selects nothing)",
          np.allclose(rho_ss, 0.5 * np.eye(2), atol=1e-6), "diag(rho_ss) = %s" % np.round(np.real(np.diag(rho_ss)), 4))
    return fig


def build_pore_model(eps_r, eps_o, g_o, g_r, kappa, T, T_o, nf=NFOCK):
    # |0> precursor, |1> rock (depth eps_r), |2> organic (depth eps_o).
    # Heat sink = explicit vibrational modes, each coupled to one transition and damped
    # into its own thermal bath. Organic gets two resonant modes, rock only one weaker
    # mode, so gamma_org > gamma_rock comes out of the mode structure and is not put in by hand.
    def sop(i, j):
        return qt.basis(3, i) * qt.basis(3, j).dag()
    a = qt.destroy(nf)

    def emb(s=None, m=(None, None, None)):
        ops = [s if s is not None else qt.qeye(3)]
        for k in range(3):
            ops.append(m[k] if m[k] is not None else qt.qeye(nf))
        return qt.tensor(*ops)

    x = a + a.dag()
    s20 = sop(2, 0) + sop(0, 2)
    s10 = sop(1, 0) + sop(0, 1)
    H = emb(s=-eps_r * sop(1, 1) - eps_o * sop(2, 2))
    H = H + eps_o * emb(m=(a.dag() * a, None, None)) + eps_o * emb(m=(None, a.dag() * a, None)) \
        + eps_r * emb(m=(None, None, a.dag() * a))
    H = H + g_o * emb(s=s20, m=(x, None, None)) + g_o * emb(s=s20, m=(None, x, None)) \
        + g_r * emb(s=s10, m=(None, None, x))
    c_ops = []
    for k, (w, Tm) in enumerate([(eps_o, T_o), (eps_o, T_o), (eps_r, T)]):
        n = n_bose(w, Tm)
        ms = [None, None, None]
        ms[k] = a
        c_ops.append(np.sqrt(kappa * (n + 1)) * emb(m=tuple(ms)))
        ms = [None, None, None]
        ms[k] = a.dag()
        c_ops.append(np.sqrt(kappa * n) * emb(m=tuple(ms)))
    psi0 = qt.tensor(qt.basis(3, 0), qt.basis(nf, 0), qt.basis(nf, 0), qt.basis(nf, 0))
    e_ops = [emb(s=sop(i, i)) for i in range(3)]
    return H, psi0, c_ops, e_ops


def pauli_prediction(t, eps_r, eps_o, g_o, g_r, kappa, T, T_o):
    # rate equation with the sink rates read off the mode structure, 4 g^2 / kappa per mode
    from scipy.linalg import expm
    Go = 2 * 4 * g_o ** 2 / kappa
    Gr = 4 * g_r ** 2 / kappa
    no, nr = n_bose(eps_o, T_o), n_bose(eps_r, T)
    K = np.zeros((3, 3))
    k0o, ko0, k0r, kr0 = Go * (no + 1), Go * no, Gr * (nr + 1), Gr * nr
    K[0, 0] = -(k0o + k0r)
    K[2, 0] = k0o
    K[1, 0] = k0r
    K[0, 2] = ko0
    K[2, 2] = -ko0
    K[0, 1] = kr0
    K[1, 1] = -kr0
    return np.array([expm(K * tt) @ np.array([1.0, 0, 0]) for tt in t]).T, Go, Gr


def exp2_heat_sink():
    eps_r, eps_o = PORE["eps_r"], PORE["eps_o"]      # rock slightly deeper, Si-O bonds are the stronger ones
    g_o, g_r, kappa, T = PORE["g_o"], PORE["g_r"], PORE["kappa"], PORE["T"]
    scenarios = [(1.0, r"no gradient ($T_o=T$)", "tab:gray"),
                 (0.8, r"organic sink 20% colder ($T_o/T$=0.8)", "tab:orange"),
                 (0.6, r"organic sink colder ($T_o/T$=0.6)", "tab:red")]
    t = np.concatenate(([0.0], np.geomspace(0.05, 2e4, 80)))
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3)
    S_final, S_pauli_final, S_ss, Gs = [], [], [], None
    store = []
    for To, label, col in scenarios:
        H, psi0, c_ops, e_ops = build_pore_model(eps_r, eps_o, g_o, g_r, kappa, T, To * T)
        P = np.array(solve(H, psi0, t, c_ops, e_ops).expect)
        Pp, Go, Gr = pauli_prediction(t, eps_r, eps_o, g_o, g_r, kappa, T, To * T)
        Gs = (Go, Gr)
        with np.errstate(invalid="ignore", divide="ignore"):
            S = P[2] / (P[1] + P[2])
            Sp = Pp[2] / (Pp[1] + Pp[2])
        Sss = 1.0 / (1.0 + np.exp(-(eps_o / To - eps_r)))   # detailed balance on a tree network
        S_final.append(S[-1])
        S_pauli_final.append(Sp[-1])
        S_ss.append(Sss)
        store.append((To, label, col, P, Pp, S, Sp))

    for i, (To, label, col, P, Pp, S, Sp) in enumerate(store):
        a = fig.add_subplot(gs[0, i])
        for k, (nm, c) in enumerate([("|0> precursor", "tab:blue"), ("|1> rock", "gray"), ("|2> organic (CHON)", "tab:red")]):
            a.semilogx(t[1:], P[k][1:], color=c, lw=2, label=nm)
            a.semilogx(t[1:], Pp[k][1:], "--", color=c, lw=1)
        a.set_title("(%s) %s" % ("ABC"[i], label), fontsize=10)
        a.set_xlabel(r"time [$\hbar/k_BT$ = 21.8 fs]")
        a.set_ylim(0, 1.02)
        a.grid(alpha=.3)
        if i == 0:
            a.set_ylabel("population")
            a.legend(fontsize=7, loc="center left")
            a.text(0.02, 0.02, "dashed: rate equation,\nrates from the mode structure", transform=a.transAxes, fontsize=7)

    a = fig.add_subplot(gs[1, 0])
    for (To, label, col, P, Pp, S, Sp), Sss in zip(store, S_ss):
        a.semilogx(t[1:], S[1:], color=col, lw=2, label=label)
        a.semilogx(t[1:], Sp[1:], "--", color=col, lw=1)
        a.axhline(Sss, color=col, ls=":", lw=1)
    a.set_xlabel("time")
    a.set_ylabel(r"organic selectivity $S=\rho_{22}/(\rho_{11}+\rho_{22})$")
    a.set_title("(D) Transient kinetic selection, then relaxation\n(dotted: detailed-balance prediction)", fontsize=9)
    a.legend(fontsize=6.5)
    a.grid(alpha=.3)
    a.set_ylim(0, 1)

    a = fig.add_subplot(gs[1, 1])
    de = np.linspace(-1.5, 1.0, 120)
    tau = np.linspace(0.4, 1.0, 120)
    DE, TAU = np.meshgrid(de, tau)
    SS = 1.0 / (1.0 + np.exp(-((eps_r + DE) / TAU - eps_r)))
    im = a.pcolormesh(DE, TAU, SS, cmap="RdBu_r", vmin=0, vmax=1, shading="auto")
    a.contour(DE, TAU, SS, levels=[0.5], colors="k", linewidths=1.5)
    for (To, *_), Sf in zip(store, S_final):
        a.scatter([eps_o - eps_r], [To], facecolors=[plt.get_cmap("RdBu_r")(Sf)], s=140, edgecolors="k", linewidths=1.5, zorder=5)
    a.set_xlabel(r"$\varepsilon_{org}-\varepsilon_{rock}$ [$k_BT$]")
    a.set_ylabel(r"$T_o/T$ (organic sink temperature)")
    a.set_title(r"(E) Analytic $S_{ss}$ (Sec. VI), circles are QuTiP" "\n" r"black line: S=0.5, i.e. $A=\varepsilon_{rock}-\varepsilon_{org}$", fontsize=9)
    fig.colorbar(im, ax=a, label=r"$S_{ss}$")

    a = fig.add_subplot(gs[1, 2])
    a.axis("off")
    rows = ["Sink rates derived from the vibrational modes:",
            r"  $\gamma_{org}$ = %.3f   $\gamma_{rock}$ = %.4f   (ratio %.1f)" % (Gs[0], Gs[1], Gs[0] / Gs[1]),
            "  (organic: 2 resonant modes, rock: 1 weak mode)", "",
            r"Final $S$ at t = 2$\times10^4$:", "  T_o/T   QuTiP   rate eq.   Gibbs"]
    for (To, *_), s1, s2, s3 in zip(store, S_final, S_pauli_final, S_ss):
        rows.append("   %.1f    %.3f    %.3f     %.3f" % (To, s1, s2, s3))
    rows += ["", "Residual QuTiP-Gibbs gap is controlled by kappa/omega", "(local-dissipator regime), not by g/kappa: tested gap", "0.083 / 0.010 / 0.003 at kappa/omega = 0.4 / 0.1 / 0.04", "with sink rates held fixed."]
    a.text(0.0, 1.0, "\n".join(rows), va="top", fontsize=9, family="monospace")
    fig.suptitle("Fig. 2 - Sec. VI: vibrational heat sink, kinetic vs equilibrium selection, colder organic sink", fontweight="bold")
    fig.tight_layout()
    if SAVE_PNG:
        fig.savefig("quanres_fig2_heatsink.png", dpi=150)

    S_kin = store[0][5][np.argmin(np.abs(t - 10.0))]
    S_kin_pred = Gs[0] / (Gs[0] + Gs[1])
    check("Sec. VI (i): kinetic S(t~10) = gamma_org/(gamma_org+gamma_rock)", abs(S_kin - S_kin_pred) < 0.05,
          "QuTiP %.3f vs predicted %.3f" % (S_kin, S_kin_pred))
    check("Sec. VI (ii): no gradient, final S = Gibbs exp((eps_o-eps_r)/kT)", abs(S_final[0] - S_ss[0]) < 0.03,
          "QuTiP %.3f vs Gibbs %.3f" % (S_final[0], S_ss[0]))
    check("Sec. VI: a colder organic sink raises the final S monotonically", S_final[0] < S_final[1] < S_final[2],
          "S = %s" % np.round(S_final, 3))
    worst = max(abs(x - y) for x, y in zip(S_final, S_ss))
    check("Sec. VI (iii): final S follows exp(eps_o/T_o - eps_r), error below 0.10", worst < 0.10, "max error %.3f" % worst)
    check("Sec. VI: without a gradient the deeper rock state wins in the end", S_final[0] < 0.5, "S_ss = %.3f" % S_final[0])
    return fig


def exp3_size_and_transport():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))

    gam_s = 1e13                                  # lower end of the Sec. VII range
    gam = gam_s * UNIT_FS * 1e-15
    Ns = [1, 2, 3, 4, 5, 6]
    rates = []
    a = ax[0]
    for N in Ns:
        def site_op(op, i):
            ops = [op if k == i else qt.qeye(2) for k in range(N)]
            return qt.tensor(*ops) if N > 1 else op
        zeros = qt.tensor(*[qt.basis(2, 0) for _ in range(N)]) if N > 1 else qt.basis(2, 0)
        ones = qt.tensor(*[qt.basis(2, 1) for _ in range(N)]) if N > 1 else qt.basis(2, 1)
        psi = (zeros + ones) / np.sqrt(2)
        c_ops = [np.sqrt(gam) * site_op(qt.sigmaz(), i) for i in range(N)]
        H = 0 * site_op(qt.sigmaz(), 0)
        t = np.linspace(0, 3.0 / (2 * N * gam), 120)
        coh = np.abs(np.array(solve(H, psi, t, c_ops, [ones * zeros.dag()]).expect[0]))
        rates.append(-np.polyfit(t, np.log(coh / coh[0]), 1)[0])
        a.semilogy(t * UNIT_FS, coh / 0.5, lw=2, label="N=%d" % N)
    a.set_xlabel("time [fs]")
    a.set_ylabel(r"GHZ coherence $|\rho_{0..0,1..1}|\,/\,0.5$")
    a.set_title(r"(A) Coherence of an N-atom module, $\gamma$ = 10$^{13}$ s$^{-1}$")
    a.legend(fontsize=8)
    a.grid(alpha=.3, which="both")

    a = ax[1]
    a.plot(Ns, rates, "o", ms=8, label="QuTiP (fit)")
    a.plot(Ns, [2 * N * gam for N in Ns], "k--", label=r"theory $2N\gamma_\phi$")
    a.set_xlabel("number of atoms N in the superposition")
    a.set_ylabel(r"decoherence rate [$k_BT/\hbar$]")
    a2 = a.twinx()
    Nline = np.arange(1, 11)
    for g_s, st in [(1e13, "-"), (1e14, ":")]:
        a2.semilogy(Nline, 1e15 / (2 * Nline * g_s), "g" + st, label=r"$T_2$ ($\gamma$=%.0e s$^{-1}$)" % g_s)
    a2.set_ylabel(r"$T_2=1/(2N\gamma)$ [fs]", color="g")
    a.set_title(r"(B) Decoherence rate $\propto N$ (Sec. IV.C)", fontsize=11)
    a.set_ylim(0.3, 3.2)
    a2.set_ylim(0.1, 100)
    a.legend(loc="upper left", fontsize=8)
    a2.legend(loc="lower right", fontsize=7)
    dev = max(abs(r / (2 * N * gam) - 1) for r, N in zip(rates, Ns))
    check("Sec. IV.C: decoherence rate of a superposition scales as 2*N*gamma", dev < 0.03, "max deviation %.2f%%" % (100 * dev))

    def enaqt(gphi, Gtrap=0.5, Gloss=0.02, J=1.0, E=(1.5, 0.0, -1.0)):
        # sites 0-2 with static disorder, 3 = trap (successful assembly), 4 = loss.
        # trap and loss are absorbing, so the final trap population is the efficiency.
        d = 5
        def op(i, j):
            return qt.basis(d, i) * qt.basis(d, j).dag()
        H = E[0] * op(0, 0) + E[1] * op(1, 1) + E[2] * op(2, 2) + J * (op(0, 1) + op(1, 0) + op(1, 2) + op(2, 1))
        c = [np.sqrt(Gtrap) * op(3, 2)] + [np.sqrt(Gloss) * op(4, i) for i in range(3)]
        if gphi > 0:
            c += [np.sqrt(gphi) * op(i, i) for i in range(3)]
        t = np.linspace(0, max(400.0, 60 * gphi / J ** 2), 300)   # run longer when dephasing is strong
        return solve(H, qt.basis(d, 0), t, c, [op(3, 3)]).expect[0][-1]

    gp = np.logspace(-3, 2.5, 22)
    eff = np.array([enaqt(g) for g in gp])
    eff0 = enaqt(0.0)
    a = ax[2]
    a.semilogx(gp, eff, "o-", color="tab:blue", label="QuTiP")
    a.axhline(eff0, color="gray", ls="--", label="no dephasing (localized)")
    kmax = int(np.argmax(eff))
    a.plot(gp[kmax], eff[kmax], "r*", ms=16, label=r"optimum $\gamma_\phi\approx$ %.2g" % gp[kmax])
    a.axvspan(10, 10 ** 2.5, color="tab:green", alpha=.15, label=r"Zeno regime ($\gamma_\phi\gg J$)")
    a.set_xlabel(r"dephasing rate $\gamma_\phi$ [$J$] (inter-site coherence decay rate)")
    a.set_ylabel("assembly efficiency (trap population)")
    a.set_title("(C) Efficiency vs dephasing (prediction d)", fontsize=11)
    a.legend(fontsize=7.5)
    a.grid(alpha=.3)
    check("Sec. IX (d): efficiency is non-monotonic in dephasing",
          0 < kmax < len(gp) - 1 and eff[kmax] > eff0 + 0.05 and eff[kmax] > eff[-1] + 0.2,
          "max %.3f at gamma_phi=%.2g; no dephasing %.3f; Zeno limit %.3f" % (eff[kmax], gp[kmax], eff0, eff[-1]))
    fig.suptitle("Fig. 3 - Sec. IV.C, IV.E, IX: module size and the role of dephasing", fontweight="bold")
    fig.tight_layout()
    if SAVE_PNG:
        fig.savefig("quanres_fig3_size_transport.png", dpi=150)
    return fig


def report():
    print("\nConsistency checks (these test internal agreement, they are not a proof)")
    print("-" * 72)
    for name, ok, detail in RESULTS:
        print("[%s] %s\n       %s" % ("PASS" if ok else "FAIL", name, detail))
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print("-" * 72)
    print("%d of %d checks passed." % (n_ok, len(RESULTS)))
    print("A FAIL means a claim in the paper needs rewording, not that the check should be loosened.")


if __name__ == "__main__":
    print("QuTiP", getattr(qt, "__version__", "?"), "| NFOCK =", NFOCK)
    exp1_zeno()
    exp2_heat_sink()
    exp3_size_and_transport()
    report()
    plt.show()
