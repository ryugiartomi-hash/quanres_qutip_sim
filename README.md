# Quantum Resolution: Open-System Lindblad Simulations

Numerical consistency checks, open-system quantum simulations, and time-evolution animations accompanying the theoretical paper:

**"Quantum Resolution to the Statistical-Thermodynamic Paradox in the Existence of Life: An Open-System Lindblad Model of Prebiotic Assembly"**

*Author: Ryu Pratama Giartomi*

## Overview

This repository contains Python scripts using **QuTiP** to investigate analytical results and open-system Lindblad dynamics presented in the theoretical paper.

The simulations generate four static figures (`quanres_fig*.png`), four dynamical animations (`quanres_video*.mp4`), and execute 19 internal consistency checks covering:

1. **Quantum Zeno Regime (Secs. V & VII):** Suppression of transition rates (Γ_eff = Ω² / 2γ) under strong pure dephasing (γ ≫ Ω), alongside the breakdown of the overdamped approximation in the underdamped regime.

2. **Vibrational Heat-Sink & Flux-Guided Selection (Sec. VI):** Multi-level dynamics comparing inorganic silica (`|1⟩`) and organic CHON (`|2⟩`) configurations under transient kinetic selection and thermal/free-energy gradients.

3. **Module Size Scaling & ENAQT (Secs. IV.C, IV.E & IX):** Decoherence scaling (∝ 2Nγφ) for N-atom superpositions and non-monotonic transport efficiency across dephasing rates.

4. **Robustness Analysis:** Parameter sensitivity of the analytical-versus-QuTiP selectivity gap and ENAQT trapping efficiency across five parameter variations, together with an ordered (no-disorder) control.

## Requirements

* Python 3.8+
* `numpy`
* `matplotlib`
* `qutip` (v4.x or v5.x)
* `scipy`
* **FFmpeg** (optional; required to export animations as `.mp4`. Falls back to `.gif` via Pillow if unavailable.)

Install Python dependencies via:

```bash
pip install numpy matplotlib scipy qutip
```

## Usage

### 1. Static Figures & Consistency Checks

Run the primary simulation script:

```bash
python quanres_qutip_sim.py
```

This generates four summary figures:

* `quanres_fig1_zeno.png`
* `quanres_fig2_heatsink.png`
* `quanres_fig3_size_transport.png`
* `quanres_fig4_robustness.png`

The script also prints the results of 19 internal consistency checks to the console.

### 2. Time-Evolution Animations

Ensure `quanres_qutip_sim.py` is in the same directory, then run:

```bash
python quanres_qutip_video-1.py
```

This renders four dynamical animations:

* `quanres_video1_zeno.mp4`
* `quanres_video2_pore.mp4`
* `quanres_video3_transport.mp4`
* `quanres_video4_robustness.mp4`

## Simulation Outputs & Animations

### 1. Quantum Zeno Suppression (Secs. V & VII)

**Video Animation:** [Watch `quanres_video1_zeno.mp4`](quanres_video1_zeno.mp4)

![Fig. 1 - Quantum Zeno Suppression](quanres_fig1_zeno.png)

### 2. Vibrational Heat-Sink & Kinetic vs. Equilibrium Selection (Sec. VI)

**Video Animation:** [Watch `quanres_video2_pore.mp4`](quanres_video2_pore.mp4)

![Fig. 2 - Vibrational Heat Sink](quanres_fig2_heatsink.png)

### 3. Module Size Scaling & ENAQT Transport (Secs. IV.C, IV.E & IX)

**Video Animation:** [Watch `quanres_video3_transport.mp4`](quanres_video3_transport.mp4)

![Fig. 3 - Size Scaling and ENAQT](quanres_fig3_size_transport.png)

### 4. Robustness Analysis: Selectivity Gap & ENAQT Sensitivity

**Video Animation:** [Watch `quanres_video4_robustness.mp4](quanres_video4_robustness.mp4)

![Fig. 4 - Robustness Analysis](quanres_fig4_robustness.png)

Figure 4 presents two complementary robustness assessments:

* **Panel A:** Maximum absolute analytical-versus-QuTiP selectivity gap across the parameter grid, highlighting the region where the discrepancy remains small.
* **Panel B:** ENAQT trapping-efficiency sensitivity across five parameter variants and an ordered (no-disorder) control.

## ENAQT Method Validation

The repository includes `enaqt_method_validation.py`, a standalone utility for comparing the original time-propagation method with the integrated transient-Liouvillian formulation.

Run the default validation:

```bash
python enaqt_method_validation.py
```

For an extended comparison across the full ENAQT parameter grid:

```bash
python enaqt_method_validation.py --full-grid
```

The utility reports differences in trapping and loss probabilities, checks probability conservation, and exports the results to enaqt_validation_results.csv.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
