# Quantum Resolution: Open-System Lindblad Simulations

Numerical consistency checks, open-system quantum simulations, and time-evolution animations accompanying the theoretical paper:  
**"Quantum Resolution to the Statistical-Thermodynamic Paradox in the Existence of Life: An Open-System Lindblad Model of Prebiotic Assembly"**  
*Author: Ryu Pratama Giartomi*

## Overview
This repository contains Python scripts using **QuTiP** to verify the analytical claims and open-system Lindblad dynamics presented in Sections IV.C, IV.E, V–VII, and IX of the paper. The simulations generate three static figures (`quanres_fig*.png`), three dynamical animations (`quanres_video*.mp4`), and execute 10 internal consistency checks covering:

1. **Quantum Zeno Regime (Secs. V & VII):** Suppression of transition rates ($\Gamma_{\text{eff}} = \Omega^2 / 2\gamma$) under strong pure dephasing ($\gamma \gg \Omega$) and breakdown in the underdamped regime ($\gamma < \Omega$).
2. **Vibrational Heat-Sink & Flux-Guided Selection (Sec. VI):** Multi-level dynamics comparing inorganic silica (`|1>`) vs. organic CHON (`|2>`) configurations under transient kinetic selection and thermal/free-energy gradients.
3. **Module Size Scaling & ENAQT (Secs. IV.C, IV.E & IX):** Decoherence scaling ($\propto 2N\gamma_\phi$) for $N$-atom superpositions and non-monotonic assembly efficiency across dephasing rates.

## Requirements
* Python 3.8+
* `numpy`
* `matplotlib`
* `qutip` (v4.x or v5.x)
* `scipy`
* **FFmpeg** *(optional, required to export animations as `.mp4`; falls back to `.gif` via Pillow if not installed)*

Install Python dependencies via:
```bash
pip install numpy matplotlib scipy qutip
```

## Usage

### 1. Static Figures & Consistency Checks
Run the primary simulation script:
```bash
python quanres_qutip_sim_en.py
```
This saves the three summary figures (`quanres_fig1_zeno.png`, `quanres_fig2_heatsink.png`, `quanres_fig3_size_transport.png`) in the working directory and prints a summary of the 10 consistency checks to the console.

### 2. Time-Evolution Animations
Ensure `quanres_qutip_sim_en.py` is in the same directory, then run:
```bash
python quanres_qutip_video.py
```
This renders the three dynamical videos (`quanres_video1_zeno.mp4`, `quanres_video2_pore.mp4`, `quanres_video3_transport.mp4`).

## Simulation Outputs & Animations

### 1. Quantum Zeno Suppression (Secs. V & VII)
* **Video Animation:** [Watch `quanres_video1_zeno.mp4`](quanres_video1_zeno.mp4)
![Fig. 1 - Quantum Zeno Suppression](quanres_fig1_zeno.png)

### 2. Vibrational Heat-Sink & Kinetic vs. Equilibrium Selection (Sec. VI)
* **Video Animation:** [Watch `quanres_video2_pore.mp4`](quanres_video2_pore.mp4)
![Fig. 2 - Vibrational Heat Sink](quanres_fig2_heatsink.png)

### 3. Module Size Scaling & ENAQT Transport (Secs. IV.C, IV.E & IX)
* **Video Animation:** [Watch `quanres_video3_transport.mp4`](quanres_video3_transport.mp4)
![Fig. 3 - Size Scaling and ENAQT](quanres_fig3_size_transport.png)

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
