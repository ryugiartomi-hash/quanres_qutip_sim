# Quantum Resolution: Open-System Lindblad Simulations

Numerical consistency checks and open-system quantum simulations accompanying the theoretical paper:  
**"Quantum Resolution to the Statistical-Thermodynamic Paradox in the Existence of Life: An Open-System Lindblad Model of Prebiotic Assembly"**  
*Author: Ryu Pratama Giartomi*

## Overview
This repository contains Python scripts using **QuTiP** to verify the analytical claims and open-system Lindblad dynamics presented in Sections IV.C, IV.E, V–VII, and IX of the paper. The simulations generate three figures (`quanres_fig1_zeno.png`, `quanres_fig2_heatsink.png`, `quanres_fig3_size_transport.png`) and execute 10 internal consistency checks covering:
1. **Quantum Zeno Regime (Secs. V & VII):** Suppression of transition rates ($\Gamma_{\text{eff}} = \Omega^2 / 2\gamma$) under strong pure dephasing ($\gamma \gg \Omega$) and breakdown in the underdamped regime ($\gamma < \Omega$).
2. **Vibrational Heat-Sink & Flux-Guided Selection (Sec. VI):** Multi-level dynamics comparing inorganic silica (`|1>`) vs. organic CHON (`|2>`) configurations under transient kinetic selection and thermal/free-energy gradients.
3. **Module Size Scaling & ENAQT (Secs. IV.C, IV.E & IX):** Decoherence scaling ($\propto 2N\gamma_\phi$) for $N$-atom superpositions and non-monotonic assembly efficiency across dephasing rates.

## Requirements
* Python 3.8+
* `numpy`
* `matplotlib`
* `qutip` (v4.x or v5.x)

Install dependencies via:
```bash
pip install numpy matplotlib qutip
```

## Usage
Run the simulation script directly:
```bash
python quanres_qutip_sim_en.py
```
The script will save the three figures in the working directory and print a summary of the 10 consistency checks to the console.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
