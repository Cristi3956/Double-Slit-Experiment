# Double-Slit Experiment & Quantum Wave Optics Laboratory

An interactive quantum and wave optics simulator demonstrating wave-particle duality, paraxial/Helmholtz diffraction, and which-way decoherence, engineered with a clean 3-layer architecture and a custom pure-Python mathematics framework.

Built for the **Metode Avansate (Advanced Methods)** course using **Python**, **PyQt6**, **OpenGL**, and **pyqtgraph**.

---

## Layered Architecture

The codebase strictly separates mathematical primitives, business/simulation logic, and presentation:

1. **Mathematics Framework (`src/math_framework/`)** — Pure Python (standard library only; zero `numpy`, `scipy`, `cupy`, or GUI imports):
   - `complex_numbers.py`: Validated `Complex` scalar type with Cartesian/polar constructors, Euler exponentials, integer powers, and exact tolerances.
   - `linear_algebra.py`: Validated `Vector` and `Matrix` types with outer products, meshgrids, peak/L2 normalization, cropping, and bilinear resampling.
   - `transforms.py`: Iterative radix-2 Cooley-Tukey `fft_1d`, `ifft_1d`, `fft_2d`, `ifft_2d`, `fftshift`, `ifftshift`, and `fftfreq`.
   - `special_functions.py`: Normalized `sinc_normalized`, Bessel $J_1(x)$ (`bessel_j1`), and composite Simpson integration.
   - `statistics.py`: Descriptive statistics, MSE/RMSE/max-error/Pearson correlation, normalized CDF construction, binary-search sampling, and 1D histograms.
   - `pde_solver.py`: 1D, separable 2D, and full 2D Fresnel diffraction integral solvers plus exact Helmholtz Angular Spectrum propagators.

2. **Simulation & Business Services (`src/services/` + `src/config.py`)** — Pure Python:
   - `validation_service.py`: Bounded input parsing and `SimulationConfig` / `grid_size` invariant checks.
   - `wave_service.py`: Separable $O(N \log N)$ Fresnel diffraction for single/double/multi-slit (coherent and which-way incoherent) and full 2D FFT propagation for circular pinholes.
   - `quantum_service.py`: Born's rule 2D inverse-CDF single-photon Monte Carlo emitter and rolling hit accumulator.
   - `analytical_service.py`: Closed-form Fraunhofer/Airy theoretical curves, Fresnel number regime classification, and statistical correlation metrics.
   - `export_service.py`: Validated UTF-8 CSV profile export with structured error handling.
   - `simulation_service.py`: Unified facade coordinating validation, wave propagation, quantum ticks, and exports.

3. **Presentation & GPU OpenGL Rendering (`src/gui/` & `src/rendering/`)**:
   - `theme.py`: Dark and Light-Blue scientific palettes and Qt QSS stylesheets.
   - `control_panel.py`: Dual slider/spinbox controls, presets, slit count (`2..8`), and solver grid resolution (`64..1024`).
   - `plot_widget.py`: Real-time 1D cross-section plotting (`pyqtgraph`) with live crosshair and error metrics.
   - `gl_apparatus.py` & `gl_detector.py`: Hardware-accelerated 3D optical bench and 2D screen viewport (`PyOpenGL`).
   - `main_window.py`: Thin PyQt6 orchestration shell routing user events to `SimulationService`.

---

## Running Tests, Coverage, and Documentation

Install dependencies:

```bash
pip install -r requirements.txt
```

Run standalone math framework unit tests with branch coverage:

```bash
python -m pytest tests/math_framework --cov=src.math_framework --cov-branch --cov-report=term-missing
```

Run the complete test suite (enforcing >= 99% branch/statement coverage across math, domain config, and business services):

```bash
python -m pytest --cov --cov-branch --cov-report=term-missing
```

Generate HTML API documentation into `docs/`:

```bash
python -m pdoc src -o docs
```

Launch the desktop simulator:

```bash
python run.py
```

---

## Controls & Navigation

- **3D Optical Bench**: Left-drag to orbit, Right-drag to pan, Scroll wheel to zoom, Double-click or `R` to reset camera.
- **2D Detector Screen**: Left-drag to pan, Scroll wheel to zoom, Double-click to reset view.
- **Presets & Controls**: Choose textbook scenarios, toggle Continuous Wave vs. Quantum Monte Carlo, toggle the Which-Way path detector, adjust grid resolution (`64x64` to `1024x1024`), switch Dark/Light themes, or export 1D profiles with `Ctrl+S`.
