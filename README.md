# LPRS digital model: preliminary design of multi-lane license plate recognition

Code and results for the manuscript *A Digital-Twin-Oriented Framework for Preliminary System Design of
Multi-Lane License Plate Recognition Systems*. Plate formats are configurable (`configs/plates.json`).

## What is here
| Path | Content |
|---|---|
| `python/lprs_twin/` | Reference simulator: geometry, traffic, occlusion, reader surrogate, rendering, fusion, camera selection |
| `python/run_rendered.py` | Rendered plates and trained recogniser: `results/e12_*` to `e14_*` |
| `python/run_experiments.py` | Geometry, traffic, surrogate fusion and greedy selection: `e1_*` to `e11_*` |
| `python/run_placement.py` | Framing against limit, zone search, paired tests, installation errors, traffic statistics, light: `e16_*` to `e23_*` |
| `python/run_review.py` | CEF exponent and input form, calibration, unseen fonts, thresholds: `e28_*` to `e32_*` |
| `python/run_photos.py` | Photographs of real plates read by PP-OCRv3: `e24_*` to `e27_*` |
| `models/recogniser.npz` | Trained recogniser weights used in the paper |
| `analysis/make_figures.py` | Figures as PNG and vector PDF, except Fig. 2 |
| `analysis/make_fig2_layouts.py` | Fig. 2, drawn to the dimensions of the model |
| `unity/Assets/Scripts/Core/` | Engine-independent C# port of projection, readability and fusion |
| `unity/Assets/Scripts/Runtime/` | Unity components (traffic, stepping, logging): integration prototype |
| `csharp_check/` | .NET projects that compile the C# and compare it with Python |
| `environment.txt` | Exact versions used for the published results |

## Which file gives which table or figure
| Paper | Result file | | Paper | Result file |
|---|---|---|---|---|
| Table 2 | `e23_layout_poses` | | Table 19, 20, Fig. 9 | `e8_fusion`, `e8_fusion_paired` |
| Table 5 | `e2_feasibility` | | Table 21 | `e28_cef_gamma_input`, `e30_calibration` |
| Table 10 | `e1_angle_definition` | | Table 22 | `e9_greedy` (pool: `e23_candidate_pool`) |
| Table 11 | `e3_matched_layouts`, `e19_paired_layouts` | | Table 23, 24, Fig. 10 | `e12_*`, `e13_*`, `e14_*`, `e32_domain_shift` |
| Table 12, 13 | `e4_traffic_sweeps`, `e11_exposure` | | Table 25, Fig. 11a | `e24_photos_native`, `e25_*` |
| Table 14 | `e7_plate_formats` | | Table 26, Fig. 11b | `e26_*`, `e27_*` |
| Table 15, 16 | `e16_configurations`, `e16_framing_limit` | | Tables A1, A2 | `e31_thresholds` |
| Table 17, Fig. 8 | `e17_zone_start`, `e18_*`, `e19_*` | | Fig. 6, 7 | `e10_gap`, `e5_resolution_charheight` |
| Table 18 | `e20_installation` | | Section 7.F, light | `e22_light` |

`e6_angle_limit.csv` holds the re-framed angle study (the diagonal of `e16_framing_limit.csv`).

## Reproduce
    pip install -r requirements.txt
    bash reproduce.sh                      # everything except the photographs; about 1.5 h on 2 CPU cores
    git clone https://github.com/openalpr/benchmarks        # commit 9790ed2, AGPL-3.0, not redistributed here
    python python/run_photos.py benchmarks                  # about 30 min
    pytest -q python/tests
    python python/tests/crosscheck.py      # needs the .NET 8 SDK

## Unity (written for 2022.3 LTS; not yet run in the Editor)
The Core uses a right-handed frame. Unity is left-handed, so left and right appear exchanged on screen; computed values do not change.

Copy `unity/Assets/Scripts` into a project, add an empty GameObject with `SimulationManager`
(it adds `VehicleSpawner`), set the cameras, press Play. The log is written to `Application.persistentDataPath`.
Analyse with `python analysis/analyze_results.py passages.csv`.

**Verification status.** The Core classes match the Python reference on 6 000 geometry cases (readable flag, character
height, angle and visible fraction) and 264 fusion decisions. The Runtime scripts were type-checked against minimal stand-in classes only; they have **not** been
run inside the Unity Editor. Unity traffic uses `System.Random`, so individual vehicles differ from Python runs.
Numbers in the paper come from the Python reference simulator.

Add `--retrain` to `run_rendered.py` to train the recogniser again (about 30 min on 2 CPU cores). Small numerical
differences between machines are then possible.

## Seeds
Zone search 200-209; installation errors 300-399 (traffic) and 700000+ (errors); photograph streams 1200-1211, views 8000+; unseen fonts 9100+.
Main studies 0-19; greedy training 200-203; fusion thresholds 1000-1019 and fusion test 1100-1139 (first used after the
rules were frozen); recogniser training 5000+, recogniser measurement 6000+.

## Changes in 3.0.2
- Figures only: Fig. 2 is a black-and-white drawing instead of prototype screenshots, Fig. 3 uses the symbol Hc, labels of Fig. 1 and Fig. 5 adjusted. No code of the simulator and no result file changed.

## Changes in 3.0.1
- Australian character height corrected from 80 mm to 77 mm (South Australia specifies 70-77 mm for standard alphanumeric plates). Only the AU rows of `e7_plate_formats.csv` (Table 14) change.
- `configs/plates.json` names the published rule for DE, UK, BR, US and AU.

## Changes in 3.0.0
- New studies: fixed-pose control for the incidence limit, zone search, installation errors, light, CEF exponent and input form,
  calibration, unseen fonts, photographs of real plates with an external recogniser.
- All geometric studies use 20 seeds (gaps and exposure used 5, resolution, angle and format 10).
- The CEF score is now -ln(1 - P). P rounds to 1.0 when many confident frames agree. No published result at gamma = 0.5 changed.
  The C# core has the same change.
- Cameras accept roll and radial distortion and plates accept yaw and tilt, for the error study only (not ported to C#).

## Changes in 2.1.0
- Visibility is now computed for every in-frame plate. Version 2.0.0 set it to zero for frames that failed the angle,
  resolution or blur test, so the reader surrogate never saw marginal frames, contrary to its description.
  Coverage results (E1-E7, E9-E11) are unchanged; the fusion results (E8) change. The C# core has the same fix.
- Fusion rules are scored on seeds that were not used while the rules were developed.
- New: rendered plates, trained recogniser, fit of the surrogate constants, error-repeat analysis (E12-E14).
- New plate format DE (75 mm). Neutral panel titles in Fig. 2.
- Removed: unverified results of the first Unity prototype.

## Scope
Geometry-level model: ideal pinhole camera, box-shaped vehicles, no weather. The reader surrogate is not an OCR engine and its constants are assumptions. No field validation yet.

## License
MIT.
