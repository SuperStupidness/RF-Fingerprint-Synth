# Analysis scripts

Run them from the repository folder. The figure scripts write into `figures/`, over the copies shipped there.

## Scripts that run in a fresh clone

Each was run in a fresh copy of the repository with the command shown, on 2026-12-06.

| Script | What it makes | Command | Time |
| :--- | :--- | :--- | :--- |
| `radio_population_bars.py` | `figures/A4s_radio_population_bars_core.png`: per-run measurements over the 24 radios, by band | `python analysis_scripts/radio_population_bars.py core` | 3 s |
| `fig_session_replication_z.py` | `figures/A4s_session_replication_z_core.png`: how well each parameter repeats from the July to the August capture session | `python analysis_scripts/fig_session_replication_z.py core` | 5 s |
| `fig_input_distributions.py` | `figures/A4s_input_distributions_<radio>_<config>.png`: the measured per-run distributions behind one radio's profile | `python analysis_scripts/fig_input_distributions.py 30BF779 89_433` | 3 s |
| `fig_fitted_blocks_dist.py` | `figures/A4s_fitted_blocks_dist_<radio>_<config>.png`: the per-symbol deviation of real captures against the generator's, from the shipped arrays `data/fitted_blocks_<radio>_<config>.npz` | `python analysis_scripts/fig_fitted_blocks_dist.py 30BF779 89_433` | 2 s |
| `fig_wifi_reconstruction.py` | `figures/27_wifi_recon.png` and `.pdf`: the 802.11g reconstruction | `python analysis_scripts/fig_wifi_reconstruction.py` | 3 s |
| `fig_signal_chain.py` | `figures/signal_chain_flags.png`: the signal chain with the options beside each block | `python analysis_scripts/fig_signal_chain.py` | 2 s |
| `session_vs_device.py` | A printed table of device, session and run-to-run variance per parameter, and `scratchpad/session_vs_device.npy` | `python analysis_scripts/session_vs_device.py` | 4 s |
| `continuous_pn_roundtrip.py` | A printed phase-noise round trip: generated runs read back against the curves they were drawn from | `python analysis_scripts/continuous_pn_roundtrip.py 89_433 --seeds 1 --bursts 20` | 20 s |

`continuous_pn_roundtrip.py` with no arguments runs every config with 4 seeds of 762 bursts and takes much longer. `wifi_ofdm.py` is a module: it holds the 802.11g geometry that `fig_wifi_reconstruction.py` and `wifi_reconstruction.ipynb` import.

## Scripts that need the raw captures

These made the shipped data files from the real captures or from tables of the measurement repository. Neither is public, so they do not run in a clone. They are kept as the record of how each file was made.

| Script | Data file it makes | Input |
| :--- | :--- | :--- |
| `fit_pn_curve.py` | `data/pn_curves.json` | phase-noise spectra measured on the real captures |
| `fit_pn_curve_fs.py` | `data/pn_curves_fs.json` | the real captures, at the sample rate |
| `make_iq_phase.py` | `data/iq_phase.json` | per-radio IQ phase tables of the measurement repository |
| `measure_preamble_transient.py` | `data/srrc_preamble_transient.json` | the burst-transient phase over the real captures' preambles |
