# QTDD

QTDD is a two-stage framework for continuous motor trajectory decoding from intracortical spike recordings. A trajectory-conditioned diffusion teacher learns to restore neural firing rates. A student encoder and an LSTM then use the observed neural activity  to decode two-dimensional position.

| Directory | Contents |
| --- | --- |
| `dataprocessing/` | Recording input, trial segmentation, firing-rate preprocessing, calibration scores and artificial degradation |
| `framework/` | Diffusion teacher, student and LSTM, objectives and training entry points |
| `experiment/` | Decoding metrics and paired comparison with a matched no-distillation control |
| `simulation/` | Synthetic reaching sessions, trial preparation and held-out restoration controls |

## Installation

Use Python 3.10 or later. From the repository root, install the dependencies listed in `requirements.txt`:


```sh
python -m pip install -r requirements.txt
```
| Packages | Purpose |
| --- | --- |
| NumPy, PyTorch | Data preprocessing, simulation, model training and inference |
| SciPy, pandas, scikit-learn | Statistical analysis, result tables and baseline evaluation |
| Matplotlib | Experiment plots |
| NiBabel, PyVista | Cortical surface visualization |
### Recordings and decoding

Provide one aligned NPZ per session with binned `spikes` (channels × time), `coo` and `label` (time × 2 position and velocity), and `timestamp` (time). The defaults assume 20-ms bins and 512 channels. Set `--coo-scale` and `--velocity-scale` to the conversion factors for your recordings.

```sh
python -m dataprocessing.prepare_recordings --data-dir data
python -m framework.train_teacher
python -m framework.train_decoder
python -m framework.train_decoder --no-distillation
python -m experiment.compare_decoders
```

Each recording is partitioned chronologically into training, validation and test bins before preprocessing or window extraction. Session scores use training calibration data. Decoder training can use frozen teacher features computed on training windows. The decoder forward pass takes log firing rates standardized with training statistics and the two session scores.

### Synthetic restoration

```sh
python -m simulation.generate
python -m simulation.prepare
python -m framework.train_teacher --prepared-dir runs/synthetic_windows --output-dir runs/synthetic_teacher
python -m simulation.evaluate_restoration
```

The synthetic evaluation compares degraded rates, Gaussian smoothing and trajectory-conditioned restoration on trials, including a condition masking control. To run the Poisson observation control, use `--observation poisson` when generating sessions and point the remaining commands at separate output directories. The default output directory for generated artifacts is `runs/`.
