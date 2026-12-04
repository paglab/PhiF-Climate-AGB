# Winter Wheat Biomass Estimation

Prediction models and complete inference configurations accompanying the article:

**Integrating quantum yield of solar-induced chlorophyll fluorescence and climatic variables to improve winter wheat biomass estimation**

This release includes **12 model configurations**: XGBoost, LightGBM, NODE, and GANDALF, each evaluated with three feature combinations. The models estimate winter wheat aboveground biomass (AGB).

## Models and configurations

`PhiF` denotes the quantum yield of solar-induced chlorophyll fluorescence. `VIs` denotes the selected spectral predictors. `GDD` and `CP` are the climatic variables used in the study.

| Model | PhiF + GDD + CP | VIs + GDD + CP | PhiF + VIs + GDD + CP |
| --- | --- | --- | --- |
| XGBoost | [Configuration](models/XGBoost/PhiF+GDD+CP/config.yml) | [Configuration](models/XGBoost/VIs+GDD+CP/config.yml) | [Configuration](models/XGBoost/PhiF+VIs+GDD+CP/config.yml) |
| LightGBM | [Configuration](models/LightGBM/PhiF+GDD+CP/config.yml) | [Configuration](models/LightGBM/VIs+GDD+CP/config.yml) | [Configuration](models/LightGBM/PhiF+VIs+GDD+CP/config.yml) |
| NODE | [Configuration](models/NODE/PhiF+GDD+CP/config.yml) | [Configuration](models/NODE/VIs+GDD+CP/config.yml) | [Configuration](models/NODE/PhiF+VIs+GDD+CP/config.yml) |
| GANDALF | [Configuration](models/GANDALF/PhiF+GDD+CP/config.yml) | [Configuration](models/GANDALF/VIs+GDD+CP/config.yml) | [Configuration](models/GANDALF/PhiF+VIs+GDD+CP/config.yml) |

Each configuration records the input columns and their order, preprocessing requirements, target scaling parameters, and the corresponding weight file. NODE/GANDALF configurations also specify the network architecture and input scaling statistics. For XGBoost/LightGBM, the complete fitted tree structures are stored in the accompanying `model.json`.

## Files

| File | Contents |
| --- | --- |
| `models/<model>/<feature-combination>/config.yml` | Complete prediction configuration. |
| `model.tensors` | NODE/GANDALF weights and states required for prediction. |
| `model.json` | XGBoost/LightGBM tree splits, leaf values, and initial score. |
| [`predict.py`](predict.py) | Shared prediction interface for all four model types. |
| [`models.json`](models.json) | Index of all available models and configurations. |
| [`requirements.txt`](requirements.txt) | Tested dependency versions. |

Use each configuration together with its weight file. This package contains prediction artifacts; training samples and training-process records are excluded.

## Run predictions

The prediction pipeline was tested on CPU with **Python 3.8.20** and the dependencies listed in `requirements.txt`. Run the following commands from the repository root:

```bash
python -m pip install -r requirements.txt

python predict.py --config "models/NODE/PhiF+GDD+CP/config.yml" --input features.csv --output predictions.csv
```

To use a different model or feature combination, change `--config`, for example:

```bash
python predict.py --config "models/XGBoost/PhiF+VIs+GDD+CP/config.yml" --input features.csv --output predictions.csv
```

