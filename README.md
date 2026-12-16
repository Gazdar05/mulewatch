# MuleWatch

Graph-based money-mule detection on the IBM AMLworld (HI-Small) synthetic benchmark: a feature-based tree baseline, a graph neural network, and a guard-railed investigator assistant.

Status: early build (data loaded and validated; labels and a temporal split are defined and tested; no model results yet). Results, limits and model cards will be added only after measurement.

Evaluated on a public synthetic benchmark; no claim of real-bank performance.

Data: IBM AMLworld synthetic data (CDLA-Sharing-1.0). Raw data is not in this repository.

Start here: [notebooks/02_eda_hi_small.ipynb](notebooks/02_eda_hi_small.ipynb), an exploratory analysis of the data with charts and plain-language explanations. Then [notebooks/03_labels.ipynb](notebooks/03_labels.ipynb) and [docs/label_definition.md](docs/label_definition.md): what exactly the project predicts. Then [notebooks/04_split.ipynb](notebooks/04_split.ipynb) and [docs/split_definition.md](docs/split_definition.md): which days are used for training, tuning and the final test.
