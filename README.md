# MuleWatch

Graph-based money-mule detection on the IBM AMLworld (HI-Small) synthetic benchmark: a feature-based tree baseline, a graph neural network, and a guard-railed investigator assistant.

Status: early build (data loaded and validated; labels, a temporal split, metrics, simple baseline rules and the first features are defined and tested; a first tree model is trained, scored on validation only and described in docs/model_card.md, evaluated on a public synthetic benchmark). Results, limits and model cards will be added only after measurement.

Evaluated on a public synthetic benchmark; no claim of real-bank performance.

Built with Claude Code as a coding assistant. I made the design decisions (labels, split, metrics) and reviewed each step.

Data: IBM AMLworld synthetic data (CDLA-Sharing-1.0). Raw data is not in this repository.

Start here: [notebooks/02_eda_hi_small.ipynb](notebooks/02_eda_hi_small.ipynb), an exploratory analysis of the data with charts and plain-language explanations. Then [notebooks/03_labels.ipynb](notebooks/03_labels.ipynb) and [docs/label_definition.md](docs/label_definition.md): what exactly the project predicts. Then [notebooks/04_split.ipynb](notebooks/04_split.ipynb) and [docs/split_definition.md](docs/split_definition.md): which days are used for training, tuning and the final test. Then [notebooks/05_metrics_and_floor.ipynb](notebooks/05_metrics_and_floor.ipynb) and [docs/metrics_definition.md](docs/metrics_definition.md): how scores are measured, and the simple rules a model must beat. Then [notebooks/06_features.ipynb](notebooks/06_features.ipynb) and [docs/feature_definition.md](docs/feature_definition.md): the first numbers a model will learn from. Then [notebooks/07_features.ipynb](notebooks/07_features.ipynb): speed, bursts and bank size. Then [notebooks/08_network_shape.ipynb](notebooks/08_network_shape.ipynb): fan-in, two-way partners, shared middles and cycles.
