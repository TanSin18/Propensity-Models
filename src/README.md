---
# ML Training Pipeline for Main Event Propensity Models


Deploying DM propensity model training and serving in Vertex AI.

---

This is a barebones solution to run model training via Python command.

The Python module syntax is:\
\
`python -m proptrainer.train --segment=<SEGMENT> --model_dir=<DIR>`\
\
where
- "SEGMENT" is the propensity segment to be trained
- "DIR" is the GCS URI/folder path to save model artifacts

Optional arguments:
- --dataset: BQ dataset with data for training and testing
- --max_depth: Maximum depth of the base learners
- --min_child_weight: Minimum sum of instance weight in a child tree
- --max_delta_step: Maximum delta step allowed for each tree's weight estimation
- --reg_lambda: L2 regularization
- --reg_alpha: L1 regularization
- --gamma: Pruning strength
- --lr: Learning rate
- --rounds: Number of rounds without improvement for early stopping

Hyperparameter tuning (using cloudml-hypertune package) enabled by passing the "--hypertune" argument:

`python -m proptrainer.train --segment=<SEGMENT> --timestamp=<TIMESTAMP> --hypertune <ARGS>`

Build package within src folder by running:

`cd src`\
`python setup.py sdist` OR `python setup.py sdist bdist_wheel`