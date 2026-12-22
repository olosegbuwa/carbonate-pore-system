# Carbonate pore-system analysis

This public package demonstrates a configurable analysis using synthetic data. It contains no industrial images, measurements, identifiers, paths, checkpoints or feature matrices.

## Installation

Use Python 3.11 or newer. Run these commands from the extracted directory.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests
    python demo.py --epochs 1

The short run checks execution. Run `python demo.py` for the default 90-epoch synthetic demonstration. Synthetic metrics are illustrative and should not be cited as study results. CPU execution is supported.

## Contents

- pore_system/segmentation.py implements multiscale pixel features, balanced random forest fitting, thresholding, eight-connected object filtering and overlap scores.
- pore_system/descriptors.py summarises supplied shape measurements and calculates population descriptors from areas and centroids.
- pore_system/model.py implements gated concatenation of projected feature streams.
- pore_system/workflow.py generates synthetic feature vectors and performs section-grouped cross-validation with fold-specific preprocessing.
- pore_system/statistics.py provides Kruskal-Wallis comparisons and Holm adjustment.
- demo.py runs the synthetic classifier example.
- tests/ contains basic implementation checks.

## Inputs and scope

The classifier accepts visual (704), contextual (1408), geometric (10) and population (13) features per field of view. The synthetic generator creates artificial vectors directly. It does not generate realistic petrographic imagery or reproduce image encoder weights. The image encoders and object-level shape measurement extraction require separate implementation and verification against the authorised study workflow. Shape summaries use medians and interquartile ranges. Population coordinates are pixel column and row, with the image origin at the upper left.

For authorised use, an adapter should read local inputs into arrays and supply section groups and labels. Keep private adapters and all industrial records outside the public repository. Never commit checkpoints trained on restricted data without the owner's approval.

## Interpretation

The classifier uses section-level mean probabilities for evaluation. Top-1 accuracy measures first-prediction agreement with the dominant reference class. Top-2 inclusion measures the proportion with the dominant reference among the two leading predictions. Synthetic cross-validation demonstrates the procedure only. The package has no independent validation of the industrial results.

## Reproducibility

The classifier example uses fixed seeds. Numerical results can vary across software versions and hardware. Record the environment used for any published execution. No licence for industrial data is granted by this package. Select a code licence only after confirming ownership and institutional requirements.

## Google Colab and VS Code

Open Researcher_Demo.ipynb in Colab and run the cells in order. The notebook writes the included source files into its temporary working directory. No Drive mount is required. Installation requires internet access.

For VS Code, extract the ZIP, open the carbonate-pore-system directory and select a Python virtual environment. Install requirements using the command above. Run `python segmentation_demo.py` for the synthetic image experiment and `python demo.py --epochs 1` for the feature-level classifier demonstration. Use `python demo.py` for the longer training schedule.

The segmentation example uses separate synthetic training and evaluation images. The classifier example uses independently generated feature vectors, so the two examples are not an image-to-classification pipeline.
