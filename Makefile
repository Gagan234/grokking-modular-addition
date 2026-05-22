.PHONY: help train ablate analyze progress figures test clean

help:
	@echo "targets:"
	@echo "  train     full-batch training run (train through the plateau)"
	@echo "  ablate    weight-decay and train-fraction sweeps"
	@echo "  analyze   Fourier analysis of a grokked checkpoint"
	@echo "  progress  restricted/excluded loss over checkpoints (stretch)"
	@echo "  figures   regenerate plots from existing metrics"
	@echo "  test      fast sanity tests"
	@echo "  clean     remove generated results/plots"

train:
	python train.py

ablate:
	python ablations.py --sweep weight_decay
	python ablations.py --sweep train_fraction

analyze:
	python analysis.py --checkpoint results/main/final.pt

progress:
	python progress.py --run-dir results/main

figures:
	python -c "import plotting; plotting.plot_grokking_curve('results/main_metrics.csv', 'plots/grokking_curve.png')"

test:
	pytest

clean:
	rm -rf results/*.pt results/*.csv results/main plots/*.png __pycache__ tests/__pycache__
