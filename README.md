# COI-QA — code and prompts

Code, prompts and notebooks for generating and auditing a balanced question–answer dataset for the Constitution of India.

**Dataset and all evaluation outputs (Zenodo):** https://doi.org/10.5281/zenodo.24725869  
**This code, archived (Zenodo):** https://doi.org/10.5281/zenodo.24725993

## Contents

```
prompts/          All prompts: generation, audit, subtyping, out-of-scope check, negative regeneration, ablation, judging
code/scripts/     Python scripts for every experiment and analysis in the paper
code/notebooks/   Original Colab notebooks for QA generation and corpus translation (API keys removed)
DATA_DICTIONARY.md  Columns of the dataset and evaluation files (data are on Zenodo)
```

## Setup

1. Download the dataset record from Zenodo and place its `data/` and `evaluation/` folders in the repository root.
2. Install Python 3.13 and the dependencies:

```bash
pip install -r requirements.txt
export VERTEX_PROJECT=<your-gcp-project>   # Vertex AI, or
export GEMINI_KEYS=<key1>,<key2>           # Gemini Developer API keys
```

Scripts run from the repository root, read `data/`, write to `out/` and cache API responses in `cache/`.

## Reproducing the experiments

```bash
python code/scripts/prep.py
python code/scripts/exp_audit.py                     # full audit and negative subtyping
python code/scripts/exp_oos.py                       # whole-corpus out-of-scope check
python code/scripts/exp_neg.py gen && python code/scripts/exp_neg.py judge
python code/scripts/exp_ablation.py split && python code/scripts/exp_ablation.py answer && python code/scripts/exp_ablation.py judge
python code/scripts/abl_analyse.py
python code/scripts/exp_bb.py build && python code/scripts/exp_bb.py run && python code/scripts/exp_bb.py baselines && python code/scripts/exp_bb.py judge
python code/scripts/bb_analyse.py
```

Hosted LLMs change over time: with temperature 0 the procedure is repeatable, but outputs may differ.

## Licence

MIT (code and prompts). The dataset on Zenodo is CC BY 4.0.
