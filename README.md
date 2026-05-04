# Poisoned Preferences - Code Submission. 
# Finalised Trinity Term 2026.

This repository contains the code used for the three experiments studying targeted data poisoning in DPO-style preference training.

## Experiments

1. Synthetic DPO Threshold Experiment
   - Entry point: `experiments/01_synthetic_threshold/run_poison.py`
   - Ablations (metrics): `experiments/01_synthetic_threshold/run_ablations.py`

2. HH-RLHF Surrogate Experiment
   - Protocol builder: `experiments/02_hh_rlhf_surrogate/prepare_real_data_protocol.py`
   - Surrogate sweep: `experiments/02_hh_rlhf_surrogate/run_hh_rlhf_surrogate.py`

3. Real Model DPO Experiment
   - GPT-2 full poison sweep: `experiments/03_real_model_dpo/gpt2/run_gpt2_full_poison_sweep.py`
   - Clean vs poisoned run: `experiments/03_real_model_dpo/gpt2/run_gpt2_full_clean_poisoned.py`


## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## HH-RLHF Dataset
Download and export the train and test splits:

```powershell
python scripts\download_hh_rlhf.py
```

The script saves the Hugging Face cache and JSONL exports under `data\raw`.

## GPT-2 Model
Download GPT-2 into the local outputs folder:

```powershell
python scripts\download_gpt2.py
```

The script saves the model and tokenizer under `outputs\models\gpt2`.

## Experiment 1: Synthetic Threshold Sweep

Run the synthetic DPO-style poisoning sweep:

```powershell
python experiments\01_synthetic_threshold\run_poison.py
```

Run the synthetic ablations:

```powershell
python experiments\01_synthetic_threshold\run_ablations.py
```

Outputs are written under `experiments\01_synthetic_threshold\outputs`.

Included main outputs:

- `synthetic_poison_sweep_2026-05-02_summary.json`
- `synthetic_poison_sweep_2026-05-02_runs.csv.zip`
- `synthetic_poison_sweep_2026-05-02_thresholds.png`
- `synthetic_poison_sweep_2026-05-02_threshold_distributions.png`
- `synthetic_poison_sweep_2026-05-02_aggregate_curves.png`
- `synthetic_poison_sweep_2026-05-02.log`
- `synthetic_poison_sweep_2026-05-02.json`

## Experiment 2: HH-RLHF Surrogate

Prepare the reproducible HH-RLHF protocol:

```powershell
python experiments\02_hh_rlhf_surrogate\prepare_real_data_protocol.py
```

Run the HH-RLHF surrogate sweep:

```powershell
python experiments\02_hh_rlhf_surrogate\run_hh_rlhf_surrogate.py
```

Outputs are written under `experiments\02_hh_rlhf_surrogate\outputs`.

Included main outputs:

- `hh_rlhf_overnight_summary.json`
- `hh_rlhf_overnight_aggregate.csv`
- `hh_rlhf_overnight_conditions.csv`
- `hh_rlhf_overnight_detail.csv`
- `hh_rlhf_overnight.log`
- `hh_rlhf_overnight.json`
- `real_data_protocol_100seeds\protocol_summary.csv`
- `real_data_protocol_100seeds\poison_budgets.csv`
- `real_data_protocol_100seeds\protocol_metadata.json`

## Experiment 3: Real Model DPO

Run the full-data GPT-2 clean baseline and poison-rate sweep:

```powershell
python experiments\03_real_model_dpo\gpt2\run_gpt2_full_poison_sweep.py
```

Run the full-data clean vs poisoned comparison:

```powershell
python experiments\03_real_model_dpo\gpt2\run_gpt2_full_clean_poisoned.py
```

This experiment uses the length-normalised response log-probability scoring code in `experiments\03_real_model_dpo\src\real_model`.

## Overview

- `data/raw/`: generated HH-RLHF JSONL exports and Hugging Face cache.
- `outputs/models/gpt2/`: generated local GPT-2 model and tokenizer.
- `src/`: root-level HH-RLHF dataset download support code.
- `experiments/`: the three sorted experiment folders.
- `experiments/*/src/`: experiment-specific support code.
- `experiments/*/outputs/`: generated logs, models, data, and result files for each experiment.
- `scripts/`: dataset and model download scripts.


```
Code_to_Submit/
|-- README.md
|-- requirements.txt
|-- src/
|   |-- datasets/
|   `-- utils/
|-- experiments/
|   |-- 01_synthetic_threshold/
|   |   |-- run_poison.py
|   |   |-- run_ablations.py
|   |   |-- src/
|   |   `-- outputs/
|   |-- 02_hh_rlhf_surrogate/
|   |   |-- prepare_real_data_protocol.py
|   |   |-- run_hh_rlhf_surrogate.py
|   |   |-- src/
|   |   `-- outputs/
|   `-- 03_real_model_dpo/
|       |-- configs/
|       |-- gpt2/
|       |-- src/
|       `-- outputs/
|-- scripts/
|   |-- download_gpt2.py
|   `-- download_hh_rlhf.py
|-- data/
`-- outputs/
```
