# HCTAN-OULAD

Hybrid Contextual Temporal Attention Network (HCTAN) for learner performance prediction using the Open University Learning Analytics Dataset (OULAD).

## Setup

1. Download OULAD from the [official dataset website](https://analyse.kmi.open.ac.uk/open_dataset).
2. Extract the CSV files into `oulad/`.
3. Install the Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the experiment:

   ```bash
   python hctan_oulad.py --data_dir ./oulad/ --output_dir ./results/
   ```

## Repository contents

- `hctan_oulad.py`: research implementation, training, evaluation, and figure generation.
- `requirements.txt`: Python dependencies.
- `.gitignore`: excludes local data, results, and Python caches.

The dataset is not included in this repository. See `python hctan_oulad.py --help` for available experiment options.
