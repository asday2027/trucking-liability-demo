#!/usr/bin/env bash
# One-time setup: install packages, make the synthetic data, train the pricing model.
set -e
pip install -r requirements.txt
python data/generate_data.py
python model/train.py 2>&1 | grep -v -i "warning"
echo
echo "Setup done. Next: python check_setup.py   then   python app.py"
