# FreightIQ assessment input files

This package contains the four CSV files supplied for the Spotter Freight Rate ML assessment,
the provided scoring script transcribed from the email content, and the supplied scorer requirements.

## Files
- `data/train-test.csv`
- `data/validation.csv`
- `data/validation-predictions-template.csv`
- `data/december-chart-inputs.csv`
- `score.py`
- `requirements.txt`

## Important
The scorer validates the output formats and creates the December chart. It does not calculate
the final Spotter model-performance score.

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

Run after generating both prediction files:
```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```
