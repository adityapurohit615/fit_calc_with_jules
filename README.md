# Orchestrator Agent

This project implements an Orchestrator Agent with a structured sub-agent to query Indian food recipes based on available ingredients.

## Features

- **Sub-agent**: Reads from `Cleaned_Indian_Food_Dataset.csv` and retrieves matching dishes based on ingredient query using exact token overlap and fuzzy scoring.
- **Orchestrator**: Normalizes user input, coordinates with the sub-agent, scores candidates based on ingredient match ratio, protein content, and health penalties.
- Outputs human-friendly recommendations alongside structured JSON.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Ensure `Cleaned_Indian_Food_Dataset.csv` is present in the root directory.

## Usage

Run the Orchestrator Agent from the command line:

```bash
python -m agent.orchestrator --ingredients "paneer, potato, tomato"
```

## Running Tests

```bash
python -m unittest discover tests/
```
