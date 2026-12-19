# ortho-spine-ai-promotional-language

Analysis code for counting promotional, hedging and certainty wording in PubMed abstracts from orthopaedic and spine journals, 2015 to 2026.

## Layout
- `src/` pipeline scripts, numbered in run order
- `config/` settings and journal list
- `lexicons/` word lists and matching rules

## Running
Python 3.11. Install with `pip install -r requirements.txt`.

Set `NCBI_EMAIL` (and optionally `NCBI_API_KEY`), create the folders below, then run the scripts in `src/` in numeric order. 
```
mkdir -p data/raw data/interim data/processed annotation outputs/logs outputs/tables
```

Outputs are written under `data/`, `annotation/` and `outputs/`. PubMed records are not included.
