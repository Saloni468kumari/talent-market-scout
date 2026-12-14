# Sample runs

Generate the two required runs with your own API keys (they must come from real postings):

```bash
python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/clear_data_analyst
python run_cli.py --role "Engineer" --location "Texas" --out samples/ambiguous_engineer_texas
```

Each folder gets `brief.json`, `brief.md` and `questions.json` (empty for the clear request).
