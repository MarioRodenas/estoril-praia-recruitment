# Estoril Praia · U23 Recruitment Intelligence
Independent application portfolio by Mario Rodenas Sistané. Not an official club product.

## Run locally
Python 3.10+ recommended. From this folder, run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Optional: `python download_cover_images.py` caches the three remote cover images locally (requires internet access). If you already downloaded them in your previous project, copy `home_kit.png`, `away_kit.png` and `stadium.png` into this folder's `assets`.

## Final six-page layout
- Club Overview: Casa Pia-inspired cover, club and competition assets, remote stadium and kits with local overrides.
- Squad Analysis: ordered positions, illustrative XI, composition, six leader cards and category-based Top 5/10/15 rankings.
- League Leaders: U23 sample, compact table, role and club filters, name search, metric categories, Top 5/10/15/All.
- Market Scouting: external market and weighted Recruitment Fit.
- Player Comparison: independent club/position or direct-name searches; grouped metrics and radar.
- Player Similarity: role or direct-name search; Top 3, radar and compact, closed-by-default methodology automatically matching the selected reference.
Recruitment Reports removed; the separate scouting portfolio remains linked in the footer. Navigation uses native tabs with a yellow underline.

## Data and limitations
- `data/squad.csv`: 28 historical records, two marked departed and excluded from active XI. XI is illustrative, based on minutes and position, not confirmed lineups.
- `data/market.csv`: 125 young-player records, including six Estoril records and 37 aged 23. Strict U23 defaults to age <=22; 23 is selectable. External-market searches exclude Estoril. Default minimum exposure 450 minutes.
- Statistics are from supplied SofaScore screenshots; fixed snapshot, not independently verified as live. Rates already per 90; percentage values fractions. Metadata sources are recorded in CSVs; some birth dates unavailable. Portraits initially use screenshot thumbnails; optional download script upgrades verified matches locally.
- Similarity: weighted min–max Euclidean proximity, role-specific features and weights defined in `model.py`. Missing data not imputed; constant features excluded. Score is relative to filtered pool, not probability, ability or tactical fit. Fewer than three results displayed when eligible pool is smaller.
- Cover images: Football Kit Archive and Estoril Praia remote links; availability not verified at packaging time. Competition assets reused from Casa Pia; club crest packaged locally. No unverified team standings.

## Publish after local review
Upload the contents of this folder, including `.streamlit`, `assets`, `data` and both thumbnail directories, to a new GitHub repository. Deploy on Streamlit Community Cloud using branch `main`, entry point `app.py`.

## Validation
Python syntax, source-data consistency and model regression checks performed. Streamlit installation unavailable in the packaging environment; browser rendering and remote image loading require local verification.

## Optional portrait upgrade
From this folder run `python download_player_photos.py`. It matches players to the relevant team roster, checks birth dates where available, and downloads portraits from SofaScore when accessible. It preserves existing photos if no reliable match is found or the request fails. Original files are saved in `photo_backup/`; results are listed in `photo_update_report.csv`. `python download_player_photos.py --test` checks the image host and roster endpoint without changing files. Verify portraits and permission to reuse images before publishing. Do not upload the backup directory to GitHub.
