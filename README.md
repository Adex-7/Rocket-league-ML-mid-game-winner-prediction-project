# Rocket League Match Outcome Prediction from Mid-Game Replay Data

Predicting which team wins a ranked Rocket League match using only the state of the game at the 2:30 mark — before the match is over. Built end-to-end: pulling replay data from a public API, parsing raw game-engine replay files, engineering features from scratch out of low-level network data, and training a classifier on the result.

This is my first ML project I'm publishing. I'm a final-year AI student, and I built this over the summer after completing DataCamp's **Associate Data Scientist** track, as a way to apply what I learned to a real, messy, end-to-end problem instead of a clean tutorial dataset.

## What it does

Rocket League replay files don't contain a neat "score at 2:30" field — they're a raw dump of every network update sent during the match (car positions, boost pickups, ball touches, goals, the game clock, etc.), frame by frame. This project:

1. **Collects** replay IDs for ranked 1v1 (duels) matches from the [ballchasing.com](https://ballchasing.com) API.
2. **Downloads** the raw `.replay` files.
3. **Parses** them into JSON using [rattletrap](https://github.com/tfausak/rattletrap), an open-source Rocket League replay decoder.
4. **Extracts features** at a chosen elapsed-time cutoff (default: 150 seconds / 2:30 played) — goal difference, ball possession, boost management, average speed, distance traveled, time spent in each third of the field, and time on ground vs. in the air, all computed separately for each team.
5. **Trains a model** (Random Forest, tuned with grid search) to predict the eventual winner from that mid-game snapshot.

## Why this is harder than it sounds

Rocket League replay files don't store "seconds of gameplay elapsed" directly. The frame timestamp includes kickoff countdowns and goal-replay pauses, so it doesn't correspond to actual play time. To find the correct cutoff frame, the feature extractor instead tracks the replicated in-game property `SecondsRemaining`, which only counts down while the ball is actually live — the same clock the players see on screen.

Similarly, when a car gets demolished, the game spawns a *brand new* actor for it — so naively tracking "car #12" loses the player halfway through the match. The extractor resolves this by following the actor ownership chain (car → player replication info → team) and merging all of a player's car instances back together before computing per-player stats.

## Repository structure

```
.
├── 01_data_collection.ipynb          # Data collection: fetch replay IDs, download, parse, extract features → features.csv
├── 02_modeling.ipynb                 # EDA + model training (Random Forest, GridSearchCV) on features.csv
├── 03_batch_extract.py               # Runs rl_feature_extractor.py over a folder of parsed replays, writes features.csv
├── 04_rl_feature_extractor.py        # Core feature extraction logic (parses rattletrap JSON, computes mid-game features)
├── requirements.txt
└── output*.png                       # Saved plots (EDA / feature importance / learning curve)
```

## Setup

**1. Clone the repo and install dependencies**
```bash
git clone https://github.com/Adex-7/Rocket-league-ML-mid-game-winner-prediction-project.git
cd Rocket-league-ML-mid-game-winner-prediction-project
pip install -r requirements.txt
```

**2. Get a ballchasing.com API key**

Sign up at [ballchasing.com](https://ballchasing.com) and generate an API key from your account settings. Set it as an environment variable rather than hardcoding it:
```bash
# Windows (PowerShell)
setx BALLCHASING_API_KEY "your-key-here"

# macOS/Linux
export BALLCHASING_API_KEY="your-key-here"
```

**3. Download rattletrap**

This project uses [rattletrap](https://github.com/tfausak/rattletrap) to decode `.replay` binaries into JSON. Download the release for your OS and update the `RATTLETRAP_PATH` variable at the top of `rocket-timeseries-proj.ipynb` to point to it.

## Usage

Run `rocket-timeseries-proj.ipynb` top to bottom to collect replay IDs, download replays, parse them, and produce `features.csv`. Then run `rocket_projc.ipynb` to explore the data and train the model.

You can also run feature extraction on a single already-parsed replay directly:
```bash
python rl_feature_extractor.py path/to/parsed_replay.json
```

## Known limitations

- **Dataset size:** the collection pipeline targeted 1,500 replays, but ballchasing.com's rate limits meant only 558 downloaded successfully in this run. After dropping rows with missing values, the model was trained on a few hundred replays — small for the size of hyperparameter grid searched, so results should be read as a proof of concept rather than a robust benchmark.
- **Single time snapshot, not a true time series:** despite the notebook's name, features are computed at one fixed cutoff (2:30 played), not tracked continuously — a natural next step (see below).
- **Possession is a proxy, not ground truth:** it's estimated from time between consecutive ball touches credited to each team, not an official stat.

## Possible future work

- Collect a larger dataset (slower, steadier polling or a higher API tier) to make model evaluation more reliable.
- Extract features at multiple cutoffs (1:00, 2:00, 3:00...) to build an actual win-probability-over-time model.
- Try other playlists (2v2, 3v3) and compare which mid-game signals matter most at different team sizes.
- Package the trained model behind a simple script or app that takes a mid-match replay and outputs a live win probability.

## Tools & acknowledgments

Built with Python, pandas, scikit-learn, matplotlib/seaborn, and the [ballchasing.com API](https://ballchasing.com) and [rattletrap](https://github.com/tfausak/rattletrap) for replay data and parsing. I used Claude (Anthropic) as a coding assistant to help implement parts of the feature extraction, based on my own analysis of the rattletrap replay schema and the approach described above.

## About

Final-year AI student. This project follows completing DataCamp's Associate Data Scientist track and is my first published ML project — more to come as I keep building.

[[LinkedIn](https://www.linkedin.com/in/ahmed-a-alshehri)] · [GitHub](https://github.com/Adex-7)
