# Constrained Travel Recommender Research Project

This project compares three travel recommendation systems under realistic constraints such as budget, travel dates, destination choices, and traveler preferences. It was built as a research prototype to study whether increasingly complex recommendation systems produce better itineraries, better user experiences, or better objective evaluation scores.

The application is a Flask web app backed by local sample datasets for flights, hotels, and points of interest. It does not need a production database or live travel APIs.

## Project Goal

The project evaluates multiple recommendation approaches on the same constrained travel planning task:

1. Generate feasible travel itineraries from local sample data.
2. Rank those itineraries with different recommendation systems.
3. Let users select the itineraries they would actually choose.
4. Compare systems using objective metrics, user selections, survey responses, and MCDA analysis.

The core research question is:

> Does adding more preference modeling or LLM-based interaction improve travel recommendations enough to justify extra complexity and effort?

## Recommendation Systems

### System 1: Baseline Planner

System 1 is the simplest baseline.

It ranks feasible itineraries by:

1. Lowest total cost.
2. Shortest total travel time as a tiebreaker.

System 1 does not use traveler preferences directly in its ranking. Preference match is still displayed and measured, but only as an evaluation reference.

Main file:

```text
src/ranking.py
```

### System 2: Structured Preference Planner

System 2 uses a weighted scoring model.

It combines:

- normalized cost score
- normalized travel-time score
- trip-style preference match

The default weights are:

```text
cost = 0.5
time = 0.3
preference = 0.2
```

Users can adjust these weights in the System 2 interface.

Main file:

```text
src/ranking.py
```

### System 3: LLM Itinerary Planner

System 3 uses Ollama to interpret a natural-language trip request and generate recommendations from the local sample data.

Important: the LLM does not invent trips from the internet. It is given a compact list of feasible itineraries generated from the local data files, then selects and explains the best itinerary IDs.

System 3 is grounded to:

```text
data/flights.json
data/hotels.json
data/pois.json
```

If Ollama is not installed or not running, System 3 still works with a deterministic local fallback. The fallback is useful for testing, benchmarking, and classroom demos, but the real LLM behavior requires Ollama.

Main files:

```text
src/llm_client.py
src/system3.py
templates/system3.html
```

## Project Structure

```text
.
├── app.py                         # Flask app and study flow
├── data/
│   ├── flights.json               # Local sample flight data
│   ├── hotels.json                # Local sample hotel data
│   ├── pois.json                  # Local sample points of interest
│   └── scenario_grid.csv          # Controlled benchmark scenarios
├── src/
│   ├── generator.py               # Generates feasible itineraries
│   ├── ranking.py                 # System 1 and System 2 ranking logic
│   ├── system3.py                 # System 3 LLM-grounded ranking logic
│   ├── llm_client.py              # Minimal Ollama API client
│   ├── evaluate.py                # Evaluation metrics
│   ├── analysis_mcda.py           # Shannon entropy + PROMETHEE II analysis
│   └── presentation_analysis.py   # Presentation charts and summary outputs
├── templates/                     # Flask HTML pages
├── static/                        # CSS and browser JavaScript
├── experiments/run_grid.py        # Controlled benchmark runner
├── analysis/analyze_results.py    # Basic result summaries
├── results/                       # Benchmark and survey CSV files
├── outputs/                       # Generated figures/tables
└── research_sessions.jsonl        # Saved user-study session records
```

## How to Run the App in VS Code

Open the project folder in VS Code:

```text
/Users/jaironherrera/Desktop/research_seminar_spring_jherrera1 2
```

In VS Code:

1. Open the integrated terminal:

```text
Terminal > New Terminal
```

2. Make sure you are in the project folder:

```bash
pwd
```

You should see:

```text
/Users/jaironherrera/Desktop/research_seminar_spring_jherrera1 2
```

3. Check Python:

```bash
python --version
```

This project has been tested with Python 3.12.

4. Install Python packages if needed:

```bash
pip install flask pandas numpy matplotlib
```

5. Run the Flask app:

```bash
python -c "from app import app; app.run(debug=False, port=8000, use_reloader=False)"
```

6. Open the app in your browser:

```text
http://127.0.0.1:8000
```

Direct system pages:

```text
http://127.0.0.1:8000/system/s1
http://127.0.0.1:8000/system/s2
http://127.0.0.1:8000/system/s3
```

If port 8000 is already in use, run on another port:

```bash
python -c "from app import app; app.run(debug=False, port=8001, use_reloader=False)"
```

Then open:

```text
http://127.0.0.1:8001
```

## Installing Ollama

If you ran:

```bash
ollama pull llama3.2:3b
```

and got:

```text
zsh: command not found: ollama
```

that means Ollama is not installed yet, or the `ollama` command is not available in your terminal path.

### Option A: Install Ollama with Homebrew

If you use Homebrew:

```bash
brew install ollama
```

Start Ollama:

```bash
ollama serve
```

Open a second terminal tab and pull the model:

```bash
ollama pull llama3.2:3b
```

### Option B: Install the macOS App

Download Ollama from:

```text
https://ollama.com/download
```

Install and open the app once. Then return to the VS Code terminal and run:

```bash
ollama pull llama3.2:3b
```

### Test Ollama

Run:

```bash
ollama run llama3.2:3b
```

If the model opens a chat prompt, Ollama is working.

To exit the model chat, type:

```text
/bye
```

## Using a Different Ollama Model

System 3 defaults to:

```text
llama3.2:3b
```

You can use a different model by setting `OLLAMA_MODEL` before running the app:

```bash
export OLLAMA_MODEL=llama3.2:3b
python -c "from app import app; app.run(debug=False, port=8000, use_reloader=False)"
```

Smaller models are faster. Larger models may give better natural-language reasoning but can be slower. On an 8GB MacBook Air, `llama3.1:8b` can be slow enough to trigger request timeouts, so `llama3.2:3b` is the safer default.

You can also increase the app's Ollama timeout:

```bash
export OLLAMA_TIMEOUT=180
python -c "from app import app; app.run(debug=False, port=8000, use_reloader=False)"
```

## How the Itinerary Generator Works

The generator builds feasible itineraries from local JSON files.

It filters by:

- origin airport
- destination airport
- departure and return date window
- budget

Then it combines:

- one outbound flight
- one return flight
- one hotel
- three days of planned points of interest

The generator enforces hard constraints before ranking. This means the ranking systems compare feasible trips rather than trying to repair invalid trips later.

Main file:

```text
src/generator.py
```

## Evaluation Metrics

The project uses several objective metrics.

### Constraint Satisfaction Accuracy

Measures the share of top-k itineraries that satisfy hard constraints such as budget and date window.

Because the generator filters infeasible trips first, this is usually 1.0.

### Preference Alignment

Measures the average trip-style match score among the top-k recommendations.

This is based on:

- climate preference
- activity preference
- crowding preference

### Ranking Stability

Measures how much the top-k ranking changes when the budget is perturbed by plus or minus $100.

Higher top-k overlap means the system is more stable.

### Runtime

Measures how long each system takes to rank recommendations.

For System 3, runtime includes the Ollama call when Ollama is available. If Ollama is not running, runtime reflects the local fallback.

Main file:

```text
src/evaluate.py
```

## Running the Controlled Benchmark

The benchmark scenarios are in:

```text
data/scenario_grid.csv
```

Run:

```bash
python experiments/run_grid.py --grid data/scenario_grid.csv --out results/results_grid_with_s3.csv
```

If Ollama is running, System 3 will use it. If not, System 3 will use the fallback.

The output CSV includes S1, S2, and S3 columns when using the updated benchmark runner.

## Running MCDA Analysis

The MCDA analysis uses:

- Shannon entropy weighting
- PROMETHEE II ranking

Run:

```bash
python -m src.analysis_mcda
```

The MCDA code is backward-compatible:

- old results with only S1/S2 still work
- new results with S3 columns include S3 as a third alternative
- old session records without `system3` are still accepted

Main file:

```text
src/analysis_mcda.py
```

## Generating Presentation Outputs

To regenerate charts and summary tables:

```bash
python -m src.presentation_analysis
```

Outputs are saved in:

```text
outputs/
```

Generated artifacts include:

- objective metric charts
- survey comparison charts
- session-choice charts
- presentation summary table
- findings markdown

## User Study Flow

The intended study flow is:

1. Start at the home page.
2. Run System 1.
3. Select up to three itineraries.
4. Continue to System 2.
5. Select up to three itineraries.
6. Continue to System 3.
7. Enter a natural-language trip request.
8. Select up to three LLM-generated recommendations.
9. Complete the survey.
10. View the comparison page.

Saved study records are appended to:

```text
research_sessions.jsonl
```

Each new full session can include:

- `system1`
- `system2`
- `system3`
- selected itinerary IDs
- selected itinerary cards
- automatic metrics
- rank-based choice metrics

## Important Notes

System 3 does not browse the internet.

System 3 does not call live travel APIs.

System 3 does not invent prices, hotels, flights, destinations, or POIs.

System 3 is designed to be grounded in the same local sample data as Systems 1 and 2 so that the comparison remains fair.

If Ollama is missing, System 3 uses a transparent fallback. This is good for app stability, but for the actual LLM comparison you should install Ollama and verify that `ollama run llama3.2:3b` works before collecting final results.

## Troubleshooting

### `zsh: command not found: ollama`

Ollama is not installed or not on your PATH.

Install it with Homebrew:

```bash
brew install ollama
```

Or download it from:

```text
https://ollama.com/download
```

### Flask debug mode gives an error

Use this command instead of `python app.py`:

```bash
python -c "from app import app; app.run(debug=False, port=8000, use_reloader=False)"
```

### `ModuleNotFoundError`

Install the required packages:

```bash
pip install flask pandas numpy matplotlib
```

### Port 8000 is already busy

Run on port 8001:

```bash
python -c "from app import app; app.run(debug=False, port=8001, use_reloader=False)"
```

### System 3 says it used `local_fallback`

That means Ollama was unavailable, timed out, or returned invalid JSON.

Check that Ollama is installed:

```bash
ollama --version
```

Check that the model exists:

```bash
ollama list
```

Pull the default model:

```bash
ollama pull llama3.2:3b
```

Then restart the Flask app.
