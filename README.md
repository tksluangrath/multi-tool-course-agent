# Course Recommendation Agent

A chat assistant that recommends Coursera courses. You tell it what you want to learn and what you already know. It finds courses, builds a beginner to advanced learning path, estimates how many weeks it will take, and shows which skills you are missing.

It runs on a local Llama 3.1 model through Ollama by default. Gemini and Claude also work.

## What it does

- **Search** courses by topic with semantic search (sentence-transformers and ChromaDB).
- **Match skills**: find courses that teach the skills you list.
- **Learning paths**: pick Beginner, Intermediate, and Advanced courses for a goal, then order them inside each level.
- **Timelines**: turn course hours into a week-by-week plan based on your study hours.
- **Skill gaps**: compare your skills to a goal and list what to learn first.
- **Prerequisites**: show which courses to take before a given course.
- **Profiles**: your skills, goal, and study hours are saved between sessions.
- **Memory**: the agent remembers which courses it already suggested and tries not to repeat them.

The agent is a LangGraph graph. A router step decides if a message is a normal request, too vague (the agent asks a follow-up question), or a profile change (the agent confirms before overwriting). Normal requests go to a tool-calling loop with 9 tools.

Data: 2,759 Coursera courses, 1,754 skills, and 3,682 prerequisite links.

## Project layout

```
app/streamlit_app.py      Web app (chat, profile editor, course explorer, charts)
src/agents/
  chat_cli.py             Command-line chat
  course_advisor.py       The LangGraph agent
  state.py                Graph state
src/tools/
  recommender_tools.py    The 9 tools the agent can call
src/recommender/
  content_based.py        Search, skill matching, learning paths, skill gaps
  path_graph.py           Ordering, timelines, prerequisite chains
  hybrid.py               Collaborative filtering on synthetic users (used by evaluator.py)
  evaluator.py            Offline metrics: precision, recall, NDCG, coverage, diversity
src/utils/
  fetch_coursera_data.py  Downloads the dataset from Kaggle
  data_cleaner.py         Cleans the raw CSV
  database.py             SQLite models; builds the database
  embeddings.py           Builds the vector index
  llm_config.py           Picks the LLM (Ollama, Gemini, or Claude)
docs/                     Build notes for each phase
```

## Setup

You need Python 3.11+ and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt
ollama pull llama3.1
cp .env.template .env
```

To use Gemini or Claude instead, set `LLM_PROVIDER=gemini` or `LLM_PROVIDER=claude` in `.env` and add `GEMINI_API_KEY` or `CLAUDE_API_KEY`.

### Build the data

1. Get the [Coursera 2025 dataset](https://www.kaggle.com/datasets/yosefxx590/coursera-courses-and-skills-dataset-2025) and save it as `data/raw/coursera.csv`. Or download it with a script (needs `pip install kagglehub` and a Kaggle API key):

   ```bash
   python src/utils/fetch_coursera_data.py
   ```

2. Run these from the repo root, in order:

   ```bash
   python src/utils/data_cleaner.py   # writes data/processed/cleaned_courses.csv
   python src/utils/database.py       # writes data/courses.db
   python src/utils/embeddings.py     # writes data/embeddings/chroma_db
   ```

`database.py` deletes and rebuilds the database, so saved user profiles are lost.

## Usage

Web app:

```bash
streamlit run app/streamlit_app.py
```

Command line:

```bash
python src/agents/chat_cli.py --user alice
```

In the CLI you can also type `/profile`, `/skills Python, SQL`, `/goal <text>`, `/hours 8`, `/history`, `/reset`, and `/quit`.

Example questions:

- "Find beginner courses on SQL"
- "Build me a learning path for data science. I know Python."
- "How long will machine learning take at 5 hours a week?"
- "What should I take before Deep Learning?"

### Docker

```bash
cp .env.template .env
docker compose up --build
```

Then open http://localhost:8501. The first run downloads Llama 3.1 (about 4.7 GB). Build the data on your machine first, because the container mounts `./data` read-only. Note that the container keeps its SQLite database (profiles, chat history, course details) in a separate volume, which starts empty, so course detail and prerequisite lookups return nothing there until you build that database inside the container.

### Evaluation

```bash
python src/recommender/evaluator.py
```

This compares content-based search with collaborative filtering. The collaborative side uses 100 synthetic users, since there is no real user history. The live agent only uses content-based results.

## Known limits

- Prerequisites come from a simple rule: same category, easier level, and at least 2 shared skills. Links across categories (like statistics before machine learning) are missed.
- Timelines can look long when a path includes Specializations, which are bundles of many courses.

## License

MIT
