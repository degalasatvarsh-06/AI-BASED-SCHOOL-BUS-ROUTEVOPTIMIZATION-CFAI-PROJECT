# AI Based School Bus Route Optimization System

A complete Flask mini project for optimizing school bus pickup/drop routes using AI search algorithms, CSP constraints, Bayesian traffic prediction, and minimax-style traffic decisions.

## Features

- Admin login with seeded credentials
- Dashboard with route, traffic, bus, stop, and student counts
- Bus management with capacity and fuel efficiency
- Student management with address, stop, grade, and attendance tracking
- Bus stop management
- Route optimization using BFS, DFS, UCS, and A* search
- CSP checks for capacity, ride time, and schedule window
- Bayesian reasoning for traffic delay factor
- Minimax-style traffic decision recommendation
- NetworkX and Matplotlib graph/map visualization
- Algorithm comparison section
- Result analytics with canvas chart
- PDF report export
- SQLite sample dataset and REST APIs

## Project Structure

```text
project/
├── app.py
├── algorithms/
│   ├── bfs.py
│   ├── dfs.py
│   ├── ucs.py
│   ├── astar.py
│   └── common.py
├── templates/
├── static/
│   ├── css/
│   ├── js/
│   └── images/
├── database/
├── models/
│   └── database.py
├── requirements.txt
└── README.md
```

## Login

```text
Username: admin
Password: admin123
```

## How To Run In VS Code

1. Open this folder in VS Code.
2. Open the terminal in VS Code.
3. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
pip install -r requirements.txt
```

5. Start the Flask app:

```powershell
python app.py
```

Optional Google Maps embed:

```powershell
$env:GOOGLE_MAPS_API_KEY="YOUR_GOOGLE_MAPS_EMBED_API_KEY"
python app.py
```

6. Open the website:

```text
http://127.0.0.1:5000
```

The SQLite database is created automatically at `database/school_bus.db` on the first run with sample buses, students, stops, route edges, and traffic records.

## REST APIs

- `POST /api/optimize` generates a route.
- `GET /api/simulation` returns traffic simulation data.
- `GET /api/analytics` returns algorithm analytics.
- `GET /database.json` returns sample graph and traffic data.

Example optimization payload:

```json
{
  "algorithm": "A*",
  "start": "Depot",
  "goal": "School",
  "traffic_condition": "Moderate",
  "bus_id": 1
}
```

## Algorithm Notes

- BFS minimizes number of graph levels/stops.
- DFS demonstrates deep traversal and backtracking behavior.
- UCS minimizes cumulative route distance.
- A* combines route distance with a straight-line coordinate heuristic.

The app then applies CSP constraints and traffic reasoning before storing the route result.
