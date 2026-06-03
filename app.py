"""AI Based School Bus Route Optimization System."""

import io
import json
import os
from datetime import datetime, timedelta
from functools import wraps
from math import isfinite
from urllib.parse import urlencode

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash

from algorithms.astar import astar
from algorithms.bfs import bfs
from algorithms.dfs import dfs
from algorithms.ucs import ucs
from models.database import execute, get_connection, init_db, query_all, query_one


app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-secret-in-production")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("FLASK_ENV") == "production"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(minutes=30)
app.config["GOOGLE_MAPS_API_KEY"] = os.environ.get("GOOGLE_MAPS_API_KEY", "")

ALGORITHM_OPTIONS = [
    {
        "name": "A*",
        "type": "Heuristic shortest path",
        "description": "Uses distance plus straight-line direction to reach the school efficiently.",
    },
    {
        "name": "UCS",
        "type": "Lowest cost path",
        "description": "Chooses the route with the smallest total road distance.",
    },
    {
        "name": "BFS",
        "type": "Fewest stops path",
        "description": "Finds a route with the lowest number of stop-to-stop hops.",
    },
    {
        "name": "DFS",
        "type": "Deep traversal path",
        "description": "Explores one route branch deeply before trying alternatives.",
    },
]


def login_required(view):
    """Protect dashboard routes from anonymous visitors."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin_id"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def get_graph_data():
    """Return graph adjacency list and node positions from SQLite."""
    stops = query_all("SELECT * FROM bus_stops")
    edges = query_all("SELECT * FROM route_edges")
    graph = {stop["name"]: {} for stop in stops}
    positions = {stop["name"]: (stop["longitude"], stop["latitude"]) for stop in stops}

    for edge in edges:
        graph[edge["source"]][edge["target"]] = {
            "distance": edge["distance"],
            "time": edge["time"],
        }
        graph[edge["target"]][edge["source"]] = {
            "distance": edge["distance"],
            "time": edge["time"],
        }
    return graph, positions


def bayesian_traffic_factor(condition):
    """Estimate traffic delay using stored probabilities as Bayesian evidence."""
    rows = query_all("SELECT * FROM traffic_data")
    if not rows:
        return 1.0

    condition_rows = [row for row in rows if row["condition"].lower() == condition.lower()]
    evidence = condition_rows or rows
    weighted_delay = sum(row["probability"] * row["delay_factor"] for row in evidence)
    probability_mass = sum(row["probability"] for row in evidence) or 1
    return round(weighted_delay / probability_mass, 2)


def minimax_traffic_decision(route_time, capacity_ok, max_ride_ok):
    """Choose a route action using simple minimax-style decision scoring."""
    options = [
        {"action": "Proceed", "best": 8, "worst": 4},
        {"action": "Use alternate road", "best": 7, "worst": 5},
        {"action": "Delay departure by 10 minutes", "best": 6, "worst": 3},
    ]
    if not capacity_ok or not max_ride_ok or route_time > 45:
        options[0]["worst"] = 1
        options[1]["worst"] = 6
    return max(options, key=lambda item: min(item["best"], item["worst"]))["action"]


def apply_csp_constraints(bus, student_count, estimated_time):
    """Validate capacity, ride-time, and scheduling constraints."""
    capacity_ok = student_count <= bus["capacity"]
    max_ride_ok = estimated_time <= 60
    schedule_ok = datetime.now().hour not in {0, 1, 2, 3, 4}
    return {
        "capacity_ok": capacity_ok,
        "max_ride_ok": max_ride_ok,
        "schedule_ok": schedule_ok,
        "overall": capacity_ok and max_ride_ok and schedule_ok,
        "messages": [
            "Bus capacity is valid" if capacity_ok else "Bus capacity exceeded",
            "Ride time is within limit" if max_ride_ok else "Ride time exceeds 60 minutes",
            "Schedule window is valid" if schedule_ok else "Scheduling window is not recommended",
        ],
    }


def run_algorithm(algorithm, graph, positions, start, goal, traffic_factor):
    """Dispatch route generation to the selected search algorithm."""
    if algorithm == "DFS":
        return dfs(graph, start, goal, traffic_factor)
    if algorithm == "UCS":
        return ucs(graph, start, goal, traffic_factor)
    if algorithm == "A*":
        return astar(graph, positions, start, goal, traffic_factor)
    return bfs(graph, start, goal, traffic_factor)


def get_connected_stop_names():
    """Return stop names that have at least one route edge."""
    edges = query_all("SELECT source, target FROM route_edges")
    names = set()
    for edge in edges:
        names.add(edge["source"])
        names.add(edge["target"])
    return names


def route_found(result):
    """Check whether an algorithm returned usable route values."""
    return (
        bool(result.get("path"))
        and isfinite(result.get("distance", float("inf")))
        and isfinite(result.get("time", float("inf")))
    )


def get_stop_coordinates(path):
    """Return coordinates for every stop name in a path."""
    if not path:
        return []

    placeholders = ",".join("?" for _ in path)
    rows = query_all(
        f"SELECT name, latitude, longitude FROM bus_stops WHERE name IN ({placeholders})",
        tuple(path),
    )
    coordinate_map = {row["name"]: row for row in rows}
    return [
        coordinate_map[name]
        for name in path
        if name in coordinate_map
    ]


def build_google_maps_data(path):
    """Build Google Maps embed and directions URLs for a route path."""
    coordinates = get_stop_coordinates(path)
    if len(coordinates) < 2:
        return {
            "embed_url": None,
            "directions_url": None,
            "has_key": bool(app.config["GOOGLE_MAPS_API_KEY"]),
        }

    def pair(stop):
        return f"{stop['latitude']},{stop['longitude']}"

    origin = pair(coordinates[0])
    destination = pair(coordinates[-1])
    waypoints = "|".join(pair(stop) for stop in coordinates[1:-1])

    directions_params = {
        "api": "1",
        "origin": origin,
        "destination": destination,
        "travelmode": "driving",
        "hl": "en",
        "gl": "us",
    }
    embed_params = {
        "key": app.config["GOOGLE_MAPS_API_KEY"],
        "origin": origin,
        "destination": destination,
        "mode": "driving",
        "hl": "en",
        "gl": "us",
    }
    
    if waypoints:
        directions_params["waypoints"] = waypoints
        embed_params["waypoints"] = waypoints

    return {
        "embed_url": (
            "https://www.google.com/maps/embed/v1/directions?"
            + urlencode(embed_params)
            if app.config["GOOGLE_MAPS_API_KEY"]
            else None
        ),
        "directions_url": "https://www.google.com/maps/dir/?" + urlencode(directions_params),
        "has_key": bool(app.config["GOOGLE_MAPS_API_KEY"]),
    }


def optimize_route(algorithm="A*", start="Depot", goal="School", condition="Moderate", bus_id=1):
    """Generate route, compare algorithms, apply CSP, and save the result."""
    graph, positions = get_graph_data()
    traffic_factor = bayesian_traffic_factor(condition)
    bus = query_one("SELECT * FROM buses WHERE id = ?", (bus_id,)) or query_one("SELECT * FROM buses LIMIT 1")
    students = query_all("SELECT * FROM students")

    if not bus:
        return {
            "algorithm": algorithm,
            "path": [],
            "distance": None,
            "time": None,
            "visited": [],
            "description": "Add a bus before generating a route.",
            "route_found": False,
            "constraints": {
                "capacity_ok": False,
                "max_ride_ok": False,
                "schedule_ok": True,
                "overall": False,
                "messages": ["Add at least one real bus before optimizing routes"],
            },
            "traffic_factor": traffic_factor,
            "traffic_condition": condition,
            "decision": "Add bus data",
            "fuel_usage": None,
            "bus": {},
            "student_count": len(students),
            "comparisons": [],
        }

    selected = run_algorithm(algorithm, graph, positions, start, goal, traffic_factor)
    selected["route_found"] = route_found(selected)

    comparisons = []
    for name in ["BFS", "DFS", "UCS", "A*"]:
        result = run_algorithm(name, graph, positions, start, goal, traffic_factor)
        found = route_found(result)
        comparisons.append(
            {
                "algorithm": name,
                "distance": result["distance"] if found else None,
                "time": result["time"] if found else None,
                "stops": len(result["path"]) if found else 0,
                "score": round(result["distance"] * 0.65 + result["time"] * 0.35, 2) if found else None,
                "route_found": found,
            }
        )

    if not selected["route_found"]:
        selected.update(
            {
                "constraints": {
                    "capacity_ok": False,
                    "max_ride_ok": False,
                    "schedule_ok": True,
                    "overall": False,
                    "messages": [
                        f"No connected route found from {start} to {goal}",
                        "Choose connected stops such as Depot and School",
                    ],
                },
                "traffic_factor": traffic_factor,
                "traffic_condition": condition,
                "decision": "Select connected stops",
                "fuel_usage": None,
                "bus": dict(bus) if bus else {},
                "student_count": len(students),
                "comparisons": comparisons,
            }
        )
        return selected

    student_count = len(students)
    constraints = apply_csp_constraints(bus, student_count, selected["time"])
    decision = minimax_traffic_decision(
        selected["time"], constraints["capacity_ok"], constraints["max_ride_ok"]
    )
    fuel_usage = round(selected["distance"] / max(bus["fuel_efficiency"], 1), 2)

    if selected["path"]:
        execute(
            """
            INSERT INTO routes (bus_id, algorithm, path, total_distance, estimated_time, fuel_usage)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                bus["id"],
                selected["algorithm"],
                " -> ".join(selected["path"]),
                selected["distance"],
                selected["time"],
                fuel_usage,
            ),
        )

    selected.update(
        {
            "constraints": constraints,
            "traffic_factor": traffic_factor,
            "traffic_condition": condition,
            "decision": decision,
            "fuel_usage": fuel_usage,
            "bus": dict(bus),
            "student_count": student_count,
            "comparisons": comparisons,
        }
    )
    return selected


def create_graph_image(path=None):
    """Render a route graph as a PNG image and return its relative URL path."""
    graph_data, positions = get_graph_data()
    if not graph_data:
        return create_empty_graph_image("Add real bus stops to build the route map.")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError:
        return create_fallback_graph_image(path)

    graph = nx.Graph()
    for source, neighbors in graph_data.items():
        for target, edge in neighbors.items():
            graph.add_edge(source, target, weight=edge["distance"])

    plt.figure(figsize=(10, 6))
    route_edges = set(zip(path or [], (path or [])[1:]))
    colors = []
    widths = []
    for source, target in graph.edges():
        if (source, target) in route_edges or (target, source) in route_edges:
            colors.append("#f4b400")
            widths.append(4)
        else:
            colors.append("#7b8da8")
            widths.append(1.7)

    nx.draw_networkx_nodes(graph, positions, node_color="#0b5cab", node_size=900)
    nx.draw_networkx_edges(graph, positions, edge_color=colors, width=widths)
    nx.draw_networkx_labels(graph, positions, font_size=8, font_color="white")
    labels = nx.get_edge_attributes(graph, "weight")
    nx.draw_networkx_edge_labels(graph, positions, edge_labels=labels, font_size=8)
    plt.axis("off")
    plt.tight_layout()

    output_dir = os.path.join(app.static_folder, "images")
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "route_graph.png")
    plt.savefig(file_path, dpi=160, transparent=True)
    plt.close()
    return "images/route_graph.png"


def create_empty_graph_image(message):
    """Create a neutral map placeholder when there is no route data yet."""
    output_dir = os.path.join(app.static_folder, "images")
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "route_graph.svg")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">
<rect width="900" height="520" rx="12" fill="#f8fbfd"/>
<rect x="42" y="42" width="816" height="436" rx="12" fill="#ffffff" stroke="#dce4ee" stroke-width="2"/>
<circle cx="450" cy="220" r="54" fill="#e8f6f5"/>
<path d="M450 176c-32 0-58 26-58 58 0 43 58 110 58 110s58-67 58-110c0-32-26-58-58-58zm0 82a24 24 0 1 1 0-48 24 24 0 0 1 0 48z" fill="#0f8f8c"/>
<text x="450" y="390" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700" fill="#10233f">{message}</text>
</svg>"""
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(svg)
    return "images/route_graph.svg"


def create_fallback_graph_image(path=None):
    """Create a simple SVG graph when optional plotting packages are unavailable."""
    stops = query_all("SELECT * FROM bus_stops")
    edges = query_all("SELECT * FROM route_edges")
    if not stops:
        return create_empty_graph_image("Add real bus stops to build the route map.")
    path_edges = set(zip(path or [], (path or [])[1:]))
    min_lat = min(stop["latitude"] for stop in stops)
    max_lat = max(stop["latitude"] for stop in stops)
    min_lon = min(stop["longitude"] for stop in stops)
    max_lon = max(stop["longitude"] for stop in stops)

    def scale(stop):
        x = 60 + ((stop["longitude"] - min_lon) / max(max_lon - min_lon, 0.001)) * 760
        y = 430 - ((stop["latitude"] - min_lat) / max(max_lat - min_lat, 0.001)) * 340
        return round(x, 1), round(y, 1)

    position_map = {stop["name"]: scale(stop) for stop in stops}
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">',
        '<rect width="900" height="520" rx="12" fill="#eef5ff"/>',
    ]
    for edge in edges:
        x1, y1 = position_map[edge["source"]]
        x2, y2 = position_map[edge["target"]]
        active = (edge["source"], edge["target"]) in path_edges or (edge["target"], edge["source"]) in path_edges
        color = "#f4b400" if active else "#7b8da8"
        width = "6" if active else "3"
        lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    for name, (x, y) in position_map.items():
        lines.append(f'<circle cx="{x}" cy="{y}" r="25" fill="#0b5cab"/>')
        lines.append(f'<text x="{x}" y="{y + 4}" text-anchor="middle" font-family="Arial" font-size="10" fill="white">{name}</text>')
    lines.append("</svg>")

    output_dir = os.path.join(app.static_folder, "images")
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "route_graph.svg")
    with open(file_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
    return "images/route_graph.svg"


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("admin_id"):
        return redirect(url_for("dashboard"))

    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        admin = query_one("SELECT * FROM admin WHERE username = ?", (username,))
        if admin and check_password_hash(admin["password_hash"], password):
            session.permanent = True
            session["admin_id"] = admin["id"]
            session["username"] = admin["username"]
            return redirect(url_for("dashboard"))
        error = "Invalid username or password"
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def home():
    return redirect(url_for("dashboard"))


@app.route("/about")
@login_required
def about():
    return render_template("about.html")


@app.route("/contact")
@login_required
def contact():
    return render_template("contact.html")


@app.route("/dashboard")
@login_required
def dashboard():
    stats = {
        "students": query_one("SELECT COUNT(*) AS count FROM students")["count"],
        "buses": query_one("SELECT COUNT(*) AS count FROM buses")["count"],
        "stops": query_one("SELECT COUNT(*) AS count FROM bus_stops")["count"],
        "routes": query_one("SELECT COUNT(*) AS count FROM routes")["count"],
    }
    latest_routes = query_all("SELECT * FROM routes ORDER BY created_at DESC LIMIT 5")
    traffic = query_all("SELECT * FROM traffic_data")
    return render_template("dashboard.html", stats=stats, latest_routes=latest_routes, traffic=traffic)


@app.route("/buses", methods=["GET", "POST"])
@login_required
def buses():
    if request.method == "POST":
        execute(
            """
            INSERT INTO buses (bus_number, driver, capacity, current_load, fuel_efficiency)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                request.form["bus_number"],
                request.form["driver"],
                int(request.form["capacity"]),
                int(request.form.get("current_load", 0)),
                float(request.form.get("fuel_efficiency", 5.5)),
            ),
        )
        return redirect(url_for("buses"))
    return render_template("buses.html", buses=query_all("SELECT * FROM buses"))


@app.route("/students", methods=["GET", "POST"])
@login_required
def students():
    if request.method == "POST":
        if not query_one("SELECT id FROM bus_stops WHERE id = ?", (request.form["stop_id"],)):
            return redirect(url_for("students"))
        execute(
            """
            INSERT INTO students (name, address, stop_id, grade, attendance_status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                request.form["name"],
                request.form["address"],
                int(request.form["stop_id"]),
                request.form.get("grade", ""),
                request.form.get("attendance_status", "Present"),
            ),
        )
        return redirect(url_for("students"))
    stops = query_all("SELECT * FROM bus_stops")
    rows = query_all(
        """
        SELECT students.*, bus_stops.name AS stop_name
        FROM students
        LEFT JOIN bus_stops ON students.stop_id = bus_stops.id
        ORDER BY students.id DESC
        """
    )
    return render_template("students.html", students=rows, stops=stops)


@app.route("/stops", methods=["GET", "POST"])
@login_required
def stops():
    if request.method == "POST":
        if request.form.get("form_type") == "edge":
            execute(
                """
                INSERT INTO route_edges (source, target, distance, time)
                VALUES (?, ?, ?, ?)
                """,
                (
                    request.form["source"],
                    request.form["target"],
                    float(request.form["distance"]),
                    int(request.form["time"]),
                ),
            )
        else:
            execute(
                """
                INSERT INTO bus_stops (name, address, latitude, longitude, students_waiting)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    request.form["name"],
                    request.form["address"],
                    float(request.form["latitude"]),
                    float(request.form["longitude"]),
                    int(request.form.get("students_waiting", 0)),
                ),
            )
        return redirect(url_for("stops"))
    return render_template(
        "stops.html",
        stops=query_all("SELECT * FROM bus_stops"),
        edges=query_all("SELECT * FROM route_edges ORDER BY id DESC"),
    )


@app.route("/optimize", methods=["GET", "POST"])
@login_required
def optimize():
    connected_stops = get_connected_stop_names()
    stops_list = [
        stop for stop in query_all("SELECT * FROM bus_stops")
        if stop["name"] in connected_stops
    ]
    buses_list = query_all("SELECT * FROM buses")
    result = None
    google_maps = build_google_maps_data([])
    selected_values = {
        "algorithm": "A*",
        "start": "Depot",
        "goal": "School",
        "traffic_condition": "Moderate",
        "bus_id": buses_list[0]["id"] if buses_list else None,
    }
    graph_image = create_graph_image()
    if request.method == "POST":
        selected_values = {
            "algorithm": request.form.get("algorithm", "A*"),
            "start": request.form.get("start", "Depot"),
            "goal": request.form.get("goal", "School"),
            "traffic_condition": request.form.get("traffic_condition", "Moderate"),
            "bus_id": int(request.form.get("bus_id", 1)),
        }
        result = optimize_route(
            selected_values["algorithm"],
            selected_values["start"],
            selected_values["goal"],
            selected_values["traffic_condition"],
            selected_values["bus_id"],
        )
        graph_image = create_graph_image(result["path"])
        google_maps = build_google_maps_data(result["path"])
    return render_template(
        "optimize.html",
        stops=stops_list,
        buses=buses_list,
        result=result,
        graph_image=graph_image,
        google_maps=google_maps,
        algorithms=ALGORITHM_OPTIONS,
        selected=selected_values,
    )


@app.route("/analytics")
@login_required
def analytics():
    routes = query_all("SELECT * FROM routes ORDER BY created_at DESC LIMIT 20")
    attendance = query_all(
        "SELECT attendance_status, COUNT(*) AS count FROM students GROUP BY attendance_status"
    )
    return render_template("analytics.html", routes=routes, attendance=attendance)


@app.route("/api/optimize", methods=["POST"])
@login_required
def api_optimize():
    payload = request.get_json(force=True)
    result = optimize_route(
        payload.get("algorithm", "A*"),
        payload.get("start", "Depot"),
        payload.get("goal", "School"),
        payload.get("traffic_condition", "Moderate"),
        int(payload.get("bus_id", 1)),
    )
    return jsonify(result)


@app.route("/api/simulation")
@login_required
def api_simulation():
    rows = query_all("SELECT * FROM traffic_data")
    simulation = [
        {
            "area": row["area"],
            "condition": row["condition"],
            "delay": row["delay_factor"],
            "vehicle_flow": round(100 - (row["delay_factor"] - 1) * 90),
        }
        for row in rows
    ]
    return jsonify(simulation)


@app.route("/api/analytics")
@login_required
def api_analytics():
    routes = query_all("SELECT algorithm, AVG(total_distance) AS distance, AVG(estimated_time) AS time FROM routes GROUP BY algorithm")
    return jsonify(routes)


@app.route("/export/pdf")
@login_required
def export_pdf():
    try:
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError:
        return Response(
            "Install matplotlib from requirements.txt to export PDF reports.",
            status=503,
            mimetype="text/plain",
        )

    routes = query_all("SELECT * FROM routes ORDER BY created_at DESC LIMIT 10")
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.93, "AI Based School Bus Route Optimization Report", fontsize=16, weight="bold")
        y = 0.87
        if not routes:
            fig.text(0.08, y, "No generated routes yet. Create a route from the optimization page.", fontsize=11)
        for route in routes:
            line = (
                f"{route['created_at']} | {route['algorithm']} | "
                f"{route['total_distance']} km | {route['estimated_time']} min | "
                f"Fuel {route['fuel_usage']} L"
            )
            fig.text(0.08, y, line, fontsize=10)
            y -= 0.04
            fig.text(0.10, y, route["path"], fontsize=9)
            y -= 0.06
        fig.text(0.08, 0.06, "Generated by Flask + SQLite + NetworkX + AI search algorithms.", fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="route_report.pdf", mimetype="application/pdf")


@app.route("/database.json")
@login_required
def sample_database_json():
    data = {
        "stops": query_all("SELECT * FROM bus_stops"),
        "edges": query_all("SELECT * FROM route_edges"),
        "traffic": query_all("SELECT * FROM traffic_data"),
    }
    return Response(json.dumps(data, indent=2), mimetype="application/json")


init_db()


if __name__ == "__main__":
    app.run(debug=True)
