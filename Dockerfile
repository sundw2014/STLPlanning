# STLPlanning (Sun, Chen, Mitra, Fan, "Multi-Agent Motion Planning From Signal Temporal
# Logic Specifications", RA-L 2022) - headless, CPU-only, licence-free replication.
#
# Upstream needs the licensed Gurobi optimizer. This image does NOT contain Gurobi:
# docker/shim/gurobipy.py is an unofficial, minimal stand-in (not Gurobi, not affiliated
# with Gurobi) for the gurobipy calls used by PWLPlan.py/vis.py that solves the same MILP
# with HiGHS (highspy). It is put on PYTHONPATH only inside this image (ENV below), so
# it never shadows a real gurobipy outside the container. Upstream files are used unchanged.
#
# Build:
#   docker build -t osrr/sundw2014__stlplanning:demo .
# Run the default demo (stlcg-1 and stlcg-2, about 10 s, prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --cpus=3 osrr/sundw2014__stlplanning:demo
# Run other / all examples (stlcg-1 stlcg-2 wall-1 wall-2 rover-1 rover-2 doorpuzzle-1
# doorpuzzle-2); with HiGHS the larger ones run up to STL_TIME_LIMIT each:
#   docker run --rm --cpus=3 osrr/sundw2014__stlplanning:demo python3 docker/run_demo.py wall-1 rover-2
# Keep the plots (PNG) and plans (JSON):
#   docker run --rm --cpus=3 -e STL_OUTPUT_DIR=/out -v "$PWD/out:/out" --user "$(id -u):$(id -g)" \
#     osrr/sundw2014__stlplanning:demo
# Environment: STL_TIME_LIMIT (s per MILP solve, default 600), STL_THREADS (HiGHS threads, 3),
#   STL_HEURISTIC_EFFORT (HiGHS mip_heuristic_effort, 0.05), STL_EXAMPLES (default example
#   list), STL_WRITE_LP=1 (write test.lp like upstream).
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg MAKEFLAGS=-j3

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libgmp-dev \
 && rm -rf /var/lib/apt/lists/*

RUN pip install "numpy==1.26.4" "matplotlib==3.8.4" "scipy==1.13.1" "pycddlib==2.1.7" \
        "pypoman==1.1.0" "highspy==1.7.2"

WORKDIR /opt/STLPlanning
COPY . /opt/STLPlanning

ENV PYTHONPATH=/opt/STLPlanning/docker/shim \
    STL_EXAMPLES="stlcg-1 stlcg-2"

RUN useradd -m -u 1000 planner
USER planner

CMD ["python3", "docker/run_demo.py"]
