# archbench-env: the agent's workstation. No CAD program; geometry is written with Python.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends tmux asciinema procps less nano \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==2.* scipy shapely trimesh manifold3d mapbox-earcut ezdxf matplotlib pyyaml networkx
WORKDIR /app
