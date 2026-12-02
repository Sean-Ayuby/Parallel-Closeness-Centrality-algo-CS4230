# Parallel Closeness Centrality

## Requirements

- Python 3
- MPI implementation

## Setup

### Windows

Install [Microsoft MPI](https://learn.microsoft.com/message-passing-interface/microsoft-mpi).

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install mpi4py networkx
```

### macOS

Install Open MPI and the Python packages:

```bash
brew install open-mpi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install mpi4py networkx
```

Run from the repository root.

## Run (parallel)

**Windows:**

```powershell
mpiexec -n 4 python -u main.py
```

**macOS:**

```bash
mpiexec -n 4 python -u main.py
```

## Output

- `output/ClosnessCentrality` - centrality value for each processed node
- `output/Results` - worker statistics, average, top 5 nodes, and runtime