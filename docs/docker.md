# The service container (Day 22)

Files:
- `Dockerfile`, `.dockerignore`;
- `docker/requirements.txt`, written by `scripts/pin_container_requirements.py`;
- `scripts/make_toy_root.py`, which uses `src/mulewatch/toy_root.py`;
- `scripts/container_smoke.py`;
- `.github/workflows/ci.yml`;
- the tests in `tests/test_container.py`.

The service itself is in docs/service.md. Models evaluated on a public synthetic benchmark; not production-ready.

## Decision: no Docker Desktop on this laptop; the image is built and tested in CI

Docker Desktop was not installed. The Dockerfile is written here and built and tested by GitHub Actions on every push. Reasons, from the official pages (read 2026-12-21):

- **Licence.** Docker Desktop is free for "Small businesses (fewer than 250 employees AND less than $10 million in annual revenue)", personal use, education and non-commercial open source (docs.docker.com/subscription/desktop-license/). So the licence is not the obstacle.
- **What it would bring.**
  - Docker Desktop on Windows runs on WSL 2 by default and needs "8GB system RAM" and hardware virtualisation. Its listed Windows editions are Enterprise, Pro and Education. It says "Windows Home or Education editions only allow you to run Linux containers" (docs.docker.com/desktop/setup/install/windows-install/). This laptop runs Windows 11 Home.
  - WSL 2 is not set up here; it was not needed for the GNN (Day 11).
  - The installer and disk size are not stated on that page (not verified).
- **Memory.** The WSL 2 machine may take "50% of total memory on Windows" by default, plus swap of "25% of memory size" (learn.microsoft.com/en-us/windows/wsl/wsl-config). On this 16 GB laptop that is up to 8 GB while Docker runs.
- **GPU.** Docker's GPU page describes GPU access only when a container asks for it with `--gpus`. It does not say whether anything is reserved by default (docs.docker.com/desktop/features/gpu/). The service container never asks for a GPU.
- **CI is enough for Day 22.**
  - GitHub's standard runner for public repositories has 4 CPUs, 16 GB RAM and 14 GB disk (docs.github.com/en/actions/reference/runners/github-hosted-runners).
  - That page does not list Docker, so the container job prints `docker version` first, and its first run will show it.

If a container must later run on this laptop with the real files, Docker Desktop (or Docker Engine inside WSL 2) is a separate install that needs Zayyan's yes.

## What is in the image, and what is not

| Part | Exact version | Licence | Size | Why |
|---|---|---|---|---|
| Base image `python:3.12.16-slim-trixie`, pinned by digest `sha256:d3483490...` | Python 3.12.16, Debian 13 | Python: PSF; Debian packages: their own (mostly GPL, LGPL, MIT, BSD) | 43.3 MB compressed (Docker Hub, amd64) | Newest 3.12 slim image (updated 2026-12-19). 3.12.10, the patch on this laptop, was last rebuilt in May 2025, so it lacks later security fixes |
| `libgomp1` (apt) | Debian 13's | GPL-3 with the GCC runtime library exception | small (not measured) | LightGBM needs the OpenMP runtime |
| duckdb, numpy, pandas, python-dateutil, tzdata, lightgbm, scipy, narwhals | 2.0.1, 2.5.5, 3.1.2, 4.0.0, 2026.6, 4.7.0, 1.18.1, 2.31.0 | MIT, BSD-3-Clause (numpy: plus 0BSD, MIT, Zlib, CC0), BSD-3-Clause, BSD-3-Clause, Apache-2.0, MIT, BSD-3-Clause, MIT | about 92 MB of Linux wheels in all (PyPI; scipy 35.3, duckdb 24.9, numpy 15.7, pandas 12.0, lightgbm 3.5) | Reading the saved files and tree v2's reasons |
| The 14 Day 21 service packages plus idna 3.22, certifi 2026.11.20, typing-extensions 4.16.0 | as pinned | MIT, BSD-3-Clause, Apache-2.0 (Day 21 list); idna BSD-3-Clause, certifi MPL-2.0, typing-extensions PSF-2.0 | about 4 MB | The web layer |

- **Pins and hashes.** All 25 pins are the versions installed in the project's `.venv`, each with every sha256 that PyPI publishes for it. The image installs them with `--require-hashes --no-deps` and then runs `pip check`. A file that differs from PyPI's, or a missing dependency, stops the build.
- **Three missing packages, found on Day 22.** A clean environment holding only the Day 21 list failed `pip check`: idna, certifi and typing-extensions were missing. On Day 21 they were already in `.venv` from earlier installs (torch, kaggle), so the "14 packages" count missed them. A clean environment with all 25 passes `pip check`.
- **No PyTorch, no CUDA.** The service serves the saved scores and never loads torch, which a test checks. The NVIDIA licence question of Phase 3 therefore does not arise for this image. The plan's "CPU-only PyTorch" line is replaced.
- **No data, model, score, doc or notebook file.** `.dockerignore` is an allow-list: the build sees only `docker/requirements.txt`, `src/` and three scripts. The real files are gitignored (they hold account ids; the data licence applies). They are mounted read-only at `/mulewatch-root` at run time, never copied in.
- **Not run as root.** The service runs as the user `mulewatch` (uid 10001).
- **Loopback only.**
  - The service listens on 127.0.0.1 inside the container. There is no `EXPOSE`, and a published port (`-p`) cannot reach it. This is by design: the loopback rule is not relaxed for Docker.
  - On a Linux host, `docker run --network host` shares the host's network, so 127.0.0.1 is then the host's own loopback. That use is not tested here.
- **Image size.** Not measured yet: the CI job prints it.
- **No image is published.** The image is built in CI and thrown away. Publishing one would mean redistributing the Debian and Python packages inside it: read their licences first.

## CI

- **Test job.**
  - Python 3.11, the project's floors, and the `service` extra, so `tests/test_service.py` and `tests/test_container.py` run in CI.
  - A step fails if torch is installed. torch could only arrive through the `gnn` extra, which CI never installs, and a test fails if `ci.yml` mentions it. The torch tests skip themselves (`importorskip`).
  - Rehearsed on this laptop in a fresh Python 3.11 environment with only those packages: 556 passed, 49 skipped (the torch and real-data tests), no torch.
- **Container job** (after the test job passes):
  - builds the image and prints its size;
  - writes a toy folder with the image's own `make_toy_root.py`, using random numbers in the real layout, with every manifest marked `"toy": true`;
  - starts the service on it with a read-only mount;
  - runs `container_smoke.py` inside the container. The smoke check covers the toy flag, a validation day, the in-sample warning, three closed days refused, reasons that add up and no torch. It also reads the kernel's socket table, `/proc/net/tcp`, and fails unless the only listener is 127.0.0.1:8000;
  - then checks from outside that the container's address does not answer.
- **Rehearsed without Docker.** A clean Windows environment with exactly the 25 pins started the service on a toy folder, and the smoke check passed. The socket table is Linux-only, so that part runs only in CI.
- **Status.** The container job has not run yet. It runs on the first push after Day 22, and that push needs Zayyan's yes.
