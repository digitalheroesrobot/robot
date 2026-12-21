# How to install xdotool
```
sudo apt update
sudo apt install xdotool
```
## ROS 2 network settings (no UI)

The painting application and Control Station use separate ROS 2 Domain IDs.
All robots and ROS nodes launched for an application inherit its domain.
Defaults are painting **25**, Control Station **26**. Assign unused, distinct
IDs on the deployment's network; the supported configuration range is 0–101.

From the workspace root:

```bash
python3 scripts/ros_network.py show
python3 scripts/ros_network.py set --painting 40 --control 41
python3 scripts/ros_network.py get painting
```

The settings are saved to the ignored local file
`.openarmx_ros_network.json`, not to Git or the shell profile. Stop both
applications and their ROS launches safely while idle before changing IDs;
restart them after saving. Setting the IDs does not stop ROS processes or
change running sessions. Normal application launch commands are unchanged.
The application-assigned ID takes precedence over the terminal's inherited
`ROS_DOMAIN_ID`; other ROS environment settings are preserved.

For ROS CLI commands and independently started robots, source ROS and the
workspace, then explicitly select the appropriate application's domain:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 scripts/ros_network.py exec painting -- ros2 node list
python3 scripts/ros_network.py exec control -- ros2 node list
python3 scripts/ros_network.py exec painting -- ros2 launch openarmx_bimanual_moveit_config robot2_sim.launch.py
# In a separate terminal, with ROS and workspace sourced:
python3 scripts/ros_network.py exec painting -- ros2 launch openarmx_bimanual_moveit_config robot3_sim.launch.py
```

Do not start duplicate robot launches in the same domain. The painting
application retains its existing Robot 1 automatic startup behavior.
Control Station's ROS/RViz cleanup is scoped to its own workspace-marked
processes in its assigned domain; unowned processes in that domain are
reported rather than terminated. Stop those manually if needed. ROS domains
separate ROS discovery, not physical hardware, CAN interfaces, or network
security. Never operate the same physical robot concurrently from both apps.

## Optional GPU acceleration (NVIDIA CUDA 11.x)

The painting program uses automatic CPU/GPU selection. CPU-only computers do
not need CUDA or CuPy. On an NVIDIA GPU workstation, use the following guide
for CUDA 11.2–11.8 (CUDA 11.8 is recommended for the RTX 4090). This guide
assumes Ubuntu 22.04 x86_64, ROS 2 Humble and an already working NVIDIA driver.
Perform installation while the painting application, simulation and physical
robot are safely idle. Do not change the existing ROS Python environment or
upgrade NumPy, SciPy, ROS 2 or MoveIt merely to install GPU support.

### 1. Check the environment

```bash
nvidia-smi
nvcc --version
/usr/bin/python3 --version
/usr/bin/python3 -c 'import numpy, scipy; print(numpy.__version__, scipy.__version__)'
```

The CUDA version displayed by `nvidia-smi` is the driver's supported CUDA
version, not necessarily the installed toolkit. Use `nvcc --version` and
the CuPy configuration check below to verify the actual toolkit/runtime.

### 2. Install CUDA Toolkit 11.8 if needed

Skip this section if the compatible CUDA 11.x toolkit and libraries are
already installed and working. For Ubuntu 22.04 x86_64, if the official
NVIDIA CUDA APT repository is not yet configured:

```bash
cd /tmp
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
```

Preview the toolkit-only installation:

```bash
apt -s install cuda-toolkit-11-8
```

Review the proposed changes; stop if important packages or the existing
NVIDIA driver would be removed or replaced. If the preview is acceptable:

```bash
sudo apt install cuda-toolkit-11-8
```

Use the toolkit-only package, not `cuda`, `cuda-11-8` or `cuda-drivers`,
which can also install driver packages. For other OS versions or an existing
non-APT CUDA installation, follow NVIDIA's matching installation guide.

If the toolkit installed under `/usr/local/cuda-11.8` is not automatically
discovered, set the following in the terminal used to run the application
and benchmark (adjust the path for a different installation):

```bash
export CUDA_PATH=/usr/local/cuda-11.8
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvcc --version
```

### 3. Install CuPy in both Python environments

The painting application starts with `openarmx-painting-robot/venv/bin/python`
(see `run.sh`). Some ROS/workspace analysis subprocesses use
`/usr/bin/python3` instead. Installing CuPy with system pip alone does not
install it in the application's virtual environment. Install the same CUDA 11
wheel in both environments on GPU-equipped computers. Skip this entire
section on CPU-only computers.

Use the repository root, and confirm the application virtual environment
already exists (follow the normal application setup first if it does not):

```bash
cd ~/openarmx_ws
test -x openarmx-painting-robot/venv/bin/python
/usr/bin/python3 --version
openarmx-painting-robot/venv/bin/python --version
```

#### A. System Python (ROS/workspace analysis)

Inspect existing packages:

```bash
/usr/bin/python3 -m pip list | grep -i cupy
```

If a conflicting CuPy distribution is installed, remove it before installing
the correct wheel. If the only package is already a working
`cupy-cuda11x==13.6.0`, skip the reinstall.

```bash
/usr/bin/python3 -m pip uninstall -y cupy cupy-cuda11x cupy-cuda12x cupy-cuda13x
/usr/bin/python3 -m pip install --user --only-binary=:all: \
  'cupy-cuda11x==13.6.0' \
  "numpy==$(/usr/bin/python3 -c 'import numpy; print(numpy.__version__)')"
```

#### B. Painting application virtual environment

From the same repository root, inspect the virtual environment separately:

```bash
openarmx-painting-robot/venv/bin/python -m pip list | grep -i cupy
```

If a conflicting CuPy distribution is installed, remove it and install
the CUDA 11 wheel. Skip reinstalling if the correct version already works.
Do not pass `--user` inside the application virtual environment.

```bash
openarmx-painting-robot/venv/bin/python -m pip uninstall -y cupy cupy-cuda11x cupy-cuda12x cupy-cuda13x
openarmx-painting-robot/venv/bin/python -m pip install --only-binary=:all: \
  'cupy-cuda11x==13.6.0' \
  "numpy==$(openarmx-painting-robot/venv/bin/python -c 'import numpy; print(numpy.__version__)')"
```

CuPy 13.6.0 supports CUDA Toolkit 11.2–11.8 (including 11.5) and Python
3.10. Do not use `pip install cupy` for this setup: it attempts a source
build, and CuPy 14 requires CUDA 12 or newer. Do not use `sudo pip`.
Only one CuPy distribution may be visible to each interpreter. If pip
reports incompatible dependencies, stop rather than upgrading the existing
NumPy/SciPy or ROS stack. If CuPy was installed by Conda or the OS package
manager, use that manager to resolve conflicts; do not overwrite its files
with pip.

### 4. Verify GPU operation in both environments

Run these checks from the repository root:

```bash
/usr/bin/python3 -m pip list | grep -i cupy
/usr/bin/python3 -c 'import cupy as cp; cp.show_config(); print(cp.arange(10)); print(cp.linalg.solve(cp.eye(2), cp.ones(2)))'

openarmx-painting-robot/venv/bin/python -m pip list | grep -i cupy
openarmx-painting-robot/venv/bin/python -c 'import cupy as cp; cp.show_config(); print(cp.arange(10)); print(cp.linalg.solve(cp.eye(2), cp.ones(2)))'
```

Each interpreter should show exactly one `cupy-cuda11x` distribution,
the NVIDIA GPU name, `[0 1 2 3 4 5 6 7 8 9]` and `[1. 1.]`, without
missing-library or duplicate-package warnings. A successful system Python
test does not establish that the virtual environment works.

If the application logs `ModuleNotFoundError: No module named 'cupy'`,
check the application's virtual environment first (section 3B).
If `libnvrtc.so.11.*` or other CUDA libraries cannot be found, check the
installed CUDA 11.x toolkit and runtime library paths (section 2).

### 5. Enable and benchmark GPU acceleration

Select **Robot Arm Settings → Computation backend → Automatic** (the default).
The application detects CUDA and falls back to CPU when unavailable.
Restart it after installing CuPy:

```bash
cd ~/openarmx_ws/openarmx-painting-robot
bash run.sh
```

A successful startup log resembles:

```text
[COMPUTE] requested=auto; active=GPU; NVIDIA GeForce RTX 4090 Laptop GPU; CUDA self-test passed
```

Benchmark both Python environments from the repository root:

```bash
cd ~/openarmx_ws
/usr/bin/python3 reachability/benchmark_compute_backend.py --backend both --repeat 5
openarmx-painting-robot/venv/bin/python reachability/benchmark_compute_backend.py --backend both --repeat 5
```

The benchmark measures CPU/GPU kernel timing and numerical agreement. Run
the existing validation and fake-hardware simulation before production use;
kernel benchmarks do not qualify physical robot motion. GPU acceleration
does not bypass collision, joint-limit or trajectory validation checks.

See [GPU acceleration details](reachability/GPU_ACCELERATION.md),
[NVIDIA CUDA 11.8 installation guide](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/index.html),
and [CuPy 13 installation guide](https://docs.cupy.dev/en/v13.6.0/install.html).

## Optional cuRobo V2 GPU acceleration for AT3 (Python 3.10)

For Robot 1 Analyse Trajectory 3, cuRobo v0.9.0 is optional. It uses a
**separate Python 3.10 environment with CUDA 12.8/PyTorch**, not the existing
CUDA 11.x CuPy installation. Keep ROS 2 Humble, the painting application's
virtual environment, and their existing dependencies unchanged. CPU-only
computers can skip all these steps.

### 1. Check the driver and install uv

With the robot and application safely idle, check that the NVIDIA driver
meets the [cuRobo installation requirements](https://nvlabs.github.io/curobo/latest/getting-started/installation.html)
(driver 580.65.06 or newer) and supports the CUDA 12.8 runtime.

```bash
nvidia-smi
/usr/bin/python3 --version
python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

### 2. Clone the pinned cuRobo release

Run the clone before attempting to install. If the directory already exists,
skip the clone and verify it is the v0.9.0 checkout; do not overwrite local
changes or use an unpinned version.

```bash
cd ~
git clone --branch v0.9.0 --depth 1 \
  https://github.com/NVlabs/curobo.git curobo-v0.9.0
git -C "$HOME/curobo-v0.9.0" describe --tags --exact-match
```

### 3. Install into a dedicated Python 3.10 environment

```bash
cd ~/curobo-v0.9.0 && \
UV_PROJECT_ENVIRONMENT="$HOME/openarmx_ws/.venv-curobo" \
  uv sync --python 3.10 --extra cu12-torch
```

The `&&` prevents installation from running in the wrong directory if
`cd` fails. If `uv` reports no `pyproject.toml`, complete the clone step
first; do not run `uv init` in the robot workspace.

### 4. Verify the isolated environment

```bash
cd ~/openarmx_ws
.venv-curobo/bin/python --version
.venv-curobo/bin/python -c 'import curobo, torch; print(curobo.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

Expect Python 3.10.x, cuRobo 0.9.0, `True`, and your NVIDIA GPU name.
Stop and resolve any import or CUDA error before proceeding.

### 5. Benchmark CPU and GPU

```bash
cd ~/openarmx_ws
OPENARMX_COMPUTE_BACKEND=auto OPENBLAS_NUM_THREADS=1 python3 \
  reachability/benchmark_at3_curobo.py \
  --backend both --repeat 5 --candidates 101
```

Restart the painting program with the computation backend set to Automatic
or NVIDIA GPU. AT3 discovers `.venv-curobo/bin/python` automatically. If
the benchmark reports `CUDA environment is not configured or CPU forced`,
verify the interpreter exists and that `OPENARMX_CUROBO` is not set to
`0`. For a nonstandard installation, set `OPENARMX_CUROBO_PYTHON` to the
absolute path of the dedicated interpreter.

The synthetic benchmark measures numerical ranking only, not full AT3
performance or motion feasibility. Validate the same route in Robot 1
fake-hardware simulation before considering production use. AT2, the real
robot controller and all existing validation checks remain unchanged.

See [AT3 cuRoboV2-Fast technical details](reachability/GPU_ACCELERATION.md#at3-curobov2-fast-robot-1-only).
