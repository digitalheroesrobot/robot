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

### 3. Install exactly one CuPy distribution

Use the same Python interpreter as the ROS analysis processes. Inspect the
installed packages first:

```bash
/usr/bin/python3 -m pip list | grep -i cupy
```

If `cupy`, `cupy-cuda11x`, `cupy-cuda12x` or `cupy-cuda13x` coexist, remove
the conflicting installations before reinstalling. If the only installed
package is an already working `cupy-cuda11x`, keep it.

```bash
/usr/bin/python3 -m pip uninstall -y cupy cupy-cuda11x cupy-cuda12x cupy-cuda13x
```

Install the precompiled CUDA 11 wheel, keeping the existing NumPy version
unchanged. CuPy 13 is preferred for the existing ROS Humble Python stack:

```bash
/usr/bin/python3 -m pip install --only-binary=:all: \
  'cupy-cuda11x>=13,<14' \
  "numpy==$(/usr/bin/python3 -c 'import numpy; print(numpy.__version__)')"
```

Do not use `pip install cupy` (it attempts a source build) or `sudo pip`.
If pip reports an incompatible dependency, stop and check compatibility
instead of upgrading NumPy. If a Conda-managed CuPy is present, remove it
using Conda in that environment rather than overwriting it with pip.

### 4. Verify GPU operation

```bash
/usr/bin/python3 -m pip list | grep -i cupy
/usr/bin/python3 -c 'import cupy as cp; cp.show_config(); print(cp.arange(10)); print(cp.linalg.solve(cp.eye(2), cp.ones(2)))'
```

Expect a single `cupy-cuda11x` distribution, the NVIDIA GPU name, `[0 1 2 3
4 5 6 7 8 9]` and `[1. 1.]`, without missing-library or duplicate-package
warnings. If `libnvrtc.so.11.*` or other CUDA libraries cannot be found,
check the installed CUDA 11.x toolkit and runtime library paths.

### 5. Enable and benchmark GPU acceleration

Select **Robot Arm Settings → Computation backend → Automatic** (the default).
The application detects CUDA and falls back to CPU when unavailable. A
successful startup log resembles:

```text
[COMPUTE] requested=auto; active=GPU; NVIDIA GeForce RTX 4090 Laptop GPU; CUDA self-test passed
```

From the repository root:

```bash
/usr/bin/python3 reachability/benchmark_compute_backend.py --backend both --repeat 5
```

The benchmark measures CPU/GPU kernel timing and numerical agreement. Run
the existing validation and fake-hardware simulation before production use;
kernel benchmarks do not qualify physical robot motion. GPU acceleration
does not bypass collision, joint-limit or trajectory validation checks.

See [GPU acceleration details](reachability/GPU_ACCELERATION.md),
[NVIDIA CUDA 11.8 installation guide](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-installation-guide-linux/index.html),
and [CuPy 13 installation guide](https://docs.cupy.dev/en/v13.5.0/install.html).
