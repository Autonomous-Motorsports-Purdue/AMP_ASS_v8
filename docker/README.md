# Dev container

Ubuntu 22.04 / ROS 2 Humble, in two flavours from one
[`Dockerfile`](Dockerfile):

| | `laptop` (default) | `jetson` |
| --- | --- | --- |
| Base | `ros:humble` (amd64 + arm64) | `l4t-jetpack:r36.4.0` |
| Builds on | any machine, minutes | the Jetson |
| onnxruntime | CPU | CUDA, from NVIDIA's index |
| ZED SDK / `pyzed` | no | yes |
| Hardware | none | serial, cameras, `/dev` |
| Runs | fake sensors, CSV replay, controllers, rviz2, tests | everything |

ROS 2 Humble itself **is** installed in both images, at `/opt/ros/humble` —
about 270 packages including `rclpy`, `cv_bridge`, `tf2_ros`, `rviz2` and
`colcon`. It comes from apt, which is why it never appears in
[`requirements.txt`](../requirements.txt); that file is only for pip packages.

What is not baked in is **your** package, `ros2_parts`. The repository root is
bind-mounted over `/amp_ws/src/ros2_parts`, so you edit on the host and
`colcon build` inside.

The target is an explicit flag rather than the detected CPU arch, because an
M-series Mac is also arm64 and is not a Jetson. BuildKit only builds the stages
the chosen target needs, so a laptop build never pulls the L4T image.

## Run

From the repository root, on any machine:

```bash
docker compose -f docker/docker-compose.yml up --build laptop
```

Open <http://localhost:6080> to use the laptop container's desktop. An xterm
terminal opens automatically; run `rqt_graph` there to view active ROS nodes.
The GUI does not start application launch files automatically; start your
normal ROS nodes or launch file inside the container for them to appear.
The VNC server is only reachable inside the container, and noVNC listens on
the host loopback address without a password. Do not change that listener to a
public interface.

On the kart:

```bash
docker compose -f docker/docker-compose.yml run --rm amp
```

Then, inside either:

```bash
colcon build --packages-select ros2_parts --symlink-install
. install/setup.bash
ros2 launch ros2_parts cte.launch.py path_csv:=/amp/gps_paths/<file>.csv
```

`--symlink-install` links the source instead of copying it, so editing a node
takes effect without another `colcon build`. You only need a plain build again
after adding an entry point to `setup.py`.

`build/`, `install/` and `log/` live in named volumes — **separate volumes per
target**, since amd64 and arm64 colcon artifacts must not mix. The repo root is
mounted at `/amp`, which is where `gps_paths/`, logs and ONNX models are.

`$AMP_TARGET` inside the container tells you which flavour you are in.

## Run ROS 2 commands

The noVNC desktop is optional. ROS 2 commands can be run either from an
interactive shell inside the running container or directly from the host with
`docker compose exec`. The examples below assume the `laptop` service is
already running:

```bash
docker compose -f docker/docker-compose.yml up -d --build laptop
```

### Open a shell inside the container

From the repository root on the host:

```bash
docker compose -f docker/docker-compose.yml exec laptop bash
```

Then initialize ROS and the built workspace inside the container:

```bash
source /opt/ros/humble/setup.bash
source /amp_ws/install/setup.bash
cd /amp_ws
```

ROS 2 commands now work normally in that shell:

```bash
ros2 node list
ros2 topic list
ros2 topic hz /lidar/points
ros2 launch ros2_parts lidar.launch.py
```

Use `Ctrl+C` to stop a foreground node and `exit` to leave the container
shell. Exiting the shell or closing noVNC does not stop the container. Source
files are under `/amp_ws/src/ros2_parts`; do not edit generated copies under
`/amp_ws/build` or the repository's top-level `build/` directory.

If this is the first run, or package metadata has changed, build the package
from the container shell:

```bash
cd /amp_ws
colcon build --packages-select ros2_parts --symlink-install
source install/setup.bash
```

### Run ROS 2 commands directly from the host

An interactive container shell is not required. Each host-side command can
source ROS and execute the requested operation in one call:

```bash
docker compose -f docker/docker-compose.yml exec -T laptop bash -lc '. /opt/ros/humble/setup.bash; . /amp_ws/install/setup.bash; ros2 node list'
docker compose -f docker/docker-compose.yml exec -T laptop bash -lc '. /opt/ros/humble/setup.bash; . /amp_ws/install/setup.bash; ros2 topic list'
docker compose -f docker/docker-compose.yml exec -T laptop bash -lc '. /opt/ros/humble/setup.bash; . /amp_ws/install/setup.bash; ros2 topic hz /lidar/points'
```

The same approach builds the workspace without opening the container shell:

```bash
docker compose -f docker/docker-compose.yml exec -T laptop bash -lc 'cd /amp_ws && colcon build --packages-select ros2_parts --symlink-install'
```

For a foreground launch that should stop when `Ctrl+C` is pressed, omit `-T`
and `-d`:

```bash
docker compose -f docker/docker-compose.yml exec laptop bash -lc '. /opt/ros/humble/setup.bash; . /amp_ws/install/setup.bash; ros2 launch ros2_parts lidar.launch.py'
```

To leave a node running in the background, add `-T -d` and redirect its output
to a file inside the container:

```bash
docker compose -f docker/docker-compose.yml exec -T -d laptop bash -lc '. /opt/ros/humble/setup.bash; . /amp_ws/install/setup.bash; exec ros2 launch ros2_parts lidar.launch.py >/tmp/lidar.log 2>&1'

docker compose -f docker/docker-compose.yml exec -T laptop cat /tmp/lidar.log
```

GUI programs can also be started from the host. They appear on the noVNC
desktop at <http://localhost:6080>:

```bash
docker compose -f docker/docker-compose.yml exec -T -d laptop bash -lc 'export DISPLAY=:1; . /opt/ros/humble/setup.bash; . /amp_ws/install/setup.bash; exec rviz2 -d /amp/config/lidar.rviz >/tmp/rviz.log 2>&1'
```

These commands work in PowerShell as written when run from the repository root.
From the repository root, change the Compose path to
`docker/docker-compose.yml`. On the kart, use the `amp` service in
place of `laptop` after starting that service.

## Does it work?

```bash
docker compose -f docker/docker-compose.yml run --rm laptop bash src/ros2_parts/docker/smoke_test.sh
docker compose -f docker/docker-compose.yml run --rm amp    bash src/ros2_parts/docker/smoke_test.sh
```

[`smoke_test.sh`](smoke_test.sh) checks the ROS environment, every Python
dependency, that numpy is still 1.x, GStreamer, onnxruntime's providers, the
colcon build, a live two-node ROS graph (`fake_gps` -> `gps_to_xy` ->
`/gps/pose`) and the unit tests. On the jetson target it additionally requires
the CUDA provider, `pyzed` and visible serial devices. It exits non-zero if
anything fails, so it works as a CI gate. `--no-build` skips the colcon steps.

For a Jetson bench test with no serial sensors connected, pass `--fake-only`.
It skips the serial device requirement and still checks the Python environment,
CUDA provider availability, and the fake GPS ROS graph.

The current unit suite contains 41 tests. One pre-existing assertion fails in
`normalize_quaternion`; the container and package build still complete
successfully.

## The source mount is read-write

The repository root is bind-mounted read-write, which is what makes this a dev
container: `colcon build --symlink-install` needs to link back into it. The
consequence is that anything deleting files under `/amp_ws/src/ros2_parts`
inside the container deletes them **on the host**, and Docker bind mounts do
not go through the Recycle Bin.

Commit before running containers against a tree you care about. To work from a
throwaway copy instead, point the mount somewhere else:

```yaml
    volumes:
      - ..:/amp_ws/src/ros2_parts:ro   # read-only; colcon then needs --no-symlink
```

## LiDAR on the laptop target

The Velodyne is the exception to the laptop target's USB hardware limitation:
it sends UDP over Ethernet. The laptop service uses host networking because
Docker's bridged UDP forwarding can drop the high-rate packet stream even when
`docker ps` shows `2368/udp` published. Configure the Velodyne destination IP
to the computer's wired Ethernet IPv4 address, then start the node inside the
container:

```bash
ros2 launch ros2_parts lidar.launch.py
ros2 topic hz /lidar/points
```

If the sensor uses a non-default data port, set the same port on both sides.
Launch with `port:=12345`, for example. Allow that inbound UDP port through the
host firewall. The node logs whether it sees no UDP packets or sees packets
that do not decode, which separates Docker/network problems from data-format
problems. Docker Desktop must have host networking enabled; on native Linux it
works without an extra Docker setting.

## What does not work on the laptop target

`zed_frame_publisher` (no SDK), and anything that opens a real serial port or
camera: `gps`, `imu`, `bno086`, `uart*`, `frame_publisher`. Ethernet LiDAR is
supported. Use `fake_gps`,
`fake_imu`, `gps_csv` and `image_publisher` instead. `onnx` and `segment_model`
run on CPU, so they are correct but slow.

## Three versions in the jetson path

Hardcoded in [`Dockerfile`](Dockerfile) — edit the line. A wrong one fails the
build, it does not fail quietly.

| What | Value | Check against |
| --- | --- | --- |
| Base image tag | `r36.4.0` | `cat /etc/nv_tegra_release` |
| ZED SDK / L4T | `4.2` / `l4t36.4` | <https://www.stereolabs.com/developers/release/4.2> |
| pip index | `jp6/cu126` | <https://pypi.jetson-ai-lab.io/jp6/> |

The container user is UID 1000, the Jetson's default. If `id -u` on the host
says otherwise, change the `useradd` line or `colcon build` cannot write into
the mounted workspace.

## Why onnxruntime is installed per target

`requirements.txt` asks for no onnxruntime at all, because the right package
differs per target. The PyPI aarch64 `onnxruntime-gpu` wheels are built against
the desktop CUDA stack and fall back to CPU on Tegra, so the laptop gets plain
CPU `onnxruntime` and the Jetson gets NVIDIA's build from
`pypi.jetson-ai-lab.io`, with an assert that `CUDAExecutionProvider` is present
so a wrong wheel is a failed build rather than a slow kart.

## GUI and noVNC (laptop)

The laptop image runs Xvfb, Openbox, VNC and noVNC inside the container.
`rqt` and `rqt_graph` are installed, and the display is set to `:1` for both
the desktop terminal and container processes. No host X server or host-side
X11 forwarding is needed.

Start with `docker compose -f docker/docker-compose.yml up --build laptop`,
open <http://localhost:6080>, then run `rqt_graph` in the desktop terminal.
noVNC is bound to `127.0.0.1`; VNC port 5901 is not exposed to the host. The
local noVNC connection has no password by default, so keep the loopback-only
listener. This setup does not configure VNC password
authentication or a `VNC_PASSWORD` option.

If port 6080 is already in use, choose another host port while keeping the
container port unchanged:

```bash
NOVNC_PORT=6081 docker compose -f docker/docker-compose.yml up --build laptop
```

In PowerShell, use `$env:NOVNC_PORT="6081"` before running the same Compose
command. Then open <http://localhost:6081>.

The Jetson `amp` service is unchanged and still requires a host X server for
GUI applications: Linux hosts can use its existing X11 socket mount. Windows
and macOS X11 forwarding is not configured for that hardware-focused service.

## Hardware access (jetson only)

`privileged`, `network_mode: host` and all of `/dev` are deliberate: the GPS,
IMU and VESC are USB serial adapters that get replugged and renamed, host
networking is what lets ROS 2 discovery reach the rest of the kart's network,
and `runtime: nvidia` is what provides CUDA and the ZED.
