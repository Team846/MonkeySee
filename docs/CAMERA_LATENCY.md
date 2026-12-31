# Camera Latency Breakdown & Hardware Upgrade Guide

Measured live on **Orange Pi 5 (`funkyvision4`, `10.8.46.204`)** with all 3 Arducam `1280×800 @ 120 FPS` MJPG USB 2.0 cameras (`ATCam1`, `ATCam2`, `ATCam4`) running concurrently via `libnative_vision.so` (`sh16 t=2`, `async_vpu=0`, locked clocks `1800/2400/2400 MHz`, `dmc=2112 MHz`, `0` V4L2 drops).

---

## 1. End-to-End Per-Camera Latency Breakdown (`2026-12-04`)

### Active Production Mode: `max_fps = 70.0` (Zero-Staleness Fractional Pacer)

| Stage | **ATCam1** (`Bus 07`) | **ATCam2** (`Bus 02`) | **ATCam4** (`Bus 01`) | Share of Total |
|---|---|---|---|---|
| **1. Sensor exposure midpoint (`exp / 2`)** | `1.00 ms` (`exp=2.0 ms`, `gain=18`) | `1.00 ms` (`exp=2.0 ms`, `gain=26`) | `0.80 ms` (`exp=1.6 ms`, `gain=36`) | **~6.5%** |
| **2. Camera → Pi USB 2.0 (`dqbuf_age`, SOF→EOF)** | **`8.22 ms`** p50 (`8.36` p95) | **`8.23 ms`** p50 (`8.58` p95) | **`8.23 ms`** p50 (`8.37` p95) | **~55.5% (Dominant)** |
| **3. RK3588 MPP HW MJPG decode** | `1.79 ms` p50 (`2.10` p95) | `1.53 ms` p50 (`2.28` p95) | `1.73 ms` p50 (`2.13` p95) | **~11.5%** |
| **4. NAPA `sh16 t=2` full-frame detect** | `3.59 ms` p50 (`3.81` p95) | `3.49 ms` p50 (`5.77` p95) | `3.66 ms` p50 (`3.88` p95) | **~24.2%** |
| **5. C 2D Newton pose solve** | `0.0001 ms` (`0` tags) | `0.0017 ms` (`2` tags) | `0.0023 ms` (`2` tags) | **< 0.02%** |
| **6. Pi → roboRIO UDP `0x8462` (`rtt / 2`)** | `0.22 ms` (`rtt=0.44 ms`) | `0.22 ms` (`rtt=0.44 ms`) | `0.22 ms` (`rtt=0.44 ms`) | **~1.5%** |
| **Measured SOF → Done (on Pi)** | **`13.63 ms`** p50 (**`14.06 ms`** p95) | **`13.64 ms`** p50 (**`15.53 ms`** p95) | **`13.72 ms`** p50 (**`14.11 ms`** p95) | — |
| **Estimated Photon-Midpoint → roboRIO** | **`~14.85 ms`** p50 | **`~14.86 ms`** p50 | **`~14.74 ms`** p50 | **100%** |
| **Measured FPS / Drops / JPEG / USB BW** | `70.27 FPS` / `0` / `94.1 KB` / `11.10 MB/s` | `69.99 FPS` / `0` / `85.7 KB` / `10.11 MB/s` | `69.99 FPS` / `0` / `84.9 KB` / `10.01 MB/s` | — |

### Comparison: Uncapped `120 FPS` (`max_fps = 0`)

| Camera | FPS | `dqbuf_age` (p50 / p95) | MPP Decode (p50 / p95) | NAPA Detect (p50 / p95) | Total SOF → Done (p50 / p95) |
|---|---|---|---|---|---|
| **ATCam1** | `120.92` | `8.27 / 8.49 ms` | `1.63 / 2.49 ms` | `3.77 / 5.37 ms` | `13.67 / 15.06 ms` |
| **ATCam2** | `120.64` | `8.32 / 8.90 ms` | `2.12 / 2.78 ms` | `3.54 / 5.51 ms` | `13.93 / 16.61 ms` |
| **ATCam4** | `120.64` | `8.27 / 8.43 ms` | `2.55 / 2.74 ms` | `3.66 / 3.77 ms` | `13.75 / 14.82 ms` |

> [!NOTE]
> `70 FPS` cuts **p95** latency by **`0.7–1.1 ms`** across all 3 cameras (removing concurrent MPP VPU & A76 contention), cuts CPU from **`230% → 137%`**, and drops SoC temperature by **`~11 °C`** (`61 °C → 50 °C`), while keeping `0` V4L2 drops and staying safely above `60 FPS`.

---

## 2. Where Each Millisecond Goes (How We Measure Camera → Pi Time)

- **Exposure (`1.6–2.0 ms`, midpoint `0.8–1.0 ms`):** Read from `V4L2_CID_EXPOSURE_ABSOLUTE` (`100 µs` units). Global shutter integrates all pixels simultaneously; the effective optical timestamp is the midpoint of exposure.
- **Camera → Pi Transfer (`dqbuf_age = 8.22–8.32 ms`):** Linux `uvcvideo` stamps `v4l2_buffer.timestamp` (`V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC`) when the **first USB packet (SOF)** of a frame reaches the host controller. Measuring `t_dqbuf - v4l2_buffer.timestamp` directly captures the sensor readout + UVC USB 2.0 transfer duration.
- **Why `dqbuf_age` is `8.23 ms`:** Each camera streams `85–94 KB` MJPG frames at `120.8 FPS` = **`10.0–11.1 MB/s`** on its own dedicated `480 Mbps` USB 2.0 root hub (`Bus 07`, `Bus 02`, `Bus 01`), using only **`~25–28%`** of usable USB 2.0 bandwidth (`~40 MB/s`). The `8.23 ms` floor is **not USB 2.0 bandwidth saturation** — it is the camera's `1 / 120.8 Hz = 8.28 ms` sensor readout + paced UVC streaming period.

---

## 3. Hardware Decision Guide: USB3 vs. Downsampling vs. Current Setup

| Option | Expected Latency Impact | Trade-Offs & Verdict |
|---|---|---|
| **USB 3.0 camera (same 120 FPS MJPG)** | **`~0 ms` gain** (still `~8.2 ms` sensor period) | **Do not buy** unless the camera supports faster sensor readout (`>= 200 FPS`) or uncompressed Y800/GRAY8. |
| **USB 3.0 camera (uncompressed `Y800/GRAY8` @ 120+ FPS, or 200–240 FPS burst)** | **`-1.7 ms`** (eliminates MPP MJPG decode) + up to **`-4.1 ms`** if sensor reads out at `240 FPS` (`~9–10 ms` total) | **Best hardware upgrade path** if sub-10 ms latency or 2 MP resolution is required. Also removes JPEG compression noise on far tags. |
| **Downsampling near the camera (`640×400` or 2×2 binning)** | **`~0 ms` on USB** unless sensor runs at `>= 200 FPS`; `-1.5 ms` on NAPA | **Not recommended for AprilTags:** halves tag pixel width, causing far-range `16 px` tags to drop below detection threshold. |
| **Current `1280×800 @ 120 FPS` + `libnative_vision.so` + UDP `0x8462`** | **`~14.8 ms` photon-to-roboRIO**, **`< 0.3 ms`** timestamp error via `TimeSync` (`0.44 ms` RTT) | **Optimal for current hardware.** With `TimeSync` + odometry history interpolation on the roboRIO EKF, `14.8 ms` is accurately latency-compensated without sacrificing tag range or spending on new cameras. |
