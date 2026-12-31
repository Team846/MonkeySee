from camera.camerareader import CameraReader
import cv2
import time
import inspect
import localization.detection
import localization.apriltag_solution
import localization.undistort
import pipeline.ntables
from time import monotonic_ns
from typing import List, Dict, Optional, Set, Tuple
import platform
import json
import os
import struct
from datetime import datetime
import threading
from threading import Event, Thread, Lock
from util.config import Config
from util.logger import Logger

try:
    from localization.native_pipeline import NativeVisionWorker, load_native_vision_lib
except ImportError:
    NativeVisionWorker = None
    load_native_vision_lib = None

_AprilTagDetection = localization.apriltag_solution.Detection
_IS_LINUX = platform.system() == "Linux"
VIDEO_DOWN_S = 2.0
STARTUP_GRACE_S = 20.0
TAG_HOLD_S = 1.0

logger = Logger("VisionManager")

if hasattr(cv2, "setNumThreads"):
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass

CAPTURES_DIR = "captures"


def _detect_big_little_cpus() -> Tuple[Optional[Set[int]], Optional[Set[int]]]:
    """Detect heterogeneous big/little CPU sets on Linux (e.g., RK3588 A76 vs A55)."""
    if platform.system() != "Linux" or not hasattr(os, "sched_getaffinity"):
        return None, None
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except OSError:
        return None, None
    if len(allowed) < 2:
        return None, None

    scores: Dict[int, int] = {}
    for cpu in allowed:
        val = None
        for rel in ("cpu_capacity", "cpufreq/cpuinfo_max_freq", "cpufreq/scaling_max_freq"):
            path = f"/sys/devices/system/cpu/cpu{cpu}/{rel}"
            try:
                with open(path, "r") as f:
                    val = int(f.read().strip())
                break
            except (OSError, ValueError):
                continue
        if val is None:
            return None, None
        scores[cpu] = val

    min_score = min(scores.values())
    max_score = max(scores.values())
    if max_score <= min_score:
        return None, None

    big = {cpu for cpu, score in scores.items() if score > min_score}
    little = {cpu for cpu, score in scores.items() if score == min_score}
    return (big or None), (little or None)


_BIG_CPUS, _LITTLE_CPUS = _detect_big_little_cpus()


def _pin_current_thread(cpus: Optional[Set[int]]) -> bool:
    if not cpus or platform.system() != "Linux" or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, cpus)
        return True
    except OSError:
        return False


def pin_current_thread_big_cores() -> bool:
    """Pin calling Linux thread to high-performance cores (no-op elsewhere)."""
    return _pin_current_thread(_BIG_CPUS)


def pin_current_thread_little_cores() -> bool:
    """Pin calling Linux thread to efficiency cores (no-op elsewhere)."""
    return _pin_current_thread(_LITTLE_CPUS)


def _set_current_thread_nice(nice: int) -> bool:
    """Set Linux scheduling priority for the calling kernel thread (no-op elsewhere)."""
    if platform.system() != "Linux" or not hasattr(os, "setpriority"):
        return False
    tid = threading.get_native_id() if hasattr(threading, "get_native_id") else 0
    if tid <= 0:
        return False
    try:
        os.setpriority(os.PRIO_PROCESS, tid, int(nice))
        return True
    except OSError:
        return False


def _pipeline_detector_threads(cam_pipeline: "CameraPipeline") -> int:
    det_obj = getattr(getattr(cam_pipeline, "_apriltag", None), "__self__", None)
    if det_obj is not None:
        return int(getattr(det_obj, "threads", 1))
    return int(getattr(cam_pipeline, "_detector_threads", 1))


def _assign_pipeline_affinities(pipelines: Dict[int, "CameraPipeline"]) -> Dict[int, Optional[Set[int]]]:
    if not _BIG_CPUS:
        return {cid: None for cid in pipelines}
    big_list = sorted(_BIG_CPUS)
    active = [p for p in pipelines.values() if p.enabled]
    if 1 < len(active) <= len(big_list) and all(_pipeline_detector_threads(p) <= 1 for p in active):
        affinities: Dict[int, Optional[Set[int]]] = {cid: _BIG_CPUS for cid in pipelines}
        for idx, cam_pipeline in enumerate(active):
            affinities[cam_pipeline.camera_id] = {big_list[idx]}
        return affinities
    return {cid: _BIG_CPUS for cid in pipelines}


def _supports_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _open_writer(path: str, size, is_color: bool, raw: bool):
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    if raw:
        writer = cv2.VideoWriter(path, cv2.CAP_FFMPEG, fourcc, 30.0, size, [cv2.VIDEOWRITER_PROP_RAW_VIDEO, 1])
        if writer.isOpened():
            return writer, True
    return cv2.VideoWriter(path, fourcc, 30.0, size, isColor=is_color), False


def _set_avi_fps(path: str, fps: float) -> None:
    with open(path, "r+b") as f:
        head = f.read(8192)
        avih, strh = head.find(b"avih"), head.find(b"strh")
        if avih < 0 or strh < 0:
            return
        f.seek(avih + 8)
        f.write(struct.pack("<I", round(1e6 / fps)))
        f.seek(strh + 28)
        f.write(struct.pack("<II", 1000, round(fps * 1000)))


class CameraPipeline:
    def __init__(self, camera_config: dict):
        self.camera_id = camera_config["id"]
        self.camera_name = camera_config["name"]
        self.device_id = camera_config["device_id"]
        self.pipeline_type = camera_config["pipeline"]
        self.enabled = camera_config["enabled"]

        use_high_res = self.pipeline_type == "apriltag"

        self.frame_count = 0
        self._rate_count = 0
        self.start_time = time.monotonic()
        self.fps_log_time = self.start_time
        self.fps_log_count = 0
        self.framerate = 0.0
        self.backend_fps = 0.0
        self.processing_latency = 0.0
        self.capture_latency = 0.0
        self._last_processed_at = 0.0
        self._created_at = self.start_time
        self._last_video_at = 0.0
        self._tag_seen: Dict[int, tuple] = {}
        self._napa_changed = False
        self._dropouts = 0
        self._last_outage_s = 0.0
        self._recovered_at: Optional[float] = None
        self.frame: cv2.typing.MatLike = None
        self._tags = None
        self._frame_seq = 0
        self._overlay_seq = -1
        self._overlay = None
        self._preview_lock = Lock()
        self._preview_seq = -1
        self._preview_frame = None
        self._preview_cache: Dict[Tuple[int, int], bytes] = {}
        self.detections: List = []
        self.frame_num = 0
        self.lock = Lock()
        self.running = True
        self._enabled_event = Event()
        if self.enabled:
            self._enabled_event.set()

        self.focus_mode = False
        self.focus_score = 0.0
        self._optical_health: Optional[Dict] = None
        self._health_lock = Lock()
        self._last_health_pub_at = 0.0
        self._last_published_health_sig = None

        cal_saved = localization.undistort.load_calibration(self.camera_id)
        if isinstance(cal_saved, dict):
            saved_diag = cal_saved.get("meta", {}).get("diagnostics")
            if isinstance(saved_diag, dict):
                self._optical_health = dict(saved_diag)

        self._writer: Optional[cv2.VideoWriter] = None
        self._recording_path: Optional[str] = None
        self._recording_pending = False
        self._last_capture_message = ""
        self._process_frame = None
        self._replay_jpegs = camera_config.get("_replay_jpegs")
        self._native_worker = None
        # Sync (async_vpu=0) keeps MPP out_memcpy warm in A76 L2 (-33% CPU, -4.6 C, -1..2 ms on live 120 FPS);
        # opt-in via napa_async_vpu=True for unpaced/2 MP throughput-bound workloads.
        self._native_async_vpu = bool(camera_config.get("napa_async_vpu", False))
        self._native_cal_gen = -1
        self._native_pose_sig = None
        self._native_valid_sig = None
        self._native_max_fps_applied = None
        self._native_pose_enabled = False
        self._native_reopen_at = 0.0
        self._next_py_grab_m = 0.0
        self._pipeline_core_affinity: Optional[Set[int]] = None

        prev_cpus = None
        if _BIG_CPUS and platform.system() == "Linux" and hasattr(os, "sched_getaffinity"):
            try:
                prev_cpus = os.sched_getaffinity(0)
                os.sched_setaffinity(0, _BIG_CPUS)
            except OSError:
                prev_cpus = None
        try:
            settings_category = f"Camera{self.camera_id}"
            self._max_fps_cfg = Config(settings_category, "max_fps", 2, "70.0")
            if platform.system() == "Windows" or platform.system() == "Darwin":
                self.cam = CameraReader(self.device_id if self.camera_id == 0 else self.camera_id - 1, use_high_res, settings_category)
            else:
                self.cam = CameraReader(self.device_id, use_high_res, settings_category)

            self._frame_resolution: Tuple[int, int] = self.cam.get_resolution()
            self._cam_accepts_want_jpeg = _supports_kwarg(self.cam.get_frame, "want_jpeg")

            if self.pipeline_type == "apriltag":
                apriltag_section = camera_config.get("apriltag_config", f"AprilTag{self.camera_id}")
                self._apriltag_section = apriltag_section
                localization.apriltag_solution.SET_CAM(self.camera_id, apriltag_section)
                resolver = getattr(localization.detection, "_resolve_napa_settings", None)
                self._detector_threads = int(resolver(apriltag_section).get("threads", 2)) if callable(resolver) else 2
                self._apriltag = None
                self._apriltag_accepts_cam_id = False
                self._apriltag_initialized = False
                self.ntables = pipeline.ntables.AprilTagNTables(self.camera_id)
            else:
                from localization import gamepiece_solution
                from localization import visiony
                gamepiece_solution.SET_CAM(self.camera_id)
                self.ntables = pipeline.ntables.GamePieceNTables(self.camera_id)
                self._visiony = visiony
                self._gamepiece_solution = gamepiece_solution
                self._apriltag_section = None
                self._detector_threads = 1
                self._apriltag = None
                self._apriltag_accepts_cam_id = False
                self._apriltag_initialized = True
        finally:
            if prev_cpus is not None:
                try:
                    os.sched_setaffinity(0, prev_cpus)
                except OSError:
                    pass

    def _can_use_native_worker(self) -> bool:
        if (
            self.pipeline_type != "apriltag"
            or not _IS_LINUX
            or NativeVisionWorker is None
            or load_native_vision_lib is None
        ):
            return False
        if not self._replay_jpegs and not os.path.exists("/dev/mpp_service"):
            return False
        sec_cfg = localization.detection.ConfigCategory(self._apriltag_section)
        min_px = sec_cfg.getIntConfig("napa_min_tag_px", 0).valueInt()
        if min_px <= 0:
            return False
        return load_native_vision_lib() is not None

    def _sync_native_state(self, worker) -> None:
        w, h = worker.width, worker.height
        cal_gen = localization.undistort._cal_generation
        if cal_gen != self._native_cal_gen:
            cal = localization.undistort.get_calibration_silent(self.camera_id, w, h)
            self._native_pose_enabled = worker.update_lens(cal)
            self._native_cal_gen = cal_gen

        params = localization.apriltag_solution.CAM_PARAMS.get(self.camera_id)
        if params is not None and (self._native_pose_sig is None or (self.frame_count & 31) == 0):
            sig = (
                params["CAM_MOUNT_H_deg"].valueFloat(),
                params["CAM_MOUNT_V_deg"].valueFloat(),
                params["CAM_MOUNT_ROLL_deg"].valueFloat(),
                params["TAG_H_in"].valueFloat(),
            )
            if sig != self._native_pose_sig:
                worker.update_pose_cfg(*sig)
                self._native_pose_sig = sig

        vids = localization.apriltag_solution.valid_tag_ids
        if vids is not self._native_valid_sig:
            worker.set_valid_ids(vids)
            self._native_valid_sig = vids

        if self._native_max_fps_applied is None or (self.frame_count & 31) == 0:
            cap_fps = 0.0 if self._replay_jpegs else max(0.0, float(self._max_fps_cfg.valueFloat()))
            if cap_fps != self._native_max_fps_applied:
                worker.set_max_fps(cap_fps)
                self._native_max_fps_applied = cap_fps

    def _open_native_worker(self) -> bool:
        if self._native_worker is not None:
            return True
        now_m = time.monotonic()
        if now_m < self._native_reopen_at:
            return False
        cfg = localization.detection._resolve_napa_settings(self._apriltag_section)
        if cfg["min_tag_px"] <= 0:
            return False
        w, h = self.cam.get_resolution()
        big_cpus = self._pipeline_core_affinity or _BIG_CPUS
        worker = NativeVisionWorker(
            dev_path=None if self._replay_jpegs else self.cam.camera_path,
            width=w,
            height=h,
            fps=120,
            buffersize=getattr(self.cam, "_buffersize", 2),
            napa_cfg=cfg,
            big_cpus=big_cpus,
            little_cpus=_LITTLE_CPUS,
            nice_level=-10,
            async_vpu=bool(cfg.get("async_vpu", self._native_async_vpu)),
            replay_jpegs=self._replay_jpegs,
        )
        if not worker.available:
            worker.close()
            self._native_reopen_at = now_m + 0.5
            self.cam.fail_count += 1
            if self.cam.fail_count % 20 == 1:
                logger.Warn(f"Camera {self.camera_id}: native worker failed to open, retrying")
            return False

        self._native_cal_gen = -1
        self._native_pose_sig = None
        self._native_valid_sig = None
        self._native_max_fps_applied = None
        self._sync_native_state(worker)
        if not worker.start():
            worker.close()
            self._native_reopen_at = now_m + 0.5
            self.cam.fail_count += 1
            return False

        with self.cam._lock:
            self.cam._v4l2_mpp = worker
            self.cam._locked_by_native = True
            self.cam._opened = True
            self.cam._is_open_flag = True
            self.cam.fail_count = 0
            self.cam._apply_exposure_locked()
        self._frame_resolution = (worker.width, worker.height)
        self._native_worker = worker
        self._apriltag_initialized = True
        logger.Log(
            f"Camera {self.camera_id}: Native C pipeline active ({worker.width}x{worker.height}, "
            f"t={cfg['threads']}, sh={cfg['shadow_min_tag_px']}, async_vpu={int(self._native_async_vpu)})"
        )
        return True

    def _close_native_worker(self) -> None:
        worker = self._native_worker
        self._native_worker = None
        if worker is not None:
            with self.cam._lock:
                if getattr(self.cam, "_v4l2_mpp", None) is worker:
                    self.cam._v4l2_mpp = None
                    self.cam._is_open_flag = False
            worker.close()

    def _ensure_apriltag_ready(self) -> None:
        if self._apriltag_initialized or self.pipeline_type != "apriltag":
            return
        if self._can_use_native_worker():
            self._apriltag_initialized = True
            return
        with self.lock:
            if self._apriltag_initialized or self.pipeline_type != "apriltag":
                return
            if _supports_kwarg(localization.detection.MAKE_APRILTAG_DETECTOR, "camera_id"):
                self._apriltag = localization.detection.MAKE_APRILTAG_DETECTOR(
                    self._apriltag_section, camera_id=self.camera_id
                )
            else:
                self._apriltag = localization.detection.MAKE_APRILTAG_DETECTOR(self._apriltag_section)
            self._apriltag_accepts_cam_id = (
                self._apriltag is not None and _supports_kwarg(self._apriltag, "camera_id")
            )
            self._apriltag_initialized = True

    def _publish_processed_frame(
        self,
        cam_frame,
        display_frame,
        frame_res: Tuple[int, int],
        jpeg,
        tags,
        detections: List,
        gain_frame,
        gain_corners,
        read_ns: int,
        capture_ns: int,
    ) -> None:
        done_ns = monotonic_ns()
        processing_latency = (done_ns - read_ns) / 1e9
        capture_latency = (done_ns - capture_ns) / 1e9

        if self.pipeline_type == "apriltag":
            self.ntables.updateFrameNum(self.frame_num)
        self.ntables.execute(detections, processing_latency, capture_ns)
        self.cam.update_auto_gain(gain_frame, gain_corners)
        self._maybe_publish_health()

        now_m = time.monotonic()
        self._note_video(now_m)
        with self.lock:
            if self._recording_pending and self._writer is None:
                self._start_writer_locked(cam_frame, jpeg is not None)
            if self._writer is not None:
                data = jpeg if self._writer_raw else cam_frame
                if data is not None:
                    self._writer.write(data)
                    self._record_frames += 1
            self.frame = display_frame
            self._tags = tags
            self._frame_seq += 1
            self._frame_resolution = frame_res
            self.detections = detections
            if self.pipeline_type == "apriltag":
                self._tag_seen.update((int(d.getTag()), (d, now_m)) for d in detections)
            self.processing_latency = processing_latency
            self.capture_latency = capture_latency
            self._last_processed_at = now_m

        self.frame_count += 1
        self._rate_count += 1
        self.fps_log_count += 1

        rate_elapsed = now_m - self.start_time
        if self._rate_count >= 30 or (self._rate_count >= 5 and rate_elapsed >= 0.5):
            if rate_elapsed > 0:
                self.framerate = self._rate_count / rate_elapsed
            self.start_time = now_m
            self._rate_count = 0

        log_elapsed = now_m - self.fps_log_time
        if self.fps_log_count >= 100 or (self.fps_log_count >= 10 and log_elapsed >= 2.0):
            if log_elapsed > 0:
                self.backend_fps = self.fps_log_count / log_elapsed
                logger.Log(
                    f"Camera {self.camera_id} ({self.pipeline_type}): {self.backend_fps:.2f} FPS | "
                    f"Latency: {processing_latency*1000:.2f}ms (since capture {capture_latency*1000:.2f}ms) | "
                    f"Detections: {len(detections)}"
                )
            self.fps_log_time = now_m
            self.fps_log_count = 0

    def _process_frame_native(self) -> bool:
        if self._native_worker is None and not self._can_use_native_worker():
            return False
        if self._native_worker is not None and not getattr(self.cam, "_opened", True):
            self._close_native_worker()
        if self.cam.recovery_due():
            self._close_native_worker()
            self.cam.recover()
        if self._native_worker is None and not self._open_native_worker():
            self._maybe_publish_health()
            time.sleep(0.1)
            return True

        worker = self._native_worker
        self._sync_native_state(worker)
        want_jpeg = self._writer is not None or self._recording_pending
        item = worker.wait_result(timeout_ms=500, want_jpeg=want_jpeg)
        if item is None:
            self.cam.fail_count += 1
            if self.cam.fail_count % 20 == 0:
                logger.Warn(f"Camera {self.camera_id}: native read failed ({self.cam.fail_count}x)")
            if self.cam.fail_count >= self.cam.MAX_READ_RETRIES:
                logger.Warn(f"Camera {self.camera_id}: native stream stalled, reopening...")
                self._close_native_worker()
            self._maybe_publish_health()
            return True

        frame, capture_ns, read_ns, _done_ns, corners, ids, poses, jpeg = item
        self.cam.note_frame_ok()
        self.cam._last_frame = frame
        self.cam._last_frame_at = time.monotonic()

        frame_res = (int(frame.shape[1]), int(frame.shape[0]))
        self.frame_num = (self.frame_num + 1) % 500

        if self.focus_mode:
            self._note_video(time.monotonic())
            focus_score = cv2.Laplacian(frame, cv2.CV_64F).var()
            with self.lock:
                self.focus_score = focus_score
                self.frame = frame
                self._tags = None
                self._frame_seq += 1
                self._frame_resolution = frame_res
            time.sleep(0.03)
            return True

        tags = (corners, ids)
        if self._native_pose_enabled:
            detections = [_AprilTagDetection(r_in, th_deg, tid) for r_in, th_deg, tid in poses]
        else:
            detections = localization.apriltag_solution.CALCULATE_PARTIAL_SOLUTION(
                self.camera_id, frame, corners, ids
            )
        gain_corners = corners if (ids is not None) else None
        self._publish_processed_frame(
            frame, frame, frame_res, jpeg, tags, detections, frame, gain_corners, read_ns, capture_ns
        )
        return True

    def process_frame(self):
        if not self.running:
            return
        if not self.enabled:
            self._enabled_event.wait(0.25)
            return

        try:
            if not self.running:
                return
            if self._napa_changed:
                self._napa_changed = False
                self._close_native_worker()
                self._apriltag_initialized = False
            if self._process_frame_native():
                return
            if not self._apriltag_initialized:
                self._ensure_apriltag_ready()
            cap_fps = 0.0 if self._replay_jpegs else max(0.0, float(self._max_fps_cfg.valueFloat()))
            if cap_fps > 0.0:
                period = 1.0 / cap_fps
                now_m = time.monotonic()
                if self._next_py_grab_m > now_m:
                    time.sleep(self._next_py_grab_m - now_m)
                    now_m = time.monotonic()
                next_t = self._next_py_grab_m + period
                self._next_py_grab_m = next_t if next_t > now_m else (now_m + period)
            want_jpeg = self._writer is not None or self._recording_pending
            if self._cam_accepts_want_jpeg:
                frame, capture_ns = self.cam.get_frame(defer_auto_gain=True, want_jpeg=want_jpeg)
            else:
                frame, capture_ns = self.cam.get_frame(defer_auto_gain=True)
            cam_frame, jpeg = frame, self.cam.last_jpeg
            read_ns = monotonic_ns()

            if frame is None:
                if self.cam.recovery_due():
                    self.cam.recover()
                self._maybe_publish_health()
                time.sleep(0.1)
                return

            frame_res = (int(frame.shape[1]), int(frame.shape[0]))
            self.frame_num = (self.frame_num + 1) % 500

            if self.focus_mode:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
                self._note_video(time.monotonic())
                focus_score = cv2.Laplacian(gray, cv2.CV_64F).var()
                with self.lock:
                    self.focus_score = focus_score
                    self.frame = frame
                    self._tags = None
                    self._frame_seq += 1
                    self._frame_resolution = frame_res
                time.sleep(0.03)
                return

            tags = None
            if self.pipeline_type == "apriltag":
                raw_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                if self._apriltag is not None:
                    frame = raw_gray
                    if self._apriltag_accepts_cam_id:
                        corners, ids = self._apriltag(raw_gray, camera_id=self.camera_id)
                    else:
                        corners, ids = self._apriltag(raw_gray)
                else:
                    if getattr(self, "_process_frame", None) is None:
                        from camera.preprocess import PROCESS_FRAME
                        self._process_frame = PROCESS_FRAME
                    frame = self._process_frame(raw_gray)
                    corners, ids = localization.detection.DETECT_TAGS(frame, refine_image=raw_gray)
                display_frame = frame
                tags = (corners, ids)
                detections = localization.apriltag_solution.CALCULATE_PARTIAL_SOLUTION(
                    self.camera_id, raw_gray, corners, ids
                )
                gain_frame = raw_gray
                gain_corners = corners if ids is not None else None
            else:
                display_frame, rawDets = self._visiony.runPipeline(frame)
                detections = self._gamepiece_solution.CALCULATE_PARTIAL_SOLUTION(self.camera_id, frame, rawDets)
                gain_frame = frame
                gain_corners = None

            self._publish_processed_frame(
                cam_frame, display_frame, frame_res, jpeg, tags, detections,
                gain_frame, gain_corners, read_ns, capture_ns
            )

        except Exception as e:
            logger.Warn(f"Error in camera {self.camera_id}: {e}")

    def _capture_stamp(self) -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

    def _start_writer_locked(self, frame, raw: bool = False) -> None:
        height, width = frame.shape[:2]
        path = os.path.join(
            CAPTURES_DIR,
            f"cam{self.camera_id}_{self._capture_stamp()}.avi",
        )
        writer, self._writer_raw = _open_writer(path, (width, height), frame.ndim == 3, raw)
        if not writer.isOpened():
            self._last_capture_message = f"Failed to open video writer: {path}"
            logger.Warn(self._last_capture_message)
            self._recording_pending = False
            return
        self._writer = writer
        self._record_frames = 0
        self._record_start = time.monotonic()
        self._recording_path = path
        self._recording_pending = False
        self._last_capture_message = f"Recording: {path}"
        logger.Log(self._last_capture_message)

    def save_snapshot(self) -> Optional[str]:
        frame = self.get_frame()
        if frame is None:
            self._last_capture_message = "No frame available"
            return None
        os.makedirs(CAPTURES_DIR, exist_ok=True)
        path = os.path.join(
            CAPTURES_DIR,
            f"cam{self.camera_id}_{self._capture_stamp()}.png",
        )
        if not cv2.imwrite(path, frame):
            self._last_capture_message = f"Failed to save snapshot: {path}"
            logger.Warn(self._last_capture_message)
            return None
        self._last_capture_message = f"Saved snapshot: {path}"
        logger.Log(self._last_capture_message)
        return path

    def start_recording(self) -> str:
        with self.lock:
            if self._writer is not None or self._recording_pending:
                return self._last_capture_message or "Already recording"
            os.makedirs(CAPTURES_DIR, exist_ok=True)
            self._recording_pending = True
            self._last_capture_message = "Recording starting..."
            return self._last_capture_message

    def stop_recording(self) -> str:
        with self.lock:
            if self._writer is None and not self._recording_pending:
                self._last_capture_message = "Not recording"
                return self._last_capture_message
            path = self._recording_path
            if self._writer is not None:
                self._writer.release()
                seconds = time.monotonic() - self._record_start
                fps = self._record_frames / seconds if seconds > 0 else 0.0
                if fps > 0:
                    _set_avi_fps(path, fps)
                path = f"{path} ({self._record_frames} frames, {seconds:.0f} s, {fps:.1f} fps)"
            self._writer = None
            self._recording_path = None
            self._recording_pending = False
            self._last_capture_message = f"Saved recording: {path}" if path else "Recording cancelled"
            logger.Log(self._last_capture_message)
            return self._last_capture_message

    def is_recording(self) -> bool:
        with self.lock:
            return self._writer is not None or self._recording_pending

    def get_capture_status(self) -> dict:
        with self.lock:
            return {
                "recording": self._writer is not None or self._recording_pending,
                "path": self._recording_path,
                "message": self._last_capture_message,
            }

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                return None
            if self._tags is None:
                return self.frame.copy()
            if self._overlay_seq != self._frame_seq:
                self._overlay = localization.detection.ANNOTATE_TAGS(self.frame, *self._tags)
                self._overlay_seq = self._frame_seq
            return self._overlay

    def update_optical_health(self, report: Dict) -> None:
        with self._health_lock:
            self._optical_health = dict(report) if report else None
        self._maybe_publish_health(force=True)

    def get_health_report(self) -> Dict:
        if not self.enabled:
            return {
                "status": "DISABLED",
                "ok": True,
                "summary": "Camera disabled",
                "issues": [],
                "metrics": {},
            }

        issues: List[Dict] = []
        cam_open = self.cam.is_open() if hasattr(self.cam, "is_open") else False
        last_at = self._last_video_at
        stale = last_at > 0.0 and (time.monotonic() - last_at) > 1.5
        fail_count = int(getattr(self.cam, "fail_count", 0))
        opened_attempted = bool(getattr(self.cam, "_opened", False))
        if (opened_attempted and not cam_open) or fail_count > 0 or stale:
            issues.append({
                "code": "CAMERA_DISCONNECTED",
                "severity": "ERROR",
                "metric": "fail_count",
                "value": fail_count,
                "threshold": 0,
                "message": "Camera stream offline or not receiving frames",
                "recommendation": "Check USB cable, power, and camera port connection.",
            })

        res_w, res_h = self._frame_resolution
        if not localization.undistort.has_opencv_calibration(self.camera_id, int(res_w), int(res_h)):
            issues.append({
                "code": "NO_CALIBRATION",
                "severity": "WARNING",
                "metric": "calibrated",
                "value": 0,
                "threshold": 1,
                "message": f"No OpenCV calibration for {int(res_w)}x{int(res_h)}",
                "recommendation": "Run ChArUco calibration on the Calibration tab.",
            })

        if bool(getattr(self.cam, "_gain_stuck", False)):
            issues.append({
                "code": "EXPOSURE_STUCK",
                "severity": "WARNING",
                "metric": "gain",
                "value": float(getattr(self.cam, "_live_gain", -1)),
                "threshold": 0,
                "message": str(getattr(self.cam, "_exposure_status", "Auto gain cannot reach target")),
                "recommendation": "Check exposure/gain limits or lighting.",
            })

        if cam_open and not self.focus_mode and last_at > 0.0 and self.frame_count >= 30:
            fps = float(self.get_fps())
            cap_fps = 0.0 if self._replay_jpegs else max(0.0, float(self._max_fps_cfg.valueFloat()))
            low_fps_thresh = min(60.0, 0.85 * cap_fps) if cap_fps > 0.0 else 60.0
            if 0.0 < fps < low_fps_thresh:
                issues.append({
                    "code": "LOW_FPS",
                    "severity": "WARNING",
                    "metric": "fps",
                    "value": round(fps, 2),
                    "threshold": round(low_fps_thresh, 1),
                    "message": f"Low stream rate ({fps:.1f} FPS < {low_fps_thresh:.0f} FPS)",
                    "recommendation": "Check exposure time, USB controller bandwidth, and CPU governors.",
                })

        metrics: Dict = {}
        with self._health_lock:
            opt = dict(self._optical_health) if self._optical_health else None
        if opt is not None:
            metrics = dict(opt.get("metrics") or {})
            for issue in opt.get("issues") or []:
                issues.append(dict(issue))

        if any(i.get("severity") == "ERROR" for i in issues):
            status = "ERROR"
        elif any(i.get("severity") == "WARNING" for i in issues):
            status = "WARNING"
        else:
            status = "OK"

        summary = "Camera & optics OK" if not issues else "; ".join(i.get("message", "") for i in issues[:2])
        return {
            "status": status,
            "ok": status == "OK",
            "summary": summary,
            "issues": issues,
            "metrics": metrics,
        }

    def _maybe_publish_health(self, force: bool = False) -> None:
        now_m = time.monotonic()
        if not force and (now_m - self._last_health_pub_at) < 1.0:
            return
        self._last_health_pub_at = now_m
        if not hasattr(self.ntables, "publish_health"):
            return
        report = self.get_health_report()
        sig = (
            report["status"],
            tuple(i.get("code", "") for i in report["issues"]),
            report.get("metrics", {}).get("blur_score"),
        )
        if force or sig != self._last_published_health_sig:
            self._last_published_health_sig = sig
            try:
                self.ntables.publish_health(report)
            except Exception:
                pass

    def get_frame_seq(self) -> int:
        return self._frame_seq

    def get_preview_jpeg(self, quality: int, max_width: int):
        quality = max(1, min(100, int(quality)))
        max_width = max(1, int(max_width))
        with self._preview_lock:
            if self._preview_seq == self._frame_seq:
                cached = self._preview_cache.get((quality, max_width))
                if cached is not None:
                    return self._preview_frame, cached

        for _ in range(2):
            with self.lock:
                frame, tags, seq = self.frame, self._tags, self._frame_seq
            if frame is None:
                return None, None
            # Downscale directly outside self.lock; 4/8-slot ring prevents tearing without a full-res copy.
            src_w = frame.shape[1]
            scale = min(1.0, max_width / src_w)
            if scale < 1.0:
                dst_w = max(1, int(round(src_w * scale)))
                dst_h = max(1, int(round(frame.shape[0] * scale)))
                small = cv2.resize(frame, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
            else:
                small = frame.copy()
            if (self._frame_seq - seq) < 3:
                break

        if tags is not None:
            corners, ids = tags
            if ids is not None and len(ids) > 0:
                scaled_corners = [c * scale for c in corners] if scale < 1.0 else corners
                small = localization.detection.ANNOTATE_TAGS(small, scaled_corners, ids)

        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None, None
        jpeg = buf.tobytes()

        with self._preview_lock:
            if self._preview_seq != seq:
                self._preview_cache.clear()
                self._preview_seq = seq
                self._preview_frame = small
            self._preview_cache[(quality, max_width)] = jpeg
            token_frame = self._preview_frame
        return token_frame, jpeg

    def get_detections(self):
        with self.lock:
            return list(self.detections)

    def get_recent_tags(self) -> List[tuple]:
        """Returns (detection, seconds since it was seen), in tag order."""
        now_m = time.monotonic()
        with self.lock:
            seen = sorted(self._tag_seen.items())
        return [(det, now_m - at) for _, (det, at) in seen if now_m - at <= TAG_HOLD_S]

    def get_napa_settings(self) -> Optional[Dict]:
        """Returns None when this camera doesn't use NAPA."""
        if self.pipeline_type != "apriltag":
            return None
        cfg = localization.detection._resolve_napa_settings(self._apriltag_section)
        return cfg if cfg["min_tag_px"] > 0 else None

    def set_napa_settings(self, min_tag_px: int, recover_shadows: bool) -> None:
        section = localization.detection.ConfigCategory(self._apriltag_section)
        section.getIntConfig("napa_min_tag_px", 16).setInt(min_tag_px)
        section.getIntConfig("napa_recover_shadows", 1).setInt(int(recover_shadows))
        self._napa_changed = True

    def get_detection_summary(self) -> List[dict]:
        items = []
        for det in self.get_detections():
            if hasattr(det, "getTag"):
                items.append({
                    "tag": int(det.getTag()),
                    "r": round(float(det.getR()), 2),
                    "theta": round(float(det.getTheta()), 2),
                })
            else:
                items.append({
                    "r": round(float(det.getR()), 2),
                    "theta": round(float(det.getTheta()), 2),
                    "on_top": bool(det.isOnTop()),
                })
        return items

    def _note_video(self, now_m: float) -> None:
        worked = self._last_video_at > 0.0
        outage = now_m - (self._last_video_at or self._created_at)
        if outage > (VIDEO_DOWN_S if worked else STARTUP_GRACE_S):
            self._dropouts += int(worked)
            self._last_outage_s = outage
            self._recovered_at = now_m
        self._last_video_at = now_m

    def get_link_status(self) -> Dict:
        now_m = time.monotonic()
        worked = self._last_video_at > 0.0
        silent = now_m - (self._last_video_at or self._created_at)
        failing = self.cam.fail_count > 0 or self.cam._failing_since is not None
        down = self.enabled and silent > VIDEO_DOWN_S and (worked or failing or silent > STARTUP_GRACE_S)
        on_usb, detail = self.cam.recovery_detail() if down else (True, "")
        return {
            "id": self.camera_id,
            "name": self.camera_name,
            "down": down,
            "down_s": round(silent, 1) if down else 0.0,
            "ever_worked": worked,
            "on_usb": on_usb,
            "detail": detail,
            "dropouts": self._dropouts + int(down and worked),
            "last_outage_s": round(self._last_outage_s, 1),
            "recovered_s": None if self._recovered_at is None else round(now_m - self._recovered_at, 1),
        }

    def carry_outage(self, old: "CameraPipeline", was_down: bool) -> None:
        self._dropouts = old._dropouts
        if was_down:
            self._last_video_at = old._last_video_at

    def _is_stale(self) -> bool:
        if not self.enabled:
            return True
        last = self._last_processed_at
        return last > 0.0 and (time.monotonic() - last) > 2.5

    def get_framerate(self):
        if self._is_stale():
            return 0.0
        return self.framerate

    def get_backend_fps(self):
        if self._is_stale():
            return 0.0
        return self.backend_fps

    def get_fps(self) -> float:
        backend = self.get_backend_fps()
        return backend if backend > 0.0 else self.get_framerate()

    def get_processing_latency(self):
        return self.processing_latency

    def get_capture_latency(self):
        return self.capture_latency

    def get_resolution(self) -> Tuple[int, int]:
        return self._frame_resolution

    def get_camera_id(self):
        return self.camera_id

    def get_camera_name(self):
        return self.camera_name

    def get_pipeline_type(self):
        return self.pipeline_type

    def set_enabled(self, enabled: bool):
        if enabled and not self.enabled:
            self._last_video_at = 0.0
            self._created_at = time.monotonic()
        self.enabled = enabled
        if enabled:
            self._enabled_event.set()
        else:
            self._enabled_event.clear()

    def is_enabled(self):
        return self.enabled

    def stop(self):
        self.running = False
        self._enabled_event.set()
        try:
            self._close_native_worker()
            with self.lock:
                if self._writer is not None:
                    self._writer.release()
                    self._writer = None
                    self._recording_pending = False
                if self.cam:
                    self.cam.release()
            det_obj = getattr(self._apriltag, "__self__", None)
            if det_obj is not None and hasattr(det_obj, "close"):
                det_obj.close()
        except Exception as e:
            logger.Warn(f"Error releasing camera {self.camera_id}: {e}")

class VisionManager:
    def __init__(self, config_path: str):
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        if "network_tables" in self.config and "server" in self.config["network_tables"]:
            server = self.config["network_tables"]["server"]
            pipeline.ntables.set_server(server)
            logger.Log(f"NetworkTables server set to: {server}")

        if "valid_apriltag_ids" in self.config:
            localization.apriltag_solution.SET_VALID_TAG_IDS(self.config["valid_apriltag_ids"])

        self.pipelines: Dict[int, CameraPipeline] = {}

        for camera_config in self.config["cameras"]:
            pipeline_instance = CameraPipeline(camera_config)
            self.pipelines[camera_config["id"]] = pipeline_instance

        self.threads: List[Thread] = []

    def execute(self):
        affinities = _assign_pipeline_affinities(self.pipelines)
        for camera_id, cam_pipeline in self.pipelines.items():
            thread = Thread(
                target=self._run_pipeline,
                args=(cam_pipeline, affinities.get(camera_id)),
                daemon=True,
            )
            thread.start()
            self.threads.append(thread)

        for thread in self.threads:
            thread.join()

    def stop_all(self):
        for cam_pipeline in list(self.pipelines.values()):
            cam_pipeline.stop()
        for thread in list(self.threads):
            thread.join(timeout=1.0)

    def _run_pipeline(self, cam_pipeline: CameraPipeline, core_affinity: Optional[Set[int]] = None):
        cam_pipeline._pipeline_core_affinity = core_affinity
        if core_affinity is not None:
            _pin_current_thread(core_affinity)
        else:
            pin_current_thread_big_cores()
        _set_current_thread_nice(-10)
        cam_pipeline._ensure_apriltag_ready()
        while cam_pipeline.running:
            try:
                cam_pipeline.process_frame()
            except Exception as e:
                print(f"Error in pipeline {cam_pipeline.camera_id}: {e}")
                time.sleep(0.1)

    def get_pipeline(self, camera_id: int) -> CameraPipeline:
        return self.pipelines.get(camera_id)

    def get_all_pipelines(self) -> Dict[int, CameraPipeline]:
        return self.pipelines

    def update_camera_pipeline(self, camera_id: int, pipeline_type: str):
        if camera_id in self.pipelines:
            old_pipeline = self.pipelines[camera_id]
            old_pipeline.stop()

            camera_config = None
            for cam in self.config["cameras"]:
                if cam["id"] == camera_id:
                    cam["pipeline"] = pipeline_type
                    camera_config = cam
                    break

            if camera_config:
                new_pipeline = CameraPipeline(camera_config)
                self.pipelines[camera_id] = new_pipeline
                affinity = _assign_pipeline_affinities(self.pipelines).get(camera_id)
                thread = Thread(target=self._run_pipeline, args=(new_pipeline, affinity), daemon=True)
                thread.start()
                self.threads.append(thread)

    def toggle_camera(self, camera_id: int, enabled: bool):
        if camera_id in self.pipelines:
            self.pipelines[camera_id].set_enabled(enabled)

    def reload_all_pipelines(self):
        try:
            logger.Log("Reloading all pipelines...")
            old = {cam_id: (p, p.get_link_status()["down"]) for cam_id, p in list(self.pipelines.items())}

            for cam_pipeline in list(self.pipelines.values()):
                try:
                    cam_pipeline.running = False
                    cam_pipeline._enabled_event.set()
                except Exception:
                    pass

            for thread in list(self.threads):
                try:
                    thread.join(timeout=1.0)
                except Exception:
                    pass

            for cam_pipeline in list(self.pipelines.values()):
                try:
                    if hasattr(cam_pipeline, 'cam') and cam_pipeline.cam:
                        cam_pipeline.cam.release()
                except Exception:
                    pass

            self.threads = []

            if platform.system() == "Windows":
                time.sleep(1.5)
            else:
                time.sleep(0.5)

            with open(self.config_path, 'r') as f:
                self.config = json.load(f)

            try:
                pipeline.ntables.reset_instance()
            except Exception:
                pass

            if "network_tables" in self.config and "server" in self.config["network_tables"]:
                try:
                    pipeline.ntables.set_server(self.config["network_tables"]["server"])
                except Exception:
                    pass

            if "valid_apriltag_ids" in self.config:
                try:
                    localization.apriltag_solution.SET_VALID_TAG_IDS(self.config["valid_apriltag_ids"])
                except Exception:
                    pass

            self.pipelines = {}
            for camera_config in self.config["cameras"]:
                try:
                    new_pipeline = CameraPipeline(camera_config)
                    if camera_config["id"] in old:
                        new_pipeline.carry_outage(*old[camera_config["id"]])
                    self.pipelines[camera_config["id"]] = new_pipeline
                except Exception as e:
                    logger.Warn(f"Error creating pipeline for camera {camera_config.get('id', 'unknown')}: {e}")

            affinities = _assign_pipeline_affinities(self.pipelines)
            for cam_pipeline in self.pipelines.values():
                try:
                    thread = Thread(
                        target=self._run_pipeline,
                        args=(cam_pipeline, affinities.get(cam_pipeline.camera_id)),
                        daemon=True,
                    )
                    thread.start()
                    self.threads.append(thread)
                except Exception:
                    pass

            logger.Log("All pipelines reloaded successfully")

        except Exception as e:
            logger.Warn(f"Error during pipeline reload: {e}")
            import traceback
            logger.Warn(traceback.format_exc())


if __name__ == "__main__":
    import tempfile
    import numpy as np
    gray = np.random.randint(0, 255, (800, 1280), np.uint8)
    for raw in (True, False):
        path = os.path.join(tempfile.mkdtemp(), "check.avi")
        writer, used_raw = _open_writer(path, (1280, 800), False, raw)
        assert used_raw == raw, f"raw JPEG passthrough unavailable in OpenCV {cv2.__version__}"
        for _ in range(10):
            writer.write(cv2.imencode(".jpg", gray)[1].reshape(1, -1) if raw else gray)
        writer.release()
        _set_avi_fps(path, 57.5)
        cap = cv2.VideoCapture(path)
        frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        assert frames == 10 and abs(fps - 57.5) < 0.01, (raw, frames, fps)
    print("recorder ok")

    from types import SimpleNamespace
    clock = [1000.0]
    time = SimpleNamespace(monotonic=lambda: clock[0])

    def link_pipeline(fail_count=0):
        p = CameraPipeline.__new__(CameraPipeline)
        p.camera_id, p.camera_name, p.enabled, p._enabled_event = 4, "test", True, Event()
        p.cam = SimpleNamespace(fail_count=fail_count, _failing_since=None, recovery_detail=lambda: (True, ""))
        p._last_video_at, p._created_at = 0.0, clock[0]
        p._dropouts, p._last_outage_s, p._recovered_at = 0, 0.0, None
        return p

    def check(p, wait, down, dropouts):
        clock[0] += wait
        link = p.get_link_status()
        assert (link["down"], link["dropouts"]) == (down, dropouts), link
        return link

    p = link_pipeline()
    check(p, 15, False, 0)
    for _ in range(100):
        p._note_video(clock[0])
        check(p, 1.5, False, 0)
    assert p._recovered_at is None
    check(p, 8.5, True, 1)
    after = link_pipeline()
    after.carry_outage(p, True)
    assert check(after, 5, True, 1)["down_s"] == 15
    after._note_video(clock[0])
    link = check(after, 0, False, 1)
    assert link["last_outage_s"] == 15 and link["recovered_s"] == 0
    healthy = link_pipeline()
    healthy.carry_outage(after, False)
    check(healthy, 5, False, 1)
    after.set_enabled(False)
    check(after, 60, False, 1)
    after.set_enabled(True)
    check(after, 5, False, 1)
    assert not check(link_pipeline(fail_count=3), 3, True, 0)["ever_worked"]
    print("camera link status ok")

    tags = CameraPipeline.__new__(CameraPipeline)
    tags.lock, tags._tag_seen = Lock(), {7: ("t7", clock[0]), 3: ("t3", clock[0] - 0.5), 5: ("t5", clock[0] - 1.5)}
    assert tags.get_recent_tags() == [("t3", 0.5), ("t7", 0.0)]
    print("recent tags ok")
