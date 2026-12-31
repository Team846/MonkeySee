from typing import List
import errno
import ntcore
import socket
import struct
import threading
from time import monotonic_ns
from typing import Optional, Tuple

from pipeline.timesync import TimeSync

_nt_instance = None
_initialized = False
_server_address = "10.8.46.2"
_time_sync: Optional[TimeSync] = None
_udp_port = 5809
_udp_sock: Optional[socket.socket] = None
_udp_lock = threading.Lock()
_UDP_RECREATE_ERRNOS = frozenset({errno.EBADF, errno.ENOTSOCK, errno.EPIPE, errno.ENETRESET})

# Big-endian UDP AprilTag packet on port 5809 (shared with TimeSync 0x8461):
# Header (28 B): magic=0x8462 (u16), camera_id (u8), tag_count (u8), seq (u32),
#                capture_time_s (f64), capture_age_s (f64), sync_rtt_ms (f32)
# Body (24 B/tag): tag_id (f64), tx_deg (f64), distance_in (f64)
_VISION_UDP_MAGIC = 0x8462
_VISION_UDP_HDR = struct.Struct(">HBBIddf")
_VISION_UDP_TAG = struct.Struct(">ddd")
_VISION_UDP_MAX_TAGS = 48

_PUB_OPTIONS = ntcore.PubSubOptions(periodic=0.01, sendAll=True)

def _get_udp_socket() -> Optional[socket.socket]:
    global _udp_sock
    sock = _udp_sock
    if sock is not None:
        return sock
    with _udp_lock:
        if _udp_sock is None:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.setblocking(False)
                _udp_sock = s
            except OSError:
                return None
        return _udp_sock

def _reset_udp_socket(failed_sock: Optional[socket.socket]) -> None:
    global _udp_sock
    with _udp_lock:
        if _udp_sock is failed_sock and failed_sock is not None:
            try:
                failed_sock.close()
            except OSError:
                pass
            _udp_sock = None

def pack_apriltag_udp(
    camera_id: int,
    seq: int,
    capture_time_s: float,
    capture_age_s: float,
    sync_rtt_ms: float,
    triples: List[Tuple[float, float, float]],
) -> bytes:
    n = min(len(triples), _VISION_UDP_MAX_TAGS)
    buf = bytearray(_VISION_UDP_HDR.size + n * _VISION_UDP_TAG.size)
    _VISION_UDP_HDR.pack_into(
        buf, 0, _VISION_UDP_MAGIC, camera_id & 0xFF, n, seq & 0xFFFFFFFF,
        capture_time_s, capture_age_s, sync_rtt_ms,
    )
    off = _VISION_UDP_HDR.size
    for i in range(n):
        tag_id, tx_deg, dist_in = triples[i]
        _VISION_UDP_TAG.pack_into(buf, off, tag_id, tx_deg, dist_in)
        off += _VISION_UDP_TAG.size
    return bytes(buf)

def send_apriltag_udp(
    camera_id: int,
    seq: int,
    capture_time_s: float,
    capture_age_s: float,
    sync_rtt_ms: float,
    triples: List[Tuple[float, float, float]],
) -> bool:
    sock = _get_udp_socket()
    if sock is None:
        return False
    pkt = pack_apriltag_udp(camera_id, seq, capture_time_s, capture_age_s, sync_rtt_ms, triples)
    try:
        sock.sendto(pkt, (_server_address, _udp_port))
        return True
    except OSError as exc:
        if exc.errno in _UDP_RECREATE_ERRNOS:
            _reset_udp_socket(sock)
        return False

def set_server(server: str):
    global _server_address
    _server_address = server
    if _time_sync is not None:
        _time_sync.set_host(server)
    if _nt_instance is not None and _initialized:
        _nt_instance.setServer(server)

def reset_instance():
    global _nt_instance, _initialized
    if _nt_instance is not None:
        try:
            if _initialized:
                _nt_instance.stopClient()
        except AttributeError:
            pass
    _initialized = False

def get_nt_instance():
    global _nt_instance, _initialized
    if _nt_instance is None:
        _nt_instance = ntcore.NetworkTableInstance.getDefault()
    if not _initialized:
        _nt_instance.setServer(_server_address)
        _nt_instance.startClient4("MonkeySee")
        _initialized = True
    return _nt_instance

def get_time_sync() -> TimeSync:
    global _time_sync
    if _time_sync is None:
        _time_sync = TimeSync(_server_address)
    return _time_sync

def capture_stamp(capture_ns: int) -> Tuple[float, float]:
    age_s = (monotonic_ns() - capture_ns) / 1e9
    synced_s = get_time_sync().to_robot_time_s(capture_ns)
    if synced_s is not None:
        return synced_s, age_s
    offset_us = get_nt_instance().getServerTimeOffset()
    if offset_us is None:
        return -1.0, age_s
    return (ntcore._now() + offset_us) / 1e6 - age_s, age_s

class CameraHealthNTables:
    """Publishes runtime and ChArUco optical self-diagnostics for one camera."""

    def __init__(self, table):
        self.health_ok_pub = table.getBooleanTopic("health_ok").publish(_PUB_OPTIONS)
        self.health_status_pub = table.getStringTopic("health_status").publish(_PUB_OPTIONS)
        self.health_issues_pub = table.getStringArrayTopic("health_issues").publish(_PUB_OPTIONS)
        self.blur_score_pub = table.getDoubleTopic("blur_score").publish(_PUB_OPTIONS)

    def publish_health(self, report: dict) -> None:
        status = str(report.get("status", "UNKNOWN"))
        issues = report.get("issues") or []
        issue_strs = [f"{i.get('code', 'ISSUE')}: {i.get('message', '')}" for i in issues]
        metrics = report.get("metrics") or {}
        self.health_ok_pub.set(bool(report.get("ok", status == "OK")))
        self.health_status_pub.set(status)
        self.health_issues_pub.set(issue_strs)
        self.blur_score_pub.set(float(metrics.get("blur_score", 0.0)))


class AprilTagNTables:
    def __init__(self, camera_id: int):
        self.camera_id = camera_id
        self._udp_seq = 0
        inst = get_nt_instance()
        self.table = inst.getTable(f"AprilTagsCam{camera_id}")
        self._health = CameraHealthNTables(self.table)

        self.latency_pub = self.table.getDoubleTopic("tl").publish(_PUB_OPTIONS)
        self.angles_pub = self.table.getDoubleArrayTopic("tx").publish(_PUB_OPTIONS)
        self.distances_pub = self.table.getDoubleArrayTopic("distances").publish(_PUB_OPTIONS)
        self.tags_pub = self.table.getDoubleArrayTopic("tags").publish(_PUB_OPTIONS)
        self.frame_num_pub = self.table.getDoubleTopic("curFrameNum").publish(_PUB_OPTIONS)
        self.result_pub = self.table.getDoubleArrayTopic("result").publish(_PUB_OPTIONS)
        self.sync_rtt_pub = self.table.getDoubleTopic("sync_rtt_ms").publish(_PUB_OPTIONS)

    def publish_health(self, report: dict) -> None:
        self._health.publish_health(report)

    def execute(self, detections, latency, capture_ns):
        rtt_ms = get_time_sync().rtt_ms()
        capture_time_s, capture_age_s = capture_stamp(capture_ns)

        angles: List[float] = []
        distances: List[float] = []
        tags: List[float] = []
        triples: List[Tuple[float, float, float]] = []
        result: List[float] = [capture_time_s, capture_age_s]

        for detection in detections:
            th = detection.getTheta()
            dist = detection.getR()
            tid = float(detection.getTag())
            angles.append(th)
            distances.append(dist)
            tags.append(tid)
            triples.append((tid, th, dist))
            result += [tid, th, dist]

        # Primary low-latency transport: UDP datagram to roboRIO port 5809 (same socket as TimeSync).
        self._udp_seq = (self._udp_seq + 1) & 0xFFFFFFFF
        send_apriltag_udp(self.camera_id, self._udp_seq, capture_time_s, capture_age_s, rtt_ms, triples)

        # Backup + telemetry transport: NetworkTables 4.
        self.latency_pub.set(latency)
        self.sync_rtt_pub.set(rtt_ms)
        self.angles_pub.set(angles)
        self.distances_pub.set(distances)
        self.tags_pub.set(tags)
        self.result_pub.set(result)
        self.table.getInstance().flush()

    def updateFrameNum(self, frame_num: int):
        self.frame_num_pub.set(float(frame_num))

class GamePieceNTables:
    def __init__(self, camera_id: int):
        self.camera_id = camera_id
        inst = get_nt_instance()
        self.table = inst.getTable(f"GPDCam{camera_id}")
        self._health = CameraHealthNTables(self.table)

        self.angles_pub = self.table.getDoubleArrayTopic("tx").publish(_PUB_OPTIONS)
        self.distances_pub = self.table.getDoubleArrayTopic("distances").publish(_PUB_OPTIONS)
        self.tops_pub = self.table.getBooleanArrayTopic("on_tops").publish(_PUB_OPTIONS)
        self.latency_pub = self.table.getDoubleTopic("tl").publish(_PUB_OPTIONS)
        self.heights_pub = self.table.getDoubleArrayTopic("heights").publish(_PUB_OPTIONS)
        self.optimal_target_pub = self.table.getDoubleArrayTopic("optimal_target").publish(_PUB_OPTIONS)
        # [capture_time_s, capture_latency_s, tx, distance, height, on_top, ...]
        self.result_pub = self.table.getDoubleArrayTopic("result").publish(_PUB_OPTIONS)

    def publish_health(self, report: dict) -> None:
        self._health.publish_health(report)

    def execute(self, detections, latency, capture_ns, optimal_solution: Optional[Tuple[float, float]] = None):
        angles: List[float] = []
        distances: List[float] = []
        tops: List[bool] = []
        heights: List[float] = []
        result: List[float] = list(capture_stamp(capture_ns))

        for detection in detections:
            angles.append(detection.getTheta())
            distances.append(detection.getR())
            tops.append(detection.isOnTop())
            heights.append(detection.height)
            result += [detection.getTheta(), detection.getR(), detection.height, float(detection.isOnTop())]

        self.angles_pub.set(angles)
        self.distances_pub.set(distances)
        self.tops_pub.set(tops)
        self.latency_pub.set(latency)
        self.heights_pub.set(heights)
        if optimal_solution is not None:
            self.optimal_target_pub.set([optimal_solution[0], optimal_solution[1]])
        else:
            self.optimal_target_pub.set([])
        self.result_pub.set(result)
        self.table.getInstance().flush()
