"""pyzed adapter. Only this module imports the ZED SDK (ZED venv: numpy 2, pyzed, Pillow)."""
from __future__ import annotations

import time

import numpy as np


class CameraError(RuntimeError):
    pass


def _xyz(value) -> list | None:
    """[x, y, z] in metres rounded to mm; None when the SDK has no value (NaN)."""
    v = [float(x) for x in value]
    if not all(np.isfinite(v)):
        return None
    return [round(x, 3) for x in v]


class ZedCamera:
    def __init__(self, config: dict):
        import pyzed.sl as sl
        self.sl = sl
        self.config = config
        self.camera = sl.Camera()
        self.runtime = sl.RuntimeParameters()
        self.image, self.depth, self.sensors = sl.Mat(), sl.Mat(), sl.SensorsData()
        width, height = config["depth_size"]
        self.depth_resolution = sl.Resolution(int(width), int(height))
        self.opened = False
        self.ai = config.get("ai", "NONE")
        self.ai_runtime = None
        self.ai_result = None
        # The AI needs depth even when no depth map is saved: compute it at the cheapest setting.
        self.camera_depth = config["depth_mode"] if config["depth_mode"] != "NONE" or self.ai == "NONE" \
            else "PERFORMANCE"

    def open(self) -> dict:
        sl = self.sl
        init = sl.InitParameters(camera_resolution=getattr(sl.RESOLUTION, self.config["resolution"]),
                                 camera_fps=int(self.config["fps"]),
                                 depth_mode=getattr(sl.DEPTH_MODE, self.camera_depth),
                                 coordinate_units=sl.UNIT.METER, sdk_verbose=0)
        status = self.camera.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise CameraError(f"open failed: {status}")
        self.opened = True
        if self.ai != "NONE":
            self._enable_ai()
        info = self.camera.get_camera_information()
        configuration = info.camera_configuration
        calibration = configuration.calibration_parameters

        def intrinsics(cam):
            return {"fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy, "disto": list(cam.disto)}
        return {"model": str(info.camera_model), "serial_number": int(info.serial_number),
                "camera_firmware": int(configuration.firmware_version),
                "sensors_firmware": int(info.sensors_configuration.firmware_version),
                "resolution": [int(configuration.resolution.width), int(configuration.resolution.height)],
                "fps": float(configuration.fps), "depth_mode": self.config["depth_mode"],
                "baseline_mm": float(calibration.get_camera_baseline()) * 1000.0,
                "left": intrinsics(calibration.left_cam), "right": intrinsics(calibration.right_cam),
                "sdk_version": str(sl.Camera.get_sdk_version()),
                "ai": self.ai_info(),
                "calibration_note": "left/right intrinsics are for the capture resolution; depth (when recorded) "
                                    "is resized to depth_size, so scale fx/cx by width ratio and fy/cy by height ratio"}

    # ------------------------------------------------------------------ AI metadata
    def _enable_ai(self) -> None:
        sl = self.sl
        tracking = sl.PositionalTrackingParameters()
        tracking.set_as_static = True            # fixed mount: no visual odometry work
        status = self.camera.enable_positional_tracking(tracking)
        if status != sl.ERROR_CODE.SUCCESS:
            raise CameraError(f"positional tracking failed: {status}")
        confidence = int(self.config.get("ai_confidence", 40))
        if self.ai == "PERSON":
            params = sl.ObjectDetectionParameters()
            params.detection_model = sl.OBJECT_DETECTION_MODEL.MULTI_CLASS_BOX_FAST
            params.enable_tracking = True
            status = self.camera.enable_object_detection(params)
            self.ai_runtime = sl.ObjectDetectionRuntimeParameters()
            self.ai_runtime.detection_confidence_threshold = confidence
            self.ai_runtime.object_class_filter = [sl.OBJECT_CLASS.PERSON]
            self.ai_result = sl.Objects()
        else:
            params = sl.BodyTrackingParameters()
            params.detection_model = sl.BODY_TRACKING_MODEL.HUMAN_BODY_FAST
            params.body_format = getattr(sl.BODY_FORMAT, self.ai)
            params.enable_tracking = True
            params.enable_body_fitting = False   # fitting smooths but costs GPU; raw joints are kept
            status = self.camera.enable_body_tracking(params)
            self.ai_runtime = sl.BodyTrackingRuntimeParameters()
            self.ai_runtime.detection_confidence_threshold = confidence
            self.ai_result = sl.Bodies()
        if status != sl.ERROR_CODE.SUCCESS:
            raise CameraError(f"enable {self.ai} failed: {status}")
        # 3D results in the left-camera frame (x right, y down, z forward, metres): the camera is static.
        self.runtime.measure3D_reference_frame = sl.REFERENCE_FRAME.CAMERA

    def ai_info(self) -> dict | None:
        if self.ai == "NONE":
            return None
        return {"mode": self.ai, "model": "MULTI_CLASS_BOX_FAST (PERSON only)" if self.ai == "PERSON"
                else "HUMAN_BODY_FAST", "body_fitting": False, "depth_mode_for_ai": self.camera_depth,
                "reference_frame": "CAMERA (left lens; x right, y down, z forward; metres)",
                "confidence_threshold": int(self.config.get("ai_confidence", 40)),
                "keypoint_order": None if self.ai == "PERSON" else f"sl.{self.ai} (ZED SDK BODY_FORMAT)"}

    def detect(self) -> list[dict]:
        """People in the last grabbed frame, as small JSON-ready dicts (no image data)."""
        sl = self.sl
        if self.ai == "PERSON":
            if self.camera.retrieve_objects(self.ai_result, self.ai_runtime) != sl.ERROR_CODE.SUCCESS:
                raise CameraError("retrieve_objects failed")
            items = self.ai_result.object_list
        else:
            if self.camera.retrieve_bodies(self.ai_result, self.ai_runtime) != sl.ERROR_CODE.SUCCESS:
                raise CameraError("retrieve_bodies failed")
            items = self.ai_result.body_list
        people = []
        for item in items:
            person = {"id": int(item.id), "conf": round(float(item.confidence), 1),
                      "state": str(item.tracking_state).rsplit(".", 1)[-1],
                      "pos": _xyz(item.position), "vel": _xyz(item.velocity)}
            if self.ai == "PERSON":
                person["dims"] = _xyz(item.dimensions)
            else:
                person["kp"] = [_xyz(p) for p in item.keypoint]
                person["kc"] = [None if not np.isfinite(c) else int(round(float(c)))
                                for c in item.keypoint_confidence]
            people.append(person)
        return people

    def grab(self) -> tuple[int, int] | None:
        """(frame monotonic ns, image timestamp ns) of the next frame, or None on failure."""
        if self.camera.grab(self.runtime) != self.sl.ERROR_CODE.SUCCESS:
            return None
        image_ns = int(self.camera.get_timestamp(self.sl.TIME_REFERENCE.IMAGE).get_nanoseconds())
        # The SDK stamps frames on the realtime clock; the collector ticks on CLOCK_MONOTONIC.
        return image_ns - (time.time_ns() - time.monotonic_ns()), image_ns

    def retrieve(self):
        sl = self.sl
        self.camera.retrieve_image(self.image, sl.VIEW.LEFT)
        left = self.image.get_data()[:, :, 2::-1]          # BGRA -> RGB view
        depth = None
        if self.config["depth_mode"] != "NONE":
            self.camera.retrieve_measure(self.depth, sl.MEASURE.DEPTH, sl.MEM.CPU, self.depth_resolution)
            depth = np.array(self.depth.get_data(), dtype=np.float32, copy=True)
        imu = {}
        if self.camera.get_sensors_data(self.sensors, sl.TIME_REFERENCE.IMAGE) == sl.ERROR_CODE.SUCCESS:
            data = self.sensors.get_imu_data()
            ax, ay, az = data.get_linear_acceleration()
            gx, gy, gz = data.get_angular_velocity()
            qx, qy, qz, qw = data.get_pose().get_orientation().get()
            imu = {"imu_ax": round(ax, 4), "imu_ay": round(ay, 4), "imu_az": round(az, 4),
                   "imu_gx": round(gx, 4), "imu_gy": round(gy, 4), "imu_gz": round(gz, 4),
                   "imu_qx": round(qx, 5), "imu_qy": round(qy, 5), "imu_qz": round(qz, 5), "imu_qw": round(qw, 5)}
            try:
                imu["imu_temperature_c"] = round(float(
                    self.sensors.get_temperature_data().get(sl.SENSOR_LOCATION.IMU)), 2)
            except Exception:
                pass
        return left, depth, imu

    def close(self) -> None:
        if self.opened:
            self.camera.close()
            self.opened = False
