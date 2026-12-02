"""Hikvision MVS Industrial Camera wrapper using ctypes with leak-safe lifecycle management."""

from __future__ import annotations

import os
import sys
from ctypes import POINTER, WINFUNCTYPE, byref, c_ubyte, c_void_p, cast, cdll, memset
from typing import Callable, Optional

PIXEL_MONO8 = 17301505
PIXEL_BAYER_GB8 = 17301514
PIXEL_RGB8 = 35127316
PIXEL_YUV422 = 34603039


class HKCameraError(RuntimeError):
    """Raised when Hikvision MVS SDK returns a non-zero status code."""


class HKCamera:
    """Context-managed wrapper over Hikvision MvCameraControl_class."""

    def __init__(
        self,
        camera_idx: int = 0,
        camera_ip: str = "",
        mvs_import_path: Optional[str] = None,
        grab_strategy: int = 1,  # 1 = LatestImagesOnly
        image_node_num: int = 2,
    ) -> None:
        import numpy as np

        self._np = np
        sdk_path = mvs_import_path or os.getenv("HIK_MVS_PYTHON_PATH", "")
        if sdk_path and sdk_path not in sys.path:
            sys.path.append(sdk_path)

        try:
            import MvCameraControl_class as mvs  # type: ignore
        except ImportError as exc:
            raise HKCameraError(
                "未找到海康 MVS Python SDK (MvCameraControl_class)，"
                "请安装 MVS 并配置 HIK_MVS_PYTHON_PATH，或使用 --mock 模式。"
            ) from exc

        self._mvs = mvs
        self.camera = None
        self._grabbing = False
        self._callback_ref = None
        device_list = self.enum_devices(mvs)
        target_idx = self._find_device_index(mvs, device_list, camera_idx, camera_ip)
        self._open_camera(mvs, device_list, target_idx)
        self.camera.MV_CC_SetImageNodeNum(nNum=image_node_num)
        self.camera.MV_CC_SetGrabStrategy(enGrabStrategy=grab_strategy)
        self.camera.MV_CC_StartGrabbing()
        self._grabbing = True

    def __enter__(self) -> "HKCamera":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Stop grabbing, close device, and destroy handle in strict order."""
        if self.camera is None:
            return
        try:
            if self._grabbing:
                self.camera.MV_CC_StopGrabbing()
                self._grabbing = False
            self.camera.MV_CC_CloseDevice()
            self.camera.MV_CC_DestroyHandle()
        finally:
            self.camera = None

    @staticmethod
    def enum_devices(mvs):
        t_layer = (
            mvs.MV_GIGE_DEVICE
            | mvs.MV_USB_DEVICE
            | mvs.MV_UNKNOW_DEVICE
            | mvs.MV_CAMERALINK_DEVICE
        )
        device_list = mvs.MV_CC_DEVICE_INFO_LIST()
        ret = mvs.MvCamera.MV_CC_EnumDevices(t_layer, device_list)
        if ret != 0 or device_list.nDeviceNum == 0:
            raise HKCameraError(f"枚举海康相机失败或未发现设备: ret[0x{ret:x}]")
        return device_list

    @staticmethod
    def _find_device_index(mvs, device_list, default_idx: int, target_ip: str) -> int:
        if not target_ip:
            return default_idx
        for i in range(device_list.nDeviceNum):
            info = cast(device_list.pDeviceInfo[i], POINTER(mvs.MV_CC_DEVICE_INFO)).contents
            if info.nTLayerType == mvs.MV_GIGE_DEVICE:
                ip_val = info.SpecialInfo.stGigEInfo.nCurrentIp
                dev_ip = "%d.%d.%d.%d" % (
                    (ip_val >> 24) & 0xFF,
                    (ip_val >> 16) & 0xFF,
                    (ip_val >> 8) & 0xFF,
                    ip_val & 0xFF,
                )
                if dev_ip == target_ip:
                    return i
        raise HKCameraError(f"未找到指定 IP 的海康相机: {target_ip}")

    def _open_camera(self, mvs, device_list, idx: int) -> None:
        cam = mvs.MvCamera()
        st_dev = cast(device_list.pDeviceInfo[idx], POINTER(mvs.MV_CC_DEVICE_INFO)).contents
        ret = cam.MV_CC_CreateHandleWithoutLog(st_dev)
        if ret != 0:
            raise HKCameraError(f"创建句柄失败: ret[0x{ret:x}]")
        ret = cam.MV_CC_OpenDevice(mvs.MV_ACCESS_Exclusive, 0)
        if ret != 0:
            cam.MV_CC_DestroyHandle()
            raise HKCameraError(f"打开设备失败: ret[0x{ret:x}]")
        self.camera = cam

    def _decode_frame_bgr(self, buf_ptr, width: int, height: int, pixel_type: int):
        """Copy raw SDK image buffer and convert Mono8/BayerGB8/RGB8/YUV422 to OpenCV BGR."""
        import cv2

        if pixel_type in (PIXEL_MONO8, PIXEL_BAYER_GB8):
            buf_len = width * height
            buf = (c_ubyte * buf_len)()
            cdll.msvcrt.memcpy(byref(buf), buf_ptr, buf_len)
            arr = self._np.frombuffer(buf, count=buf_len, dtype=self._np.uint8).reshape((height, width))
            if pixel_type == PIXEL_MONO8:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            return cv2.cvtColor(arr, cv2.COLOR_BAYER_GB2BGR)
        if pixel_type == PIXEL_RGB8:
            buf_len = width * height * 3
            buf = (c_ubyte * buf_len)()
            cdll.msvcrt.memcpy(byref(buf), buf_ptr, buf_len)
            arr = self._np.frombuffer(buf, count=buf_len, dtype=self._np.uint8).reshape((height, width, 3))
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if pixel_type == PIXEL_YUV422:
            buf_len = width * height * 2
            buf = (c_ubyte * buf_len)()
            cdll.msvcrt.memcpy(byref(buf), buf_ptr, buf_len)
            arr = self._np.frombuffer(buf, count=buf_len, dtype=self._np.uint8).reshape((height, width, 2))
            return cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_Y422)
        return None

    def register_image_callback(self, on_frame: Callable[[object], None]) -> None:
        """Register push-mode WINFUNCTYPE callback; keep strong ref to prevent GC segfault."""
        mvs = self._mvs
        frame_info_ptr = POINTER(mvs.MV_FRAME_OUT_INFO_EX)
        data_ptr = POINTER(c_ubyte)
        cb_type = WINFUNCTYPE(None, data_ptr, frame_info_ptr, c_void_p)

        def _callback(p_data, p_frame_info, _p_user):
            info = cast(p_frame_info, POINTER(mvs.MV_FRAME_OUT_INFO_EX)).contents
            frame = self._decode_frame_bgr(p_data, info.nWidth, info.nHeight, info.enPixelType)
            if frame is not None:
                on_frame(frame)

        # Keep reference on instance so Python GC does not collect the C callback trampoline.
        self._callback_ref = cb_type(_callback)
        ret = self.camera.MV_CC_RegisterImageCallBackEx(self._callback_ref, None)
        if ret != 0:
            raise HKCameraError(f"注册图像回调失败: ret[0x{ret:x}]")

    def get_frame_bgr(self, timeout_ms: int = 1000):
        """Acquire a frame via GetImageBuffer, convert to OpenCV BGR, and always free buffer."""
        mvs = self._mvs
        st_out = mvs.MV_FRAME_OUT()
        memset(byref(st_out), 0, mvs.sizeof(st_out))
        ret = self.camera.MV_CC_GetImageBuffer(st_out, timeout_ms)
        if ret != 0 or not st_out.pBufAddr:
            return None

        try:
            info = st_out.stFrameInfo
            return self._decode_frame_bgr(st_out.pBufAddr, info.nWidth, info.nHeight, info.enPixelType)
        finally:
            # Always release SDK internal buffer node to avoid frame lockups / leaks.
            self.camera.MV_CC_FreeImageBuffer(st_out)
