"""Hikvision MVS Industrial Camera wrapper using ctypes with leak-safe lifecycle management."""

from __future__ import annotations

import os
import sys
from ctypes import POINTER, byref, c_ubyte, cast, cdll, memset
from typing import Optional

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

    def get_frame_bgr(self, timeout_ms: int = 1000):
        """Acquire a frame via GetImageBuffer, convert to OpenCV BGR, and always free buffer."""
        import cv2

        mvs = self._mvs
        st_out = mvs.MV_FRAME_OUT()
        memset(byref(st_out), 0, mvs.sizeof(st_out))
        ret = self.camera.MV_CC_GetImageBuffer(st_out, timeout_ms)
        if ret != 0 or not st_out.pBufAddr:
            return None

        try:
            info = st_out.stFrameInfo
            w, h, px = info.nWidth, info.nHeight, info.enPixelType
            if px in (PIXEL_MONO8, PIXEL_BAYER_GB8):
                buf_len = w * h
                buf = (c_ubyte * buf_len)()
                cdll.msvcrt.memcpy(byref(buf), st_out.pBufAddr, buf_len)
                arr = self._np.frombuffer(buf, count=buf_len, dtype=self._np.uint8).reshape((h, w))
                if px == PIXEL_MONO8:
                    return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                return cv2.cvtColor(arr, cv2.COLOR_BAYER_GB2BGR)
            if px == PIXEL_RGB8:
                buf_len = w * h * 3
                buf = (c_ubyte * buf_len)()
                cdll.msvcrt.memcpy(byref(buf), st_out.pBufAddr, buf_len)
                arr = self._np.frombuffer(buf, count=buf_len, dtype=self._np.uint8).reshape((h, w, 3))
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if px == PIXEL_YUV422:
                buf_len = w * h * 2
                buf = (c_ubyte * buf_len)()
                cdll.msvcrt.memcpy(byref(buf), st_out.pBufAddr, buf_len)
                arr = self._np.frombuffer(buf, count=buf_len, dtype=self._np.uint8).reshape((h, w, 2))
                return cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_Y422)
            return None
        finally:
            # Always release SDK internal buffer node to avoid frame lockups / leaks.
            self.camera.MV_CC_FreeImageBuffer(st_out)
