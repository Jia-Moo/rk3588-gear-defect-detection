"""读取 DirectShow 设备身份；仅枚举属性，不打开摄像头或采集画面。"""
import os
from uuid import UUID


def dshow_devices():
    """按 OpenCV DirectShow 编号顺序返回名称与设备路径，未知属性保留空位。"""
    if os.name != "nt":
        return v4l2_devices()
    import ctypes as c
    from ctypes import wintypes as w

    class Guid(c.Structure):
        _fields_ = [("data", c.c_ubyte * 16)]

        def __init__(self, value):
            super().__init__((c.c_ubyte * 16).from_buffer_copy(UUID(value).bytes_le))

    class Variant(c.Structure):
        # VARIANT 的联合体在 x64 下为 16 字节，x86 下为 8 字节。
        _fields_ = [("vt", c.c_ushort), ("reserved", c.c_ushort * 3),
                    ("value", c.c_void_p), ("padding", c.c_ubyte * (8 if c.sizeof(c.c_void_p) == 8 else 4))]

    def method(obj, slot, result, *args):
        table = c.cast(obj, c.POINTER(c.POINTER(c.c_void_p))).contents
        return c.WINFUNCTYPE(result, c.c_void_p, *args)(table[slot])

    def release(obj):
        if obj:
            method(obj, 2, w.ULONG)(obj)

    # 显式检查 HRESULT，避免 OleDLL 提前抛出 RPC_E_CHANGED_MODE。
    ole = c.WinDLL("ole32")
    automation = c.WinDLL("oleaut32")
    ole.CoInitializeEx.argtypes = [c.c_void_p, w.DWORD]
    ole.CoInitializeEx.restype = c.c_long
    ole.CoCreateInstance.argtypes = [c.POINTER(Guid), c.c_void_p, w.DWORD,
                                    c.POINTER(Guid), c.POINTER(c.c_void_p)]
    ole.CoCreateInstance.restype = c.c_long
    ole.CoUninitialize.argtypes = []
    ole.CoUninitialize.restype = None
    automation.VariantClear.argtypes = [c.POINTER(Variant)]
    initialized = ole.CoInitializeEx(None, 0)
    # 线程已由 Qt 初始化为另一种 COM 模式时，可以使用现有上下文。
    if initialized < 0 and initialized != -2147417850:
        return []
    device_enum, enum = c.c_void_p(), c.c_void_p()
    try:
        clsid = Guid("62be5d10-60eb-11d0-bd3b-00a0c911ce86")
        iid = Guid("29840822-5b84-11d0-bd3b-00a0c911ce86")
        category = Guid("860bb310-5d01-11d0-bd3b-00a0c911ce86")
        bag_iid = Guid("55272a00-42cb-11ce-8135-00aa004bb851")
        if ole.CoCreateInstance(c.byref(clsid), None, 1, c.byref(iid), c.byref(device_enum)) < 0:
            return []
        if method(device_enum, 3, c.c_long, c.POINTER(Guid), c.POINTER(c.c_void_p), w.DWORD)(
                device_enum, c.byref(category), c.byref(enum), 0) != 0:
            return []
        devices = []
        while True:
            moniker, bag = c.c_void_p(), c.c_void_p()
            if method(enum, 3, c.c_long, w.ULONG, c.POINTER(c.c_void_p), c.c_void_p)(
                    enum, 1, c.byref(moniker), None) != 0:
                break
            device = {"index": len(devices), "name": "", "device_id": ""}
            try:
                if method(moniker, 9, c.c_long, c.c_void_p, c.c_void_p,
                          c.POINTER(Guid), c.POINTER(c.c_void_p))(
                        moniker, None, None, c.byref(bag_iid), c.byref(bag)) >= 0:
                    for property_name, key in (("DevicePath", "device_id"), ("FriendlyName", "name")):
                        value = Variant()
                        try:
                            if method(bag, 3, c.c_long, w.LPCWSTR, c.POINTER(Variant), c.c_void_p)(
                                    bag, property_name, c.byref(value), None) >= 0 and value.vt == 8 and value.value:
                                text = c.wstring_at(value.value)
                                device[key] = text.casefold() if key == "device_id" else text
                        finally:
                            automation.VariantClear(c.byref(value))
            finally:
                release(bag)
                release(moniker)
            devices.append(device)
        return devices
    except OSError:
        return []
    finally:
        release(enum)
        release(device_enum)
        if initialized >= 0:
            ole.CoUninitialize()


def dshow_device_ids():
    return [device["device_id"] for device in dshow_devices()]


def dshow_device_id(index):
    devices = dshow_device_ids()
    return devices[index] if isinstance(index, int) and 0 <= index < len(devices) else ""


def v4l2_devices():
    """Linux 按真实 video 编号列出 USB 采集节点，排除元数据和 HDMI RX。"""
    import fcntl,struct
    from pathlib import Path
    devices=[]
    for node in sorted(Path('/sys/class/video4linux').glob('video*'),key=lambda p:int(p.name[5:])):
        index=int(node.name[5:]);path=f'/dev/{node.name}'
        try:
            with open(path,'rb',buffering=0) as stream:
                buf=bytearray(104);fcntl.ioctl(stream,0x80685600,buf,True)
            caps,devcaps=struct.unpack_from('II',buf,84);caps=devcaps if caps&0x80000000 else caps
            bus=bytes(buf[48:80]).split(b'\0')[0].decode(errors='replace')
            if not caps&1 or not bus.startswith('usb-'):continue
            aliases=sorted(p.name for p in Path('/dev/v4l/by-id').glob('*') if p.resolve()==Path(path))
            identity='v4l2:'+(aliases[0] if aliases else str(node.resolve()))
            devices.append({'index':index,'name':node.joinpath('name').read_text().strip(),'device_id':identity})
        except (OSError,ValueError):continue
    return devices
