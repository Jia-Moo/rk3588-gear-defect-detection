"""按真实 DevicePath 绑定 DirectShow 控制接口，所有调用留在所属线程。"""
import ctypes as c
from ctypes import wintypes as w
from uuid import UUID

class Guid(c.Structure):
    _fields_=[('data',c.c_ubyte*16)]
    def __init__(self,value):super().__init__((c.c_ubyte*16).from_buffer_copy(UUID(value).bytes_le))

class Variant(c.Structure):
    _fields_=[('vt',c.c_ushort),('reserved',c.c_ushort*3),('value',c.c_void_p),('padding',c.c_ubyte*8)]

def method(obj,slot,result,*args):
    table=c.cast(obj,c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(result,c.c_void_p,*args)(table[slot])

def release(obj):
    if obj:method(obj,2,w.ULONG)(obj)

def checked(hr,label):
    if hr<0:raise OSError(f'{label}: HRESULT 0x{hr&0xffffffff:08x}')

class NamedCameraControl:
    def __init__(self,device_id):
        self.ole=c.WinDLL('ole32');self.automation=c.WinDLL('oleaut32')
        self.ole.CoInitializeEx.argtypes=[c.c_void_p,w.DWORD];self.ole.CoInitializeEx.restype=c.c_long
        self.initialized=self.ole.CoInitializeEx(None,2)
        if self.initialized<0 and self.initialized!=-2147417850:checked(self.initialized,'CoInitializeEx')
        self.ole.CoCreateInstance.argtypes=[c.POINTER(Guid),c.c_void_p,w.DWORD,c.POINTER(Guid),c.POINTER(c.c_void_p)]
        self.ole.CoCreateInstance.restype=c.c_long
        self.automation.VariantClear.argtypes=[c.POINTER(Variant)]
        self.filter=c.c_void_p();self.camera=c.c_void_p();self.video=c.c_void_p()
        enum_device,enum=c.c_void_p(),c.c_void_p()
        try:
            checked(self.ole.CoCreateInstance(c.byref(Guid('62be5d10-60eb-11d0-bd3b-00a0c911ce86')),None,1,c.byref(Guid('29840822-5b84-11d0-bd3b-00a0c911ce86')),c.byref(enum_device)),'device enumerator')
            checked(method(enum_device,3,c.c_long,c.POINTER(Guid),c.POINTER(c.c_void_p),w.DWORD)(enum_device,c.byref(Guid('860bb310-5d01-11d0-bd3b-00a0c911ce86')),c.byref(enum),0),'CreateClassEnumerator')
            while enum:
                moniker,bag=c.c_void_p(),c.c_void_p()
                if method(enum,3,c.c_long,w.ULONG,c.POINTER(c.c_void_p),c.c_void_p)(enum,1,c.byref(moniker),None)!=0:break
                try:
                    hr=method(moniker,9,c.c_long,c.c_void_p,c.c_void_p,c.POINTER(Guid),c.POINTER(c.c_void_p))(moniker,None,None,c.byref(Guid('55272a00-42cb-11ce-8135-00aa004bb851')),c.byref(bag))
                    if hr<0:continue
                    properties={}
                    for name in ['DevicePath','FriendlyName']:
                        v=Variant()
                        try:
                            hr=method(bag,3,c.c_long,w.LPCWSTR,c.POINTER(Variant),c.c_void_p)(bag,name,c.byref(v),None)
                            if hr>=0 and v.vt==8 and v.value:properties[name]=c.wstring_at(v.value)
                        finally:self.automation.VariantClear(c.byref(v))
                    if properties.get('DevicePath','').casefold()!=device_id.casefold():continue
                    self.identity=properties
                    checked(method(moniker,8,c.c_long,c.c_void_p,c.c_void_p,c.POINTER(Guid),c.POINTER(c.c_void_p))(moniker,None,None,c.byref(Guid('56a86895-0ad4-11ce-b03a-0020af0ba770')),c.byref(self.filter)),'BindToObject')
                    for obj,iid in [(self.camera,'c6e13370-30ac-11d0-a18c-00a0c9118956'),(self.video,'c6e13360-30ac-11d0-a18c-00a0c9118956')]:
                        checked(method(self.filter,0,c.c_long,c.POINTER(Guid),c.POINTER(c.c_void_p))(self.filter,c.byref(Guid(iid)),c.byref(obj)),'QueryInterface')
                    break
                finally:release(bag);release(moniker)
            if not self.camera:raise RuntimeError('找不到匹配 DevicePath 的摄像头控制接口')
        except Exception:self.close();raise
        finally:release(enum);release(enum_device)

    def get(self,property_id,video=False):
        obj=self.video if video else self.camera;value,flags=c.c_long(),c.c_long()
        hr=method(obj,5,c.c_long,c.c_long,c.POINTER(c.c_long),c.POINTER(c.c_long))(obj,property_id,c.byref(value),c.byref(flags))
        return {'value':value.value,'flags':flags.value} if hr>=0 else {'unsupported_hresult':f'0x{hr&0xffffffff:08x}'}

    def exposure_range(self):
        values=[c.c_long() for _ in range(5)]
        checked(method(self.camera,3,c.c_long,c.c_long,*([c.POINTER(c.c_long)]*5))(self.camera,4,*[c.byref(v) for v in values]),'GetRange exposure')
        return dict(zip(['min','max','step','default','capability_flags'],[v.value for v in values]))

    def set_exposure(self,value,flags=2):
        checked(method(self.camera,4,c.c_long,c.c_long,c.c_long,c.c_long)(self.camera,4,int(value),flags),'Set exposure')
        actual=self.get(4)
        if actual!={'value':int(value),'flags':flags}:raise RuntimeError(f'曝光回读不一致：{actual}')
        return actual

    def set(self, property_id, value, flags=2, video=False):
        obj = self.video if video else self.camera
        checked(method(obj,4,c.c_long,c.c_long,c.c_long,c.c_long)(obj,property_id,int(value),flags),'Set control')
        return self.get(property_id, video)

    def settings(self):
        return {'identity':self.identity,'exposure':self.get(4),'focus':self.get(6),
                'video':{name:self.get(prop,True) for name,prop in [('brightness',0),('contrast',1),('saturation',3),('sharpness',4),('gamma',5),('white_balance',7),('gain',9)]}}

    def close(self):
        for name in ['video','camera','filter']:
            obj=getattr(self,name,None)
            if obj:release(obj);setattr(self,name,c.c_void_p())
        if getattr(self,'initialized',-1)>=0:self.ole.CoUninitialize();self.initialized=-1
