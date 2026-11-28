"""Headless GPU rasterization of public URDF meshes, independent of the simulator.

Only mesh vertices, per-link camera transforms and the optical calibration enter
this module. EGL device selection is checked against the requested physical GPU's
PCI address; EGL enumeration order is never treated as a physical GPU index.

EGL entry points follow the Khronos EXT_platform_device / EXT_device_query specs:
https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_platform_device.txt
"""
from __future__ import annotations

import ctypes as C
import ctypes.util
from contextlib import contextmanager
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
from mobilerua.perception.mapping.common.torch_voxel_map import gpu_selector_for_physical


def _pci(value):
    domain, bus, slot = value.strip().lower().split(':')
    return f'{int(domain,16):04x}:{int(bus,16):02x}:{slot}'


def _physical_gpu(index):
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
        raise ValueError('EGL renderer requires an explicit nonnegative physical GPU index')
    selector = gpu_selector_for_physical(index)
    result = subprocess.run(['nvidia-smi', '--id='+selector,
        '--query-gpu=pci.bus_id,uuid', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=10)
    rows = [line for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError('Physical GPU selection did not resolve to exactly one device')
    pci, uuid = rows[0].split(',')
    if selector.startswith('GPU-') and uuid.strip() != selector:
        raise ValueError('EGL query GPU identity differs from managed allocation')
    return {'physical_gpu_index': int(index), 'pci_bus_id': _pci(pci), 'gpu_uuid': uuid.strip()}


class _EGL:
    """Small ctypes binding; no PyOpenGL, CUDA context or simulator dependency."""
    def __init__(self):
        name = ctypes.util.find_library('EGL')
        if not name:
            raise RuntimeError('libEGL is required for GPU robot depth rendering')
        self.lib = C.CDLL(name)
        self.lib.eglGetProcAddress.argtypes = [C.c_char_p]
        self.lib.eglGetProcAddress.restype = C.c_void_p
        self._functions = {}
        for name, result, args in [
            ('eglGetError', C.c_uint, []),
            ('eglQueryDevicesEXT', C.c_uint, [C.c_int,C.POINTER(C.c_void_p),C.POINTER(C.c_int)]),
            ('eglQueryDeviceStringEXT', C.c_char_p, [C.c_void_p,C.c_int]),
            ('eglGetPlatformDisplayEXT', C.c_void_p, [C.c_uint,C.c_void_p,C.POINTER(C.c_int)]),
            ('eglInitialize', C.c_uint, [C.c_void_p,C.POINTER(C.c_int),C.POINTER(C.c_int)]),
            ('eglBindAPI', C.c_uint, [C.c_uint]),
            ('eglChooseConfig', C.c_uint, [C.c_void_p,C.POINTER(C.c_int),C.POINTER(C.c_void_p),C.c_int,C.POINTER(C.c_int)]),
            ('eglCreateContext', C.c_void_p, [C.c_void_p,C.c_void_p,C.c_void_p,C.POINTER(C.c_int)]),
            ('eglCreatePbufferSurface', C.c_void_p, [C.c_void_p,C.c_void_p,C.POINTER(C.c_int)]),
            ('eglMakeCurrent', C.c_uint, [C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p]),
            ('eglDestroySurface', C.c_uint, [C.c_void_p,C.c_void_p]),
            ('eglDestroyContext', C.c_uint, [C.c_void_p,C.c_void_p]),
            ('eglTerminate', C.c_uint, [C.c_void_p]),
        ]:
            setattr(self, name, self.function(name,result,args))

    def function(self, name, result, args):
        if name in self._functions:
            return self._functions[name]
        address = self.lib.eglGetProcAddress(name.encode())
        if address:
            fn = C.CFUNCTYPE(result,*args)(address)
        else:
            fn = getattr(self.lib,name)
            fn.restype,fn.argtypes = result,args
        self._functions[name] = fn
        return fn

    def check(self, result, operation):
        if not result:
            raise RuntimeError(f'{operation} failed: EGL error 0x{self.eglGetError():04x}')
        return result


_display_lock = threading.RLock()
_displays = {}


def _acquire_display(egl, gpu):
    count = C.c_int()
    egl.check(egl.eglQueryDevicesEXT(0,None,C.byref(count)), 'eglQueryDevicesEXT')
    devices = (C.c_void_p*count.value)()
    egl.check(egl.eglQueryDevicesEXT(count.value,devices,C.byref(count)), 'eglQueryDevicesEXT')
    chosen = None
    for ordinal,device in enumerate(devices):
        extensions = (egl.eglQueryDeviceStringEXT(device,0x3055) or b'').decode()
        for extension,token in [('EGL_EXT_device_drm_render_node',0x3377),('EGL_EXT_device_drm',0x3233)]:
            if extension not in extensions.split():
                continue
            node = egl.eglQueryDeviceStringEXT(device,token)
            if not node:
                continue
            node = node.decode()
            sys_device = Path('/sys/class/drm')/Path(node).name/'device'
            if sys_device.exists() and _pci(sys_device.resolve().name) == gpu['pci_bus_id']:
                chosen = device
                gpu.update(egl_device_ordinal=ordinal,drm_node=node,
                    verified_device_selection='physical nvidia-smi PCI == EGL DRM sysfs PCI')
                break
        if chosen is not None:
            break
    if chosen is None:
        raise RuntimeError('No EGL device matches requested physical GPU PCI '+gpu['pci_bus_id'])
    with _display_lock:
        key = gpu['pci_bus_id']
        if key not in _displays:
            attributes = (C.c_int*1)(0x3038)
            display = egl.check(egl.eglGetPlatformDisplayEXT(0x313F,chosen,attributes),'eglGetPlatformDisplayEXT')
            major,minor = C.c_int(),C.c_int()
            egl.check(egl.eglInitialize(display,C.byref(major),C.byref(minor)),'eglInitialize')
            _displays[key] = [display,0]
        _displays[key][1] += 1
        return _displays[key][0]


_VERTEX = b'''#version 330 core
layout(location=0) in vec3 position;
uniform mat4 camera_from_link;
uniform mat3 intrinsic;
uniform vec2 image_size;
out float optical_z;
void main() {
    vec3 camera = (camera_from_link * vec4(position,1.0)).xyz;
    vec3 pixel = intrinsic * camera;
    // OpenCV integer pixel centers -> GL half-integer centers. Readback flips Y.
    gl_Position = vec4(2.0*pixel.x/image_size.x + (1.0/image_size.x-1.0)*pixel.z,
                      -2.0*pixel.y/image_size.y + (1.0-1.0/image_size.y)*pixel.z,
                      0.0,pixel.z);
    // Preserve near hits for the caller's original 3cm rejection rule.
    gl_ClipDistance[0] = camera.z - 0.00000001;
    optical_z = camera.z;
}
'''

_FRAGMENT = b'''#version 330 core
in float optical_z;
layout(location=0) out float linear_depth;
void main() {
    if (optical_z <= 0.00000001) discard;
    // Monotone optical Z keeps the closest triangle, including general full K.
    gl_FragDepth = optical_z / (1.0+optical_z);
    linear_depth = optical_z;
}
'''


class RobotDepthRenderer:
    """Persistent mesh buffers; one depth pass and synchronous float readback.

    Normal mapping reuses one capture thread to retain the driver's thread-local
    state. Releasing after each call also permits explicit calls and shutdown
    from another thread under the render lock.
    """
    def __init__(self, meshes, *, gpu_index):
        self._lock = threading.RLock()
        self._closed = False
        self._display = self._surface = self._context = None
        self._meshes = {}
        self._size = None
        self._framebuffer = self._texture = self._depthbuffer = self._program = 0
        self.metadata = _physical_gpu(gpu_index)
        started = time.perf_counter()
        self._egl = _EGL()
        try:
            self._display = _acquire_display(self._egl,self.metadata)
            egl = self._egl
            egl.check(egl.eglBindAPI(0x30A2),'eglBindAPI(OpenGL)')
            attributes = (C.c_int*13)(0x3033,1,0x3040,8,0x3024,8,0x3023,8,0x3022,8,0x3025,24,0x3038)
            config,count = C.c_void_p(),C.c_int()
            egl.check(egl.eglChooseConfig(self._display,attributes,C.byref(config),1,C.byref(count)),'eglChooseConfig')
            if not count.value:
                raise RuntimeError('EGL device has no OpenGL pbuffer config')
            attributes = (C.c_int*7)(0x3098,3,0x30FB,3,0x30FD,1,0x3038)
            self._context = egl.check(egl.eglCreateContext(self._display,config,None,attributes),'eglCreateContext')
            attributes = (C.c_int*5)(0x3057,1,0x3056,1,0x3038)
            self._surface = egl.check(egl.eglCreatePbufferSurface(self._display,config,attributes),'eglCreatePbufferSurface')
            with self._current():
                self._bind_gl()
                self.metadata.update(gl_vendor=self.glGetString(0x1F00).decode(),
                    gl_renderer=self.glGetString(0x1F01).decode(),gl_version=self.glGetString(0x1F02).decode())
                if any(s in self.metadata['gl_renderer'].lower() for s in ('llvmpipe','softpipe','software')):
                    raise RuntimeError('Software OpenGL is not an accepted GPU renderer')
                self._program = self._make_program()
                self._locations = {name:self.glGetUniformLocation(self._program,name.encode())
                    for name in ('camera_from_link','intrinsic','image_size')}
                if any(value<0 for value in self._locations.values()):
                    raise RuntimeError('Robot depth shader uniforms missing')
                from mobilerua.perception.b1k.common.robot_depth_native import FUNCTIONS, depth_pass
                self._depth_pass,source_hash=depth_pass()
                self._native_functions=(C.c_void_p*len(FUNCTIONS))(*[
                    C.cast(getattr(self._egl if name.startswith('egl') else self,name),C.c_void_p).value
                    for name in FUNCTIONS])
                self._native_locations=np.array([self._locations[name] for name in
                    ('intrinsic','image_size','camera_from_link')],dtype=np.int32)
                self.metadata.update(native_submission='one GIL-released EGL/draw/readback/release call',
                    native_submission_source_sha256=source_hash)
                for name,vertices,faces in meshes:
                    vertices=np.asarray(vertices)
                    faces=np.asarray(faces)
                    if (vertices.ndim!=2 or vertices.shape[1]!=3 or not len(vertices)
                            or not np.isfinite(vertices).all() or faces.ndim!=2 or faces.shape[1]!=3
                            or not len(faces) or not np.issubdtype(faces.dtype,np.integer)
                            or faces.min()<0 or faces.max()>=len(vertices) or name in self._meshes):
                        raise ValueError('Expected unique named finite vertices and valid triangle indices')
                    vertices = np.ascontiguousarray(vertices,dtype=np.float32)
                    faces = np.ascontiguousarray(faces,dtype=np.uint32)
                    vao,vbo,ebo = C.c_uint(),C.c_uint(),C.c_uint()
                    self.glGenVertexArrays(1,C.byref(vao));self.glBindVertexArray(vao)
                    self.glGenBuffers(1,C.byref(vbo));self.glBindBuffer(0x8892,vbo)
                    self.glBufferData(0x8892,vertices.nbytes,vertices.ctypes.data,0x88E4)
                    self.glGenBuffers(1,C.byref(ebo));self.glBindBuffer(0x8893,ebo)
                    self.glBufferData(0x8893,faces.nbytes,faces.ctypes.data,0x88E4)
                    self.glEnableVertexAttribArray(0);self.glVertexAttribPointer(0,3,0x1406,0,0,None)
                    self._meshes[name] = (vao.value,vbo.value,ebo.value,faces.size)
                self._check_gl('mesh upload')
            self.metadata.update(mesh_buffers_uploaded_once=True,
                depth_convention='metres along original camera optical Z; integer OpenCV pixel centers',
                scene_inputs='public URDF visual meshes + same-capture joint FK and camera calibration only',
                initialization_seconds=time.perf_counter()-started)
        except BaseException:
            self.close()
            raise

    @contextmanager
    def _current(self):
        egl = self._egl
        # EGL's bound API is thread-local, as is the current context.
        egl.check(egl.eglBindAPI(0x30A2),'eglBindAPI(OpenGL)')
        egl.check(egl.eglMakeCurrent(self._display,self._surface,self._surface,self._context),'eglMakeCurrent')
        try:
            yield
        finally:
            egl.check(egl.eglMakeCurrent(self._display,None,None,None),'eglMakeCurrent(release)')

    def _bind_gl(self):
        U,I,F,P = C.c_uint,C.c_int,C.c_float,C.c_void_p
        definitions = [
            ('glGetString',C.c_char_p,[U]),('glGetError',U,[]),
            ('glCreateShader',U,[U]),('glShaderSource',None,[U,I,C.POINTER(C.c_char_p),C.POINTER(I)]),
            ('glCompileShader',None,[U]),('glGetShaderiv',None,[U,U,C.POINTER(I)]),
            ('glGetShaderInfoLog',None,[U,I,C.POINTER(I),P]),('glDeleteShader',None,[U]),
            ('glCreateProgram',U,[]),('glAttachShader',None,[U,U]),('glLinkProgram',None,[U]),
            ('glGetProgramiv',None,[U,U,C.POINTER(I)]),('glGetProgramInfoLog',None,[U,I,C.POINTER(I),P]),
            ('glDeleteProgram',None,[U]),('glUseProgram',None,[U]),
            ('glGetUniformLocation',I,[U,C.c_char_p]),('glUniformMatrix4fv',None,[I,I,C.c_ubyte,P]),
            ('glUniformMatrix3fv',None,[I,I,C.c_ubyte,P]),('glUniform2f',None,[I,F,F]),
            ('glGenVertexArrays',None,[I,C.POINTER(U)]),('glBindVertexArray',None,[U]),
            ('glDeleteVertexArrays',None,[I,C.POINTER(U)]),('glGenBuffers',None,[I,C.POINTER(U)]),
            ('glBindBuffer',None,[U,U]),('glBufferData',None,[U,C.c_ssize_t,P,U]),
            ('glDeleteBuffers',None,[I,C.POINTER(U)]),('glEnableVertexAttribArray',None,[U]),
            ('glVertexAttribPointer',None,[U,I,U,C.c_ubyte,I,P]),('glDrawElements',None,[U,I,U,P]),
            ('glGenFramebuffers',None,[I,C.POINTER(U)]),('glBindFramebuffer',None,[U,U]),
            ('glDeleteFramebuffers',None,[I,C.POINTER(U)]),('glCheckFramebufferStatus',U,[U]),
            ('glGenTextures',None,[I,C.POINTER(U)]),('glBindTexture',None,[U,U]),
            ('glTexImage2D',None,[U,I,I,I,I,I,U,U,P]),('glTexParameteri',None,[U,U,I]),
            ('glDeleteTextures',None,[I,C.POINTER(U)]),('glFramebufferTexture2D',None,[U,U,U,U,I]),
            ('glGenRenderbuffers',None,[I,C.POINTER(U)]),('glBindRenderbuffer',None,[U,U]),
            ('glRenderbufferStorage',None,[U,U,I,I]),('glFramebufferRenderbuffer',None,[U,U,U,U]),
            ('glDeleteRenderbuffers',None,[I,C.POINTER(U)]),('glDrawBuffer',None,[U]),('glReadBuffer',None,[U]),
            ('glViewport',None,[I,I,I,I]),('glEnable',None,[U]),('glDisable',None,[U]),
            ('glDepthFunc',None,[U]),('glDepthMask',None,[C.c_ubyte]),
            ('glClearColor',None,[F,F,F,F]),('glClearDepth',None,[C.c_double]),('glClear',None,[U]),
            ('glPixelStorei',None,[U,I]),('glReadPixels',None,[I,I,I,I,U,U,P]),
        ]
        for name,result,args in definitions:
            setattr(self,name,self._egl.function(name,result,args))

    def _check_gl(self, operation):
        error = self.glGetError()
        if error:
            raise RuntimeError(f'{operation}: OpenGL error 0x{error:04x}')

    def _make_program(self):
        shaders = []
        program = 0
        try:
            for kind,source in [(0x8B31,_VERTEX),(0x8B30,_FRAGMENT)]:
                shader = self.glCreateShader(kind);shaders.append(shader)
                self.glShaderSource(shader,1,C.byref(C.c_char_p(source)),None)
                self.glCompileShader(shader)
                status = C.c_int();self.glGetShaderiv(shader,0x8B81,C.byref(status))
                if not status.value:
                    log = C.create_string_buffer(4096);self.glGetShaderInfoLog(shader,len(log),None,log)
                    raise RuntimeError('Robot depth shader compile: '+log.value.decode())
            program = self.glCreateProgram()
            for shader in shaders:self.glAttachShader(program,shader)
            self.glLinkProgram(program)
            status = C.c_int();self.glGetProgramiv(program,0x8B82,C.byref(status))
            if not status.value:
                log=C.create_string_buffer(4096);self.glGetProgramInfoLog(program,len(log),None,log)
                raise RuntimeError('Robot depth shader link: '+log.value.decode())
            return program
        except BaseException:
            if program:self.glDeleteProgram(program)
            raise
        finally:
            for shader in shaders:self.glDeleteShader(shader)

    def _resize(self, shape):
        if self._size == shape:
            return
        self._delete_target()
        h,w=shape
        value=C.c_uint();self.glGenFramebuffers(1,C.byref(value));self._framebuffer=value.value
        self.glBindFramebuffer(0x8D40,self._framebuffer)
        self.glGenTextures(1,C.byref(value));self._texture=value.value
        self.glBindTexture(0x0DE1,self._texture)
        self.glTexParameteri(0x0DE1,0x2801,0x2600);self.glTexParameteri(0x0DE1,0x2800,0x2600)
        self.glTexImage2D(0x0DE1,0,0x822E,w,h,0,0x1903,0x1406,None)
        self.glFramebufferTexture2D(0x8D40,0x8CE0,0x0DE1,self._texture,0)
        self.glGenRenderbuffers(1,C.byref(value));self._depthbuffer=value.value
        self.glBindRenderbuffer(0x8D41,self._depthbuffer)
        self.glRenderbufferStorage(0x8D41,0x8CAC,w,h)
        self.glFramebufferRenderbuffer(0x8D40,0x8D00,0x8D41,self._depthbuffer)
        self.glDrawBuffer(0x8CE0);self.glReadBuffer(0x8CE0)
        if self.glCheckFramebufferStatus(0x8D40) != 0x8CD5:
            raise RuntimeError('Robot depth framebuffer is incomplete')
        self._size = shape

    def render(self, active_links, intrinsic, shape):
        """active_links: iterable of (public URDF link name, camera_from_link)."""
        with self._lock:
            if self._closed:
                raise RuntimeError('Robot depth renderer is closed')
            h,w=map(int,shape)
            if min(h,w)<=0:
                raise ValueError('Depth target dimensions must be positive')
            intrinsic=np.asarray(intrinsic,dtype=np.float32)
            if intrinsic.shape!=(3,3) or not np.isfinite(intrinsic).all():
                raise ValueError('Expected a finite 3x3 optical intrinsic')
            active_links=list(active_links)
            for name,transform in active_links:
                transform=np.asarray(transform)
                if (name not in self._meshes or transform.shape!=(4,4)
                        or not np.isfinite(transform).all()):
                    raise ValueError('Expected known link names and finite 4x4 transforms')
            started=time.perf_counter()
            if self._size!=(h,w):
                with self._current():self._resize((h,w))
            k=np.ascontiguousarray(intrinsic.T)
            transforms=np.ascontiguousarray([np.asarray(tf,dtype=np.float32).T for _,tf in active_links],dtype=np.float32)
            vaos=np.array([self._meshes[name][0] for name,_ in active_links],dtype=np.uint32)
            counts=np.array([self._meshes[name][3] for name,_ in active_links],dtype=np.int32)
            raw=np.empty((h,w),dtype=np.float32);times=np.zeros(2,dtype=np.float64);error=C.c_uint()
            # CDLL releases the GIL for the entire native pass, including GPU
            # readback, rather than acquiring it again for every tiny GL call.
            stage=self._depth_pass(self._native_functions,self._display,self._surface,self._context,
                self._framebuffer,self._program,w,h,self._native_locations.ctypes.data,k.ctypes.data,
                len(active_links),transforms.ctypes.data,vaos.ctypes.data,counts.ctypes.data,
                raw.ctypes.data,times.ctypes.data,C.byref(error))
            if stage:
                raise RuntimeError(f'GPU robot depth pass stage {stage}: error 0x{error.value:04x}')
            depth=raw[::-1].copy();depth[depth<=0]=np.inf
            self.last_timing={'render_submit_seconds':float(times[0]),
                'readback_and_finish_seconds':float(times[1]),
                'native_pass_seconds':float(times.sum()),
                'render_including_readback_seconds':time.perf_counter()-started}
            return depth

    def _delete_target(self):
        for attribute,function in [('_framebuffer','glDeleteFramebuffers'),('_texture','glDeleteTextures'),('_depthbuffer','glDeleteRenderbuffers')]:
            value=getattr(self,attribute,0)
            if value:getattr(self,function)(1,C.byref(C.c_uint(value)))
            setattr(self,attribute,0)
        self._size=None

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed=True
            egl=getattr(self,'_egl',None)
            if egl is None or not self._display:
                return
            try:
                if self._context and self._surface:
                    with self._current():
                        if hasattr(self,'glDeleteFramebuffers'):
                            self._delete_target()
                            for vao,vbo,ebo,_ in self._meshes.values():
                                self.glDeleteVertexArrays(1,C.byref(C.c_uint(vao)))
                                self.glDeleteBuffers(2,(C.c_uint*2)(vbo,ebo))
                            if self._program:self.glDeleteProgram(self._program)
            finally:
                if self._surface:egl.eglDestroySurface(self._display,self._surface)
                if self._context:egl.eglDestroyContext(self._display,self._context)
                with _display_lock:
                    key=self.metadata['pci_bus_id']
                    _displays[key][1]-=1
                    if not _displays[key][1]:
                        egl.eglTerminate(self._display)
                        del _displays[key]
                self._display=self._surface=self._context=None
