"""One native depth-pass call avoids reacquiring the GIL between GL commands.

The source is embedded so the existing Python source freezer also captures it.
Only system C++ and function pointers from the owned EGL context are needed;
there are no simulator, CUDA, window-system or OpenGL-header dependencies.
"""
import ctypes as C
import hashlib
from pathlib import Path
import subprocess
import tempfile
import threading


FUNCTIONS = (
    'eglBindAPI','eglMakeCurrent','eglGetError',
    'glBindFramebuffer','glViewport','glDisable','glEnable','glDepthFunc','glDepthMask',
    'glClearColor','glClearDepth','glClear','glUseProgram','glUniformMatrix3fv','glUniform2f',
    'glUniformMatrix4fv','glBindVertexArray','glDrawElements','glPixelStorei','glReadPixels','glGetError',
)

SOURCE = r'''
#include <stdint.h>
#include <time.h>
static double timestamp() {
    timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return double(t.tv_sec) + double(t.tv_nsec)*1e-9;
}
#define F(n,result,args) reinterpret_cast<result (*) args>(functions[n])
extern "C" int robot_depth_pass(void** functions, void* display, void* surface, void* context,
    uint32_t framebuffer, uint32_t program, int width, int height, const int* locations,
    const float* intrinsic, int links, const float* transforms, const uint32_t* vaos,
    const int* counts, float* pixels, double* times, uint32_t* error) {
    const double started=timestamp();
    if (!F(0,uint32_t,(uint32_t))(0x30A2)) { *error=F(2,uint32_t,())(); return 1; }
    if (!F(1,uint32_t,(void*,void*,void*,void*))(display,surface,surface,context)) {
        *error=F(2,uint32_t,())(); return 2;
    }
    F(3,void,(uint32_t,uint32_t))(0x8D40,framebuffer);
    F(4,void,(int,int,int,int))(0,0,width,height);
    const uint32_t disabled[]={0x0BE2,0x0BD0,0x0B44,0x0C11,0x809D};
    for (auto state:disabled) F(5,void,(uint32_t))(state);
    F(6,void,(uint32_t))(0x0B71); F(6,void,(uint32_t))(0x3000);
    F(7,void,(uint32_t))(0x0201); F(8,void,(uint8_t))(1);
    F(9,void,(float,float,float,float))(0,0,0,0);
    F(10,void,(double))(1.0); F(11,void,(uint32_t))(0x4000|0x0100);
    F(12,void,(uint32_t))(program);
    F(13,void,(int,int,uint8_t,const float*))(locations[0],1,0,intrinsic);
    F(14,void,(int,float,float))(locations[1],float(width),float(height));
    for (int i=0;i<links;++i) {
        F(15,void,(int,int,uint8_t,const float*))(locations[2],1,0,transforms+16*i);
        F(16,void,(uint32_t))(vaos[i]);
        F(17,void,(uint32_t,int,uint32_t,const void*))(0x0004,counts[i],0x1405,nullptr);
    }
    const double submitted=timestamp();
    F(18,void,(uint32_t,int))(0x0D05,1);
    F(19,void,(int,int,int,int,uint32_t,uint32_t,void*))(0,0,width,height,0x1903,0x1406,pixels);
    *error=F(20,uint32_t,())();
    const int gl_error=*error ? 3 : 0;
    const bool released=F(1,uint32_t,(void*,void*,void*,void*))(display,nullptr,nullptr,nullptr);
    times[0]=submitted-started; times[1]=timestamp()-submitted;
    if (!released) { *error=F(2,uint32_t,())(); return 4; }
    if (gl_error) return gl_error;
    return 0;
}
'''

_lock=threading.Lock()
_runtime=None
_library=None


def depth_pass():
    global _runtime,_library
    with _lock:
        if _library is None:
            runtime=tempfile.TemporaryDirectory(prefix='b1k-robot-depth-')
            directory=Path(runtime.name)
            (directory/'depth_pass.cc').write_text(SOURCE)
            try:
                subprocess.run(['g++','-std=c++11','-O2','-shared','-fPIC',
                    str(directory/'depth_pass.cc'),'-o',str(directory/'depth_pass.so')],
                    check=True,capture_output=True,text=True,timeout=30)
                library=C.CDLL(str(directory/'depth_pass.so'))
            except subprocess.CalledProcessError as error:
                runtime.cleanup()
                raise RuntimeError('Robot depth native pass compilation failed: '+error.stderr[-4000:]) from error
            except BaseException:
                runtime.cleanup()
                raise
            fn=library.robot_depth_pass
            fn.restype=C.c_int
            fn.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_void_p,C.c_void_p,
                C.c_uint,C.c_uint,C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_int,
                C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p]
            _runtime,_library=runtime,library
        return _library.robot_depth_pass,hashlib.sha256(SOURCE.encode()).hexdigest()
