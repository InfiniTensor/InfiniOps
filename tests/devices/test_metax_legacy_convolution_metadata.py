"""Host-only checks for MetaX legacy metadata ownership using a fake backend."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = r'''
#pragma once
#include <cstdint>
#include <vector>
namespace infini::ops {
struct Tensor {
 using Size=std::int64_t; using Stride=std::int64_t;
 std::vector<Size> values;
 std::size_t ndim() const {return values.size();}
 const std::vector<Size>& shape() const {return values;}
 const std::vector<Stride>& strides() const {return values;}
 Stride stride(std::size_t i) const {return values[i];}
};
}
'''
MAIN = r'''
#include "providers/metax/maca/convolution/legacy_metadata.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace infini::ops;
struct Fake {
 static constexpr int kSuccess=0,kMemcpyHostToDevice=1;
 static inline int mode=0,allocs=0,copies=0,frees=0;
 static inline std::vector<std::byte> memory;
 static int Malloc(void **p,std::size_t n) { ++allocs; memory.resize(n); *p=memory.data(); return mode==1 ? 1 : 0; }
 static int Memcpy(void *d,const void *s,std::size_t n,int direction) { ++copies; if(direction!=1) throw std::runtime_error("direction"); if(mode==2)return 1; std::memcpy(d,s,n); return 0; }
 static void Free(void *p) { if(p!=memory.data()) throw std::runtime_error("pointer"); ++frees; }
};
struct Input {
 std::size_t spatial_ndim=2; bool has_bias=true;
 std::vector<std::int64_t> input_shape{1,2,3},weight_shape{4,5},out_shape{6,7,8,9};
 std::vector<std::int64_t> input_strides{10,11,12},weight_strides{13,14},out_strides{15,16,17,18};
 std::vector<std::int64_t> bias_strides{19},padding{20,21,999},stride{22,23,999},dilation{24,25,999};
};
void require(bool v,const char *m) {if(!v)throw std::runtime_error(m);}
int main() {
 Input m;
 {
  metax::LegacyConvolutionMetadata<Fake> owner(m);
  const std::vector<std::int64_t> expected{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25};
  require(Fake::memory.size()==expected.size()*8 && std::memcmp(Fake::memory.data(),expected.data(),Fake::memory.size())==0,"packed bytes");
  auto v=owner.views();
  auto base=Fake::memory.data();
  require(reinterpret_cast<const std::byte*>(v.input_shape)==base && reinterpret_cast<const std::byte*>(v.weight_shape)==base+3*8 && reinterpret_cast<const std::byte*>(v.out_shape)==base+5*8 && reinterpret_cast<const std::byte*>(v.input_strides)==base+9*8 && reinterpret_cast<const std::byte*>(v.weight_strides)==base+12*8 && reinterpret_cast<const std::byte*>(v.out_strides)==base+14*8 && reinterpret_cast<const std::byte*>(v.bias_stride)==base+18*8 && reinterpret_cast<const std::byte*>(v.padding)==base+19*8 && reinterpret_cast<const std::byte*>(v.stride)==base+21*8 && reinterpret_cast<const std::byte*>(v.dilation)==base+23*8,"offsets");
  m.padding[0]=77; require(v.padding[0]==20,"snapshot changed");
  require(Fake::frees==0,"early free");
 }
 require(Fake::frees==1 && Fake::allocs==1 && Fake::copies==1,"success lifecycle");
 Fake::allocs=Fake::copies=Fake::frees=0; m.has_bias=false;
 { metax::LegacyConvolutionMetadata<Fake> owner(m); require(*owner.views().bias_stride==0,"absent bias stride"); }
 require(Fake::frees==1,"absent bias free");
 for(int mode=1;mode<=2;++mode) {
  Fake::mode=mode; Fake::allocs=Fake::copies=Fake::frees=0;
  try { metax::LegacyConvolutionMetadata<Fake> owner(m); throw std::runtime_error("missing failure"); }
  catch(const std::runtime_error &e) { require(std::string(e.what())==(mode==1 ? "CudaConv failed to allocate device metadata" : "CudaConv failed to upload device metadata"),"message"); }
  require(Fake::allocs==1 && Fake::frees==1 && Fake::copies==(mode==1 ? 0 : 1),"failure cleanup");
 }
 std::cout<<"PASS metadata bytes, offsets, frozen views, two failures\n";
}
'''


@unittest.skipUnless((ROOT / "providers/metax/maca/convolution").is_dir(), "providers/metax/maca/convolution omitted from source tree")
class MetaXLegacyConvolution(unittest.TestCase):
    def test_real_owner_with_fake_backend(self):
        compiler=os.environ.get('CXX') or shutil.which('g++') or shutil.which('clang++')
        if not compiler: self.skipTest('C++17 compiler not found')
        with tempfile.TemporaryDirectory() as directory:
            tmp=Path(directory)
            runtime=tmp/'infini/ops/runtime.h'; runtime.parent.mkdir(parents=True); runtime.write_text(RUNTIME)
            for name in ('providers/metax/maca/convolution/legacy_metadata.h','providers/common/cuda_style/convolution/metadata.h'):
                dest=tmp/name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(ROOT/name,dest)
            (tmp/'main.cc').write_text(MAIN)
            exe=tmp/'test.exe'
            build=subprocess.run([compiler,'-std=c++17','-pedantic-errors','-I',str(tmp),str(tmp/'main.cc'),'-o',str(exe)],capture_output=True,text=True)
            self.assertEqual(build.returncode,0,build.stdout+build.stderr)
            run=subprocess.run([str(exe)],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            self.assertIn('PASS metadata bytes',run.stdout)


if __name__ == '__main__':
    unittest.main()
