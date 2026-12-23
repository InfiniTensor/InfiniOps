"""Host protocol test of real MetaX handle policy; no mcBLAS or device."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
MOCK = r'''
#pragma once
using mcblasHandle_t = void*;
using mcblasStatus_t = int;
constexpr int MCBLAS_STATUS_SUCCESS = 0;
int mcblasCreate(mcblasHandle_t*);
int mcblasDestroy(mcblasHandle_t);
'''
MAIN = r'''
#include "legacy_handle.h"
#include <iostream>
#include <stdexcept>
#include <string>
int calls=0, destroys=0, mode=0;
int first, second;
int mcblasCreate(mcblasHandle_t *out) {
 ++calls;
 if (calls==1 && mode==1) { *out=&first; return 17; }
 if (calls==1 && mode==2) { *out=nullptr; return 0; }
 *out=&second; return 0;
}
int mcblasDestroy(mcblasHandle_t handle) {
 if (handle!=&first) throw std::runtime_error("unexpected destroy");
 ++destroys; return 0;
}
void require(bool yes,const char* msg) { if(!yes) throw std::runtime_error(msg); }
int main(int argc,char**argv) {
 mode=argc>1 ? std::stoi(argv[1]) : 0;
 if(mode) {
  try { (void)infini::ops::metax::legacy_gemm_handle(); throw std::runtime_error("missing error"); }
  catch(const std::runtime_error& e) {
   require(std::string(e.what())==(mode==1 ? "creating GEMM BLAS handle failed: 17" : "creating GEMM BLAS handle failed: 0"),"error text");
  }
  require(destroys==(mode==1 ? 1 : 0),"partial cleanup");
 }
 auto a=infini::ops::metax::legacy_gemm_handle();
 auto b=infini::ops::metax::legacy_gemm_handle();
 require(a==&second && b==a,"handle not reused");
 require(calls==(mode ? 2 : 1),"unexpected create count");
 require(destroys==(mode==1 ? 1 : 0),"unexpected successful destroy");
 std::cout << "PASS scenario " << mode << '\n';
}
'''


@unittest.skipUnless((ROOT / "providers/metax/maca/gemm").is_dir(), "providers/metax/maca/gemm omitted from source tree")
class LegacyGemmHandle(unittest.TestCase):
    def test_handle_creation_cleanup_and_retry(self):
        compiler = os.environ.get('CXX') or shutil.which('g++') or shutil.which('clang++')
        if not compiler:
            self.skipTest('C++17 compiler not found')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'mcblas').mkdir()
            (root/'mcblas/mcblas.h').write_text(MOCK)
            shutil.copyfile(ROOT/'providers/metax/maca/gemm/legacy_handle.h',root/'legacy_handle.h')
            (root/'main.cc').write_text(MAIN)
            exe=root/'test.exe'
            build=subprocess.run([compiler,'-std=c++17','-pedantic-errors','-I',str(root),str(root/'main.cc'),'-o',str(exe)],capture_output=True,text=True)
            self.assertEqual(build.returncode,0,build.stdout+build.stderr)
            for mode in range(3):
                with self.subTest(mode=mode):
                    run=subprocess.run([str(exe),str(mode)],capture_output=True,text=True)
                    self.assertEqual(run.returncode,0,run.stdout+run.stderr)
                    self.assertIn('PASS scenario '+str(mode),run.stdout)


if __name__ == '__main__':
    unittest.main()
