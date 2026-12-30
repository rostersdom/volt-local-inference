#!/usr/bin/env python3
"""Volt portability/manifest regression gate under fresh synthetic HOME/XDG.

No native runtime is invoked, no existing HOME config/history is used, and
check-config is called only with structurally missing or invalid manifests.
All fixture artifacts are tiny and erased with their temporary directory.
"""
from pathlib import Path
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
def isolated_env(base):
    e={k:v for k,v in os.environ.items()
       if not k.startswith(("VOLT_","INKLING_","LLAMA_","GGML_","OMP_","GOMP_","PYTHON","XDG_"))
       and k not in ("HOME","USERPROFILE","LD_PRELOAD","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES",
                     "HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","NO_PROXY","http_proxy","https_proxy","all_proxy","no_proxy")}
    paths={"HOME":base/"home","XDG_CONFIG_HOME":base/"config","XDG_DATA_HOME":base/"data",
           "XDG_CACHE_HOME":base/"cache","XDG_RUNTIME_DIR":base/"run","XDG_STATE_HOME":base/"state"}
    for k,p in paths.items():
        p.mkdir(mode=0o700,parents=True,exist_ok=True)
        e[k]=str(p)
    e["PYTHONDONTWRITEBYTECODE"]="1"
    e["NO_PROXY"]="localhost,127.0.0.1"
    return e

class PortableManifestQA(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="volt-portable-",dir=ROOT/"tests")
        self.base=Path(self.temp.name)
        self.env=isolated_env(self.base)
        self.runtime=self.base/"fixture";self.runtime.mkdir(mode=0o700)
        backend=self.runtime/"backend";backend.mkdir()
        cuda=self.runtime/"cuda";cuda.mkdir()
        # Synthetic, nonfunctional placeholders. They are never executed.
        for filename in ("llama-server","libggml-base.so.1","libllama-common.so.1","libllama.so.1",
                         "libllama-server-impl.so","libggml-cpu-icelake.so","libggml-cuda.so"):
            (backend/filename).write_bytes(b"synthetic-test-only")
        (backend/"llama-server").chmod(0o700)
        for filename in ("libcudart.so","libcublas.so","libcublasLt.so","libcudart.so.13","libcublas.so.13","libcublasLt.so.13"):
            (cuda/filename).write_bytes(b"synthetic-test-only")
        model=self.runtime/"target.gguf";model.write_bytes(b"GGUFsynthetic")
        assistant=self.runtime/"assistant.gguf";assistant.write_bytes(b"GGUFsynthetic")
        stable=self.runtime/"stable.so";stable.write_bytes(b"synthetic-test-only")
        self.manifest={"schema_version":1,"backend_dir":str(backend),"cuda_lib_dir":str(cuda),
                       "model_path":str(model),"assistant_path":str(assistant),"native_modules":{"stable":str(stable)}}
        self.config=Path(self.env["XDG_CONFIG_HOME"])/"volt"/"runtime.json"
        self.config.parent.mkdir(mode=0o700)
    def tearDown(self):
        self.temp.cleanup()
    def write(self,manifest=None,mode=0o600,path=None):
        p=path or self.config
        p.write_text(json.dumps(self.manifest if manifest is None else manifest))
        p.chmod(mode)
        return p
    def child(self,code,*args):
        return subprocess.run([sys.executable,"-B","-c",code,*map(str,args)],
                              cwd=ROOT,env=self.env,capture_output=True,text=True,timeout=20)
    def assertChildOK(self,r,what):
        # Do not echo source, absolute paths, private manifest values or tokens.
        self.assertEqual(r.returncode,0,f"{what}; subprocess failed ({r.returncode})")
    def mustReject(self,p,why):
        code="""import sys,volt_config as cfg
try:
    cfg.load_runtime(sys.argv[1])
except Exception:
    print('REJECTED')
else:
    raise AssertionError('invalid manifest accepted')
"""
        r=self.child(code,p)
        self.assertChildOK(r,why)
        self.assertIn("REJECTED",r.stdout)
    def test_import_without_runtime_and_missing_manifest_fails_closed(self):
        r=self.child("""import volt_config as cfg
assert cfg.DEFAULT['max_tokens']==2048
assert cfg.DEFAULT['context']==4096
assert callable(cfg.load_runtime) and callable(cfg.configure_runtime)
print('IMPORT_OK')
""")
        self.assertChildOK(r,"Import without any configured model must not depend on original user repo")
        self.assertIn("IMPORT_OK",r.stdout)
        self.assertFalse(self.config.exists())
        self.mustReject(self.config,"Missing runtime manifest")
        r=subprocess.run([sys.executable,"-B",str(ROOT/"volt.py"),"--check-config"],
                         cwd=ROOT,env=self.env,capture_output=True,text=True,timeout=15)
        self.assertNotEqual(r.returncode,0,"Missing default XDG manifest must fail check-config")
    def test_structural_valid_manifest(self):
        p=self.write()
        r=self.child("""import sys,volt_config as cfg
result=cfg.load_runtime(sys.argv[1])
assert result is not None
print('STRUCTURAL_OK')
""",p)
        self.assertChildOK(r,"Tiny safe fixture should pass structural loading (not hash verification)")
        self.assertIn("STRUCTURAL_OK",r.stdout)
    def test_manifest_strict_schema(self):
        for label,mutate in (
            ("schema_version bool",lambda d:d.update(schema_version=True)),
            ("schema_version unsupported",lambda d:d.update(schema_version=9)),
            ("missing required model",lambda d:d.pop("model_path")),
            ("unknown key/API secret",lambda d:d.update(api_key="mock-key")),
            ("arbitrary native launch flags",lambda d:d.update(argv=["--host","0.0.0.0"])),
            ("unknown module",lambda d:d["native_modules"].update(bogus=d["native_modules"]["stable"])),
            ("quality preload forbidden",lambda d:d["native_modules"].update(quality=d["native_modules"]["stable"])),
            ("native_modules wrong type",lambda d:d.update(native_modules=[])),
            ("path wrong type",lambda d:d.update(backend_dir=1)),
        ):
            with self.subTest(case=label):
                data=copy.deepcopy(self.manifest);mutate(data)
                self.mustReject(self.write(data),label)
    def test_no_remote_or_relative_paths(self):
        fields=("backend_dir","cuda_lib_dir","model_path","assistant_path")
        for field in fields:
            for value in ("https://remote.invalid/resource","file:///tmp/remote","./relative","~/not-expanded","../escape","/invalid\x00path"):
                with self.subTest(field=field,kind=value.split(":")[0].split("/")[0]):
                    data=copy.deepcopy(self.manifest);data[field]=value
                    self.mustReject(self.write(data),f"{field} must be a usable absolute local path")
        for value in ("https://remote.invalid/module","relative/module.so","file:///tmp/module"):
            data=copy.deepcopy(self.manifest);data["native_modules"]["stable"]=value
            self.mustReject(self.write(data),"Module must not be a remote URL/relative path")
    def test_manifest_file_permissions_and_symlink(self):
        p=self.write(mode=0o660);self.mustReject(p,"Group-writable runtime manifest")
        p=self.write(mode=0o606);self.mustReject(p,"World-writable runtime manifest")
        self.write(mode=0o600)
        target=self.config.with_name("link.json")
        target.symlink_to(self.config)
        self.mustReject(target,"Manifest itself must not be a symlink")
    def test_non_object_and_duplicate_keys(self):
        p=self.config
        for contents in ("null","[]","not JSON","{","{"+'"schema_version":1,"schema_version":9'+"}"):
            p.write_text(contents);p.chmod(0o600)
            self.mustReject(p,"Malformed manifest must fail closed")
        # A conflicting duplicate of an otherwise valid field must not silently win.
        raw=json.dumps(self.manifest)
        raw=raw[:-1]+', "schema_version": 1}'
        p.write_text(raw);p.chmod(0o600)
        self.mustReject(p,"Duplicate JSON keys should not be accepted")
    def test_check_config_invalid_does_not_start_native_backend(self):
        data=copy.deepcopy(self.manifest)
        data["model_path"]="https://never-connect.invalid/a.gguf"
        p=self.write(data)
        r=subprocess.run([sys.executable,"-B",str(ROOT/"volt.py"),"--check-config","--config",str(p)],
                         cwd=ROOT,env=self.env,capture_output=True,text=True,timeout=15)
        self.assertNotEqual(r.returncode,0,"Invalid manifest may not be marked verified")
        # No model process is requested; only check-config has been run.
        self.assertFalse(any((Path(self.env["XDG_DATA_HOME"])/"volt").glob("logs/backend-*.log")),
                         "check-config must not create model backend logs")

if __name__=="__main__":
    unittest.main(verbosity=2)
