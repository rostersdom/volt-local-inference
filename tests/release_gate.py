#!/usr/bin/env python3
"""Read-only release artifact audit. Never reads private state or starts a process."""
from pathlib import Path
import re
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
# Private/runtime artifacts are rejected by path alone, not opened.
PRIVATE_DIRS={".git","__pycache__",".venv","venv","data","evidence","logs","chats","cache","node_modules","outputs","backup","backups"}
PRIVATE_FILES={"runtime.json","settings.json","history.json",".env",".studio-instance.lock",".volt-instance.lock"}
BINARY_SUFFIXES={".gguf",".safetensors",".basalt",".onnx",".pt",".pth",".pkl",".pickle",".bin",".so",".dll",".dylib",".exe",".a",".o",".pyc",".key",".pem",".p12",".log"}
SOURCE_SUFFIXES={".py",".js",".css",".html",".json",".md",".txt",".toml",".yaml",".yml",".sh",".svg",".gitignore"}
# Detect actual absolute personal paths without putting one in the public tests.
PERSONAL=re.compile(r"(?<![A-Za-z0-9])/(?:home|Users)/[A-Za-z0-9][A-Za-z0-9_.-]+(?:/|(?=['\x22\s]))")
WINDOWS_PERSONAL=re.compile(r"[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/][A-Za-z0-9][A-Za-z0-9_.-]+[\\/]",re.I)
SECRET_LITERAL=re.compile(r"""(?i)(?:api[_-]?key|access[_-]?token|password|bearer)[\s:=\x22']{1,8}([A-Za-z0-9_\-]{24,})""")
REMOTE_WEB=re.compile(r"""(?i)(?:src|href)\s*=\s*['\x22](?:https?:)?//|\bfetch\(\s*['\x22]https?://|@import\s+(?:url\()?\s*['\x22]?https?://|url\(\s*['\x22]?(?:https?:)?//""")

def inspect_tree(root):
    findings=[];sources=[]
    def walk(folder):
        for p in sorted(folder.iterdir()):
            rel=p.relative_to(root)
            if p.is_symlink():
                findings.append(f"symlink: {rel}")
                continue
            if p.is_dir():
                # Git metadata is outside the release payload; private directories
                # are reported and skipped wholesale, never inspected or disclosed.
                if p.name==".git":continue
                if p.name in PRIVATE_DIRS:
                    findings.append(f"forbidden generated/private directory: {rel}")
                    continue
                walk(p);continue
            if p.name in PRIVATE_FILES or p.suffix.lower() in BINARY_SUFFIXES or ".so." in p.name:
                findings.append(f"forbidden runtime/private artifact: {rel}");continue
            if p.name.startswith(".env") or p.name.endswith((".token",".secret")):
                findings.append(f"forbidden secret artifact: {rel}");continue
            # The normal release launcher and standard LICENSE files have
            # no extension; only small files are inspected.
            if p.stat().st_size>4*1024*1024:
                findings.append(f"unexpected large release file: {rel}");continue
            if p.suffix.lower() not in SOURCE_SUFFIXES and p.name not in (".gitignore","LICENSE","COPYING","start-volt","volt","README","Makefile","requirements.txt"):
                findings.append(f"unrecognized release file: {rel}");continue
            raw=p.read_bytes()
            if raw[:4] in (b"\x7fELF",b"GGUF") or b"\x00" in raw:
                findings.append(f"binary content: {rel}");continue
            try:text=raw.decode("utf-8")
            except UnicodeDecodeError:
                findings.append(f"not UTF-8 release text: {rel}");continue
            sources.append((p,text))
            if PERSONAL.search(text) or WINDOWS_PERSONAL.search(text):
                findings.append(f"machine-specific personal path: {rel}")
            # Never include matched secret value in the error message.
            if p.name!="release_gate.py" and SECRET_LITERAL.search(text):
                findings.append(f"possible embedded secret literal: {rel}")
            if rel.parts[0]=="web" and REMOTE_WEB.search(text):
                findings.append(f"external web asset/request: {rel}")
    walk(root)
    return findings,sources

class ReleaseQA(unittest.TestCase):
    def test_artifact_has_no_private_state_paths_weights_binaries(self):
        findings,_=inspect_tree(ROOT)
        self.assertEqual(findings,[],"\n"+"\n".join(findings))
    def test_python_sources_compile_without_importing(self):
        _,sources=inspect_tree(ROOT)
        for p,text in sources:
            if p.suffix==".py":
                with self.subTest(path=str(p.relative_to(ROOT))):
                    compile(text,str(p.relative_to(ROOT)),"exec")
    def test_no_old_studio_imports_in_production(self):
        for name in ("volt.py","volt_config.py"):
            p=ROOT/name
            with self.subTest(path=name):
                self.assertTrue(p.is_file(),f"missing {name}")
                text=p.read_text()
                self.assertFalse(bool(re.search(r"(?m)^(?:from|import)\s+studio(?:_config)?\b",text)),f"Old module import: {name}")
                self.assertFalse(bool(re.search(r"runpy\.run_path\(.*basalt-chat",text)),f"Private production import: {name}")
    def test_runtime_manifest_not_packaged(self):
        self.assertFalse((ROOT/"runtime.json").exists(), "machine-specific runtime manifest must live in XDG config")
        self.assertFalse((ROOT/"history.json").exists(),"history must live in private XDG data")

if __name__=="__main__":
    unittest.main(verbosity=2)
