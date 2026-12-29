"""Local, on-demand EVA physics and optional isolated retraining. No device API."""

import argparse
import base64
import json
import os
import re
import secrets
import subprocess
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2

from eva_twin import ROOT

from . import CACHE, OUT, PUBLIC
from .capture import Lab, deployment, pack
from .dataset import DATA, load, read
from .deploy import resolved
from .features import ACTORS
from .policy import base, checked


def encoded(obj):
  return json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf8")


class Trainer:
  def __init__(self):
    self.current = None
    self.process = None
    self.ready = {}
    self.scan()

  def scan(self):
    # Expose only completed local UI training runs with validated ONNX hashes.
    for path in sorted(ACTORS.glob("user*/*_31/result.json")):
      tag = path.parent.parent.name
      if tag in self.ready or not re.fullmatch(r"user[0-9]{14}[a-f0-9]{6}", tag):
        continue
      try:
        if not path.resolve().is_relative_to(ACTORS.resolve()):
          continue
        info = load(path.parent / "config.json")
        name = info["name"]
        if (
          name not in ("bc", "act", "act_fk")
          or info["seed"] != 31
          or info["options"]["tag"] != tag
          or path.parent.name != name + "_31"
        ):
          continue
        checked(name, 31, tag)
        self.ready[tag] = dict(
          tag=tag,
          name=name,
          epochs=info["options"]["epochs"],
          device=info["device"],
          collection=info["options"].get("collection", "single"),
          best=load(path)["best"],
        )
      except (OSError, ValueError, TypeError, KeyError):
        continue

  def start(self, req):
    if type(req) is not dict or set(req) != {"name", "device", "epochs", "collection"}:
      raise ValueError("训练设置不完整")
    if (
      req["device"] not in ("cpu", "cuda")
      or req["name"] not in ("act", "act_fk", "bc")
      or req["collection"] not in ("single", "mixed")
      or type(req["epochs"]) is not int
      or req["epochs"] not in (20, 40, 80)
    ):
      raise ValueError("训练设置无效")
    if self.state().get("running"):
      raise ValueError("已有训练正在进行")
    roots = [DATA] + ([OUT / "pairs"] if req["collection"] == "mixed" else [])
    if any(
      not (p / s / "manifest.json").is_file()
      or not any((p / s / "samples").glob("*.npz"))
      for p in roots
      for s in ("fit", "valid")
    ):
      raise ValueError("缺少本地示范数据")
    tag = "user" + time.strftime("%Y%m%d%H%M%S") + secrets.token_hex(3)
    script = "eva_pick.refit" if len(roots) == 2 else "eva_pick.fit"
    log = OUT / "logs" / (tag + ".log")
    log.parent.mkdir(exist_ok=True, parents=True)
    cmd = [
      sys.executable,
      "-B",
      "-u",
      "-m",
      script,
      "--models",
      req["name"],
      "--epochs",
      str(req["epochs"]),
      "--batch",
      "224",
      "--tag",
      tag,
      "--device",
      req["device"],
      "--seeds",
      "31",
    ]
    e = os.environ.copy()
    e.update(
      PYTHONPATH=str(ROOT / "src"),
      PYTHONNOUSERSITE="1",
      PYTHONDONTWRITEBYTECODE="1",
      TEMP=str(CACHE / "tmp"),
      TMP=str(CACHE / "tmp"),
      TORCH_HOME=str(CACHE / "torch"),
      CUDA_CACHE_PATH=str(CACHE / "cuda"),
      TORCHINDUCTOR_CACHE_DIR=str(CACHE / "torchinductor"),
      PYTHONIOENCODING="utf-8",
    )
    (CACHE / "tmp").mkdir(exist_ok=True, parents=True)
    with log.open("xb") as fd:
      self.process = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=fd,
        stderr=subprocess.STDOUT,
        env=e,
        cwd=ROOT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
      )
    self.current = {
      **req,
      "tag": tag,
      "log": log.relative_to(ROOT).as_posix(),
      "start": time.time(),
    }
    return self.state()

  def state(self):
    if self.process is None:
      self.scan()
      return dict(running=False, ready=list(self.ready.values()))
    t = self.current
    code = self.process.poll()
    p = ACTORS / t["tag"] / (t["name"] + "_31")
    status = dict(**t, running=code is None, exit=code, epoch=0)
    try:
      data = read(p / "training.csv")
      if data:
        end = data[-1]
        status.update(
          epoch=int(end["epoch"]),
          contact=float(end["contact_mm"]),
          loss=float(end["loss"]),
          time=float(end["wall_s"]),
        )
    except (OSError, ValueError, KeyError, TypeError):
      pass
    if code == 0 and t["tag"] not in self.ready:
      checked(t["name"], 31, t["tag"])
      self.ready[t["tag"]] = dict(**t, best=load(p / "result.json")["best"])
    status["ready"] = list(self.ready.values())
    return status

  def resolve(self, req):
    tag = req.get("tag")
    if tag is None:
      return None
    if (
      type(tag) is not str
      or tag not in self.ready
      or type(req.get("method")) is not str
      or self.ready[tag]["name"] != base(resolved(deployment(req["method"])))
    ):
      raise ValueError("当前模型与策略不匹配")
    return tag


class Archive:
  """Read only whitelisted, embedded gzip records from our existing HTML."""

  head = b'<script type="application/x-eva" id="take_'
  tail = b"</script>\n"
  prefix = b'document.currentScript.dataset.take="'

  def __init__(self, path):
    self.path = path
    self.mark = path.stat().st_mtime_ns
    self.keys = {}
    page = bytearray()
    with path.open("rb") as f:
      while True:
        pos = f.tell()
        line = f.readline()
        if not line:
          break
        if not line.startswith(self.head):
          page.extend(line)
          continue
        key, sep, _ = line[len(self.head) :].partition(b'">')
        if (
          sep != b'">'
          or not re.fullmatch(rb"[a-zA-Z0-9_.-]+", key)
          or not line.endswith(self.tail)
          or key in self.keys
        ):
          raise ValueError("Malformed embedded recording")
        start = len(self.head) + len(key) + len(sep)
        self.keys[key] = (pos + start, len(line) - start - len(self.tail))
    self.shell = bytes(page)
    self.parts = None
    if not self.keys and b"<html data-takes " in self.shell:
      self.parts = (path.parent / "takes").resolve()
      if self.parts.parent != path.parent.resolve():
        raise ValueError("Invalid take directory")
      for part in sorted(self.parts.glob("*.js")):
        if (
          re.fullmatch(r"[a-zA-Z0-9_.-]+", part.stem)
          and part.is_file()
          and not part.is_symlink()
          and part.resolve().parent == self.parts
        ):
          self.keys[part.stem.encode("ascii")] = (0, part.stat().st_size)

  def get(self, name):
    key = name.encode("ascii", errors="replace")
    if key not in self.keys or self.path.stat().st_mtime_ns != self.mark:
      return None
    offset, length = self.keys[key]
    if self.parts is not None:
      p = self.parts / (key.decode("ascii") + ".js")
      if p.resolve().parent != self.parts or p.is_symlink():
        return None
      data = p.read_bytes().replace(b"\r\n", b"\n")
      if not data.startswith(self.prefix) or not data.endswith(b'";\n'):
        return None
      data = data[len(self.prefix) : -3]
    else:
      with self.path.open("rb") as f:
        f.seek(offset)
        data = f.read(length)
    blob = base64.b64decode(data, validate=True)
    if not blob.startswith(b"\x1f\x8b"):
      return None
    return blob


class Host(HTTPServer):
  def __init__(self, port):
    self.lab = Lab()
    self.train = Trainer()
    super().__init__(("127.0.0.1", port), Handler)
    self.address = f"127.0.0.1:{self.server_port}"
    self.token = secrets.token_hex(24)
    tag = f'<meta name="local-token" content="{self.token}">'
    self.archive = Archive(PUBLIC / "index.html")
    html = self.archive.shell
    self.page = html.replace(b"<head>", b"<head>" + tag.encode("ascii"), 1)

  def get_request(self):
    s, addr = super().get_request()
    s.settimeout(12)
    return s, addr

  def serve_forever(self, poll_interval=0.35):
    try:
      super().serve_forever(poll_interval)
    finally:
      self.lab.close()


class Handler(BaseHTTPRequestHandler):
  def reply(self, status, kind, payload=b""):
    self.send_response(status)
    self.send_header("Content-Type", kind)
    self.send_header("Cache-Control", "no-store")
    self.send_header("X-Content-Type-Options", "nosniff")
    self.send_header("Content-Length", str(len(payload)))
    self.send_header(
      "Content-Security-Policy",
      "default-src 'self' data: blob:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
    )
    self.end_headers()
    if payload:
      try:
        self.wfile.write(payload)
      except (BrokenPipeError, ConnectionResetError):
        pass

  def log_message(self, *a):
    pass

  def do_GET(self):
    s = self.server
    if self.headers.get("Host") != s.address:
      return self.reply(403, "text/plain")
    if self.path == "/":
      return self.reply(200, "text/html; charset=utf-8", s.page)
    if self.path.startswith("/record/"):
      if self.headers.get("X-EVA") != s.token:
        return self.reply(403, "text/plain")
      record = s.archive.get(self.path[len("/record/") :])
      if record is None:
        return self.reply(404, "text/plain")
      return self.reply(200, "application/gzip", record)
    if self.path == "/favicon.ico":
      return self.reply(204, "text/plain")
    if self.path == "/state" and self.headers.get("X-EVA") == s.token:
      return self.reply(200, "application/json", encoded(s.train.state()))
    return self.reply(404, "text/plain")

  def do_POST(self):
    s = self.server
    if (
      self.headers.get("Host") != s.address
      or self.headers.get("Origin") != "http://" + s.address
      or self.headers.get("X-EVA") != s.token
      or self.headers.get_content_type() != "application/json"
      or self.path not in ("/simulate", "/train")
    ):
      # An unread POST body can cause Windows to reset the socket and discard
      # the 403. Consume only small, explicitly bounded bodies without parsing.
      length = self.headers.get("Content-Length", "")
      if re.fullmatch(r"[0-9]{1,4}", length) and 0 < int(length) <= 1024:
        self.rfile.read(int(length))
      return self.reply(403, "text/plain")
    try:
      n = int(self.headers.get("Content-Length", -1))
      if not 1 <= n <= 1024:
        raise ValueError("请求长度无效")
      req = json.loads(self.rfile.read(n))
      if type(req) is not dict:
        raise ValueError("输入格式无效")
      if self.path == "/train":
        return self.reply(200, "application/json", encoded(s.train.start(req)))
      tag = s.train.resolve(req)
      result = pack(s.lab.run(req, tag))
    except (ValueError, TypeError, KeyError) as exc:
      return self.reply(400, "application/json", encoded({"error": str(exc)[:120]}))
    except Exception as exc:
      print("Simulation error", type(exc).__name__, str(exc)[:180], flush=True)
      return self.reply(500, "text/plain")
    self.reply(200, "application/gzip", result)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--no-open", action="store_true")
  p.add_argument("--port", type=int, default=0)
  args = p.parse_args()
  cv2.setNumThreads(1)
  with Host(args.port) as service:
    url = "http://" + service.address + "/"
    print("EVA simulation only", url, flush=True)
    print(
      "Ctrl+C to stop the local server. Explicitly started training runs finish independently.",
      flush=True,
    )
    if not args.no_open:
      webbrowser.open(url)
    try:
      service.serve_forever()
    except KeyboardInterrupt:
      pass


if __name__ == "__main__":
  main()
