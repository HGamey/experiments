#!/usr/bin/env python3
"""rd_capture.py — 在商业包游戏里用 RenderDoc 1.46 抓帧, 不用 qrenderdoc: 层手动放进游戏库目录, 手机上的 rdtool 触发抓帧并回放导出。

    python3 -I dataset/rd_capture.py <serial> --rdtool <rdtool> --rdlib <libVkLayer_GLES_RenderDoc.so> [--frames 2] [--pkg 包名]
平台上 (两个文件是本机路径, pf-node 自动上传):
    pf-node --experiment <提交> --research <研究ID> --resource device:<serial> --detach \\
      experiment dataset/rd_capture.py <serial> --rdtool rd/rdtool --rdlib rd/libVkLayer_GLES_RenderDoc.so

rdtool 和库的来历见 dataset/rdtool/README.md (rdtool.cpp 用 NDK r28c 编译, 库从 RenderDoc 1.46 的
plugins/android/org.renderdoc.renderdoccmd.arm64.apk 里取)。手机要 root。

步骤: 查 debug.vulkan.layers 为空 → 停游戏, 把层放进游戏的 lib/arm64 (system:system 755, apk_data_file) →
setprop debug.vulkan.layers VK_LAYER_RENDERDOC_Capture → gi_enter 冷启动进世界 (看血条, 不靠 OCR) → 核对 /proc/<pid>/maps 里有层,
马上清空属性 → 推着摇杆走、转视角, rdtool cap 连续抓 --frames 帧 → 停游戏、摘层 →
手机上 rdtool info (纹理、动作、render pass、创建参数) 和 rdtool passes (每个 pass 的输出与深度预览) → 拉回节点。
.rdc 拉回节点一份 (--no-pull-rdc 不拉), 手机上留在 /data/local/tmp/rd_<run_tag>/ 给后续 rdtool export 用 (--clean 删掉)。
产物 ($PF_JOB_OUT/rd_<时间>/): report.json, shot_*.png, cap<k>.rdc, cap<k>/info.json, cap<k>/passes/{passes.json,*.jpg}
收尾 (含出错): 强停游戏、删库目录里的层、清 debug.vulkan.layers 和 debug.rdoc.*, 逐项回读写进 report.json 的 restore。
退出码: 0 抓到并导出, 1 没抓到或导出失败, 2 收尾没通过。
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PF_ROOT") or os.path.dirname(os.path.dirname(HERE))
PF = os.environ.get("PHONEFARM_BIN") or os.path.join(ROOT, "src", "target", "release", "phonefarm")
if __name__ == "__main__" and not os.environ.get("PF_LOCK_FDS"):   # 整个脚本在同一把设备锁下; onboard 继承这把锁
    serial = next((x for x in sys.argv[1:] if not x.startswith("-")), None)
    if not serial:
        sys.exit(__doc__)
    label = os.environ.get("DEVLOCK_LABEL", "")
    os.execv(PF, [PF, "lease", "--serial", serial, "--label", (label + "-" if label else "") + f"renderdoc@{serial}", "--",
                  sys.executable, "-I", os.path.abspath(__file__), *sys.argv[1:]])
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "selfsr")]   # -I 不带脚本目录
import selfsr_ab as ab  # noqa: E402
from capture_run import format_repull_command, sha256_file  # noqa: E402
from cruise import CAM_X, CAM_Y, STICK, lock_fds  # noqa: E402
import gi_enter  # noqa: E402

LAYER = "libVkLayer_GLES_RenderDoc.so"
RD = "/data/local/tmp/rd"
W, H = 2688, 1216   # 横屏输入坐标 (红魔); 别的手机用 --screen


def adb(serial, *args, timeout=600, check=True, **kw):
    return subprocess.run(["adb", "-s", serial, *args], timeout=timeout, check=check, pass_fds=lock_fds(), **kw)


def pull_tar(serial, remote_dir, local_dir):
    """手机目录经 tar 流到节点 (root 读), 发送端与接收端均退出 0 才返回 True。"""
    os.makedirs(local_dir, exist_ok=True)
    p = subprocess.Popen(
        ["adb", "-s", serial, "exec-out", f"su -c {shlex.quote(f'tar -C {shlex.quote(remote_dir)} -cf - .')}"],
        stdout=subprocess.PIPE, pass_fds=lock_fds(),
    )
    try:
        t = subprocess.run(["tar", "-C", local_dir, "-xf", "-"], stdin=p.stdout, timeout=3600)
        p_rc = p.wait(timeout=60)
    finally:
        if p.stdout is not None:
            p.stdout.close()
        if p.poll() is None:
            p.kill()
            p.wait(timeout=10)
    return t.returncode == 0 and p_rc == 0


def _verify_pulled_tree(dev, remote_dir, local_dir, required_files=("info.json",)):
    """核对本地解包目录与设备原目录的每个文件 sha256 一致，且必需文件均存在。"""
    out = dev.su(f"cd {shlex.quote(remote_dir)} && find . -type f -exec sha256sum {{}} +", timeout=600)
    dev_sums = {}
    for line in (out or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise RuntimeError(f"unexpected sha256sum output for {remote_dir}: {line!r}")
        rel = os.path.normpath(parts[1].strip().lstrip("*"))
        if rel in (".", "..") or rel.startswith("../") or os.path.isabs(rel):
            raise RuntimeError(f"unsafe relative path in sha256sum output: {rel!r}")
        dev_sums[rel] = parts[0].lower()
    if not dev_sums:
        raise RuntimeError(f"device directory {remote_dir} has no regular files")
    for req in required_files:
        if os.path.normpath(req) not in dev_sums:
            raise RuntimeError(f"device directory {remote_dir} missing required file {req}")
    for rel, expected_sha in dev_sums.items():
        lp = os.path.join(local_dir, rel)
        if os.path.islink(lp) or not os.path.isfile(lp):
            raise RuntimeError(f"missing pulled file {rel} in {local_dir}")
        _, got_sha = sha256_file(lp)
        if got_sha != expected_sha:
            raise RuntimeError(f"sha256 mismatch for {rel}: device={expected_sha} local={got_sha}")
    return dev_sums


def pull_file(serial, remote, local, *, expected_sha256=None, expected_size=None):
    """拉回单个文件；adb 非零退出、字节数或 sha256 不符时清理半件并抛 RuntimeError。"""
    os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
    tmp = f"{local}.part.{os.getpid()}.{time.time_ns()}"
    h = hashlib.sha256()
    written = 0
    p = subprocess.Popen(
        ["adb", "-s", serial, "exec-out", f"su -c {shlex.quote('cat ' + shlex.quote(remote))}"],
        stdout=subprocess.PIPE, pass_fds=lock_fds(),
    )
    try:
        with open(tmp, "wb") as f:
            while True:
                b = p.stdout.read(1 << 20)
                if not b:
                    break
                h.update(b)
                written += len(b)
                f.write(b)
        p_rc = p.wait(timeout=60)
        if p_rc != 0:
            raise RuntimeError(f"pull_file failed for {remote}: adb exit {p_rc}")
        got_sha = h.hexdigest()
        if expected_size is not None and written != expected_size:
            raise RuntimeError(f"pull_file size mismatch for {remote}: expected={expected_size} got={written}")
        if expected_sha256 is not None and got_sha != expected_sha256:
            raise RuntimeError(f"pull_file sha256 mismatch for {remote}: expected={expected_sha256} got={got_sha}")
        os.replace(tmp, local)
        return got_sha
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise
    finally:
        if p.stdout is not None:
            p.stdout.close()
        if p.poll() is None:
            p.kill()
            p.wait(timeout=10)


def _parse_rdtool_caps(stdout_data):
    """Parse completed {"capture_id": ...} JSON lines emitted by rdtool cap (including partial stdout on timeout)."""
    if isinstance(stdout_data, bytes):
        text = stdout_data.decode("utf-8", "replace")
    else:
        text = stdout_data or ""
    caps = []
    for ln in text.splitlines():
        if ln.startswith('{"capture_id"'):
            try:
                obj = json.loads(ln)
            except ValueError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("path"), str) and obj["path"]:
                caps.append(obj)
    return caps, text


def _format_cat_repull(remote_path, local_path, *, expected_sha256=None, expected_bytes=None):
    """Format a safe repull command that writes to a non-overlapping `*_repull` path via a temp sibling,
    never truncates an existing verified local file on adb failure or re-run, checks recorded byte size
    when known, and ALWAYS verifies SHA-256 (using pre-recorded digest or fetching it from the device)."""
    root, ext = os.path.splitext(local_path)
    repull_path = f"{root}_repull{ext}" if ext else f"{local_path}_repull"
    q_dst = shlex.quote(repull_path)
    q_remote_cmd = shlex.quote(f"su -c {shlex.quote(f'cat {shlex.quote(remote_path)}')}")
    size_step = ""
    if isinstance(expected_bytes, int) and not isinstance(expected_bytes, bool) and expected_bytes > 0:
        size_step = f' && got_sz=$(wc -c < "$tmp" | tr -d "[:space:]") && [ "$got_sz" = "{expected_bytes}" ]'
    if isinstance(expected_sha256, str) and len(expected_sha256) == 64:
        sha_step = f' && printf "%s  %s\\n" {shlex.quote(expected_sha256.lower())} "$tmp" | sha256sum -c -'
    else:
        q_sha_cmd = shlex.quote(f"su -c {shlex.quote(f'sha256sum {shlex.quote(remote_path)}')}")
        sha_step = (
            f' && sha_out=$(adb -s <SERIAL> shell {q_sha_cmd})'
            f' && exp_sha=$(printf "%s\\n" "$sha_out" | awk \'NR==1{{print $1}}\' | tr -d "\\r\\n")'
            f' && printf "%s" "$exp_sha" | grep -Eq \'^[0-9a-fA-F]{{64}}$\''
            f' && printf "%s  %s\\n" "$exp_sha" "$tmp" | sha256sum -c -'
        )
    return (
        f'dst={q_dst}; '
        f'if [ -e "$dst" ]; then echo "refusing to overwrite existing $dst" >&2; exit 2; fi; '
        f'tmp="${{dst}}.tmp.$$"; '
        f'if adb -s <SERIAL> exec-out {q_remote_cmd} > "$tmp" && [ -s "$tmp" ]{size_step}{sha_step}; then '
        f'mv -n "$tmp" "$dst"; '
        f'else rc=$?; rm -f "$tmp"; exit "${{rc:-1}}"; fi'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serial")
    ap.add_argument("--rdtool", required=True)
    ap.add_argument("--rdlib", required=True)
    ap.add_argument("--pkg", default="com.miHoYo.Yuanshen")
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--minw", type=int, default=256, help="passes 只给宽度不小于这个的目标出预览")
    ap.add_argument("--screen", default=f"{W}x{H}")
    ap.add_argument("--no-pull-rdc", action="store_true")
    ap.add_argument("--clean", action="store_true", help="结束时删掉手机上本轮的 /data/local/tmp/rd_<run_tag>")
    ap.add_argument("--settle", type=int, default=20, help="进世界后等多少秒再抓")
    ap.add_argument("--enter-timeout", type=int, default=900, help="冷启动到进世界最多等多少秒 (含资源下载)")
    a = ap.parse_args()
    if a.frames <= 0:
        ap.error("--frames must be >= 1")
    sw, sh = (int(x) for x in a.screen.split("x"))
    run_tag = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(4).hex()}"
    out = os.path.join(os.environ.get("PF_JOB_OUT") or os.path.join(ROOT, "_runs"), f"rd_{run_tag}")
    os.makedirs(out)
    rd_dir = f"{RD}_{run_tag}"
    dev = ab.Dev(a.serial)
    rec = {"pkg": a.pkg, "frames": a.frames, "device_rd_dir": rd_dir, "steps": [], "captures": [],
           "experiment_commit": os.environ.get("PF_EXPERIMENT_COMMIT")}

    def _write_report():
        with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as _rf:
            json.dump(rec, _rf, ensure_ascii=False, indent=1)

    def step(msg):
        rec["steps"].append({"t": round(time.time(), 1), "msg": msg})
        print(msg, flush=True)
        _write_report()

    def shot(name):
        png = adb(a.serial, "exec-out", "screencap -p", capture_output=True, timeout=60).stdout
        open(os.path.join(out, name), "wb").write(png)
        return name

    for f in (a.rdtool, a.rdlib):
        rec.setdefault("inputs", {})[os.path.basename(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    m = re.search(r"versionName=(\S+)", dev.shell(f"dumpsys package {a.pkg} | grep versionName", ok=(0, 1)))
    rec["game_version"] = m.group(1) if m else None
    rec["device"] = {"model": dev.prop("ro.product.model"), "gpu": dev.su("cat /sys/class/kgsl/kgsl-3d0/gpu_model 2>/dev/null", check=False).strip()}
    pre = dev.prop("debug.vulkan.layers")
    knobs = dev.shell("getprop | grep '^\\[debug.knobs' | grep -v ': \\[\\]'", ok=(0, 1)).strip()
    rec["before"] = {"debug.vulkan.layers": pre, "knobs": knobs, "wakefulness": (re.search(r"mWakefulness=(\w+)", dev.shell("dumpsys power")) or [None, None])[1]}
    if pre or knobs:
        step(f"手机上已有别的层或 knobs 属性, 不动: layers=[{pre}] knobs=[{knobs}]")
        return 1
    libdir = dev.shell(f"dumpsys package {a.pkg} | sed -n 's/.*legacyNativeLibraryDir=//p'").strip() + "/arm64"
    rec["libdir"] = libdir
    ok = False
    cleanup_errors = []

    def run_cleanup(name, fn, default=None):
        try:
            return fn()
        except Exception as exc:
            cleanup_errors.append(f"{name}: {type(exc).__name__}: {exc}")
            return default

    turn = None
    try:
        dev.shell("input keyevent KEYCODE_WAKEUP; am kill-all")
        dev.shell(f"am force-stop {a.pkg}")
        dev.su(f"mkdir -p {shlex.quote(rd_dir)}/out")
        for f, name in ((a.rdtool, "rdtool"), (a.rdlib, LAYER)):
            tmp_push = f"/data/local/tmp/rd_{run_tag}_{name}"
            adb(a.serial, "push", f, tmp_push, capture_output=True)
            dev.su(f"mv {shlex.quote(tmp_push)} {shlex.quote(rd_dir)}/{name} && chmod 755 {shlex.quote(rd_dir)}/{name}")
        dev.su(f"cp {shlex.quote(rd_dir)}/{LAYER} {shlex.quote(libdir)}/ && chmod 755 {shlex.quote(libdir)}/{LAYER} && "
               f"chown system:system {shlex.quote(libdir)}/{LAYER} && chcon u:object_r:apk_data_file:s0 {shlex.quote(libdir)}/{LAYER}")
        rec["layer_ls"] = dev.su(f"ls -lZ {shlex.quote(libdir)}/{LAYER}").strip()
        dev.su("setprop debug.vulkan.layers VK_LAYER_RENDERDOC_Capture; setprop debug.rdoc.IGNORE_LAYERS 0")
        step(f"层已放好: {rec['layer_ls']}")
        okw, secs, taps = gi_enter.enter_world(a.serial, a.pkg, cold=True, timeout=a.enter_timeout, log=step,
                                               fail_png=os.path.join(out, "shot_enter_fail.png"))
        rec["enter"] = {"ok": okw, "seconds": secs, "taps": taps}
        pid = dev.shell(f"pidof {a.pkg}", ok=(0, 1)).strip().split()
        pid = pid[0] if pid else ""
        maps = dev.su(f"grep -c {LAYER} /proc/{pid}/maps", ok=(0, 1)).strip() if pid else "0"
        dev.su("setprop debug.vulkan.layers ''")   # 层已经在游戏进程里, 关掉全局属性免得别的应用也加载
        rec.update(game_pid=pid, layer_maps=maps)
        shot("shot_enter.png")
        if not okw:
            raise RuntimeError(f"{secs} 秒内没进世界")
        if not pid or maps in ("", "0"):
            raise RuntimeError(f"层没加载上 (pid={pid}, maps={maps})")
        step(f"已进世界, pid {pid}, 层映射 {maps} 段; 等 {a.settle} 秒")
        time.sleep(a.settle)
        shot("shot_before.png")
        # 推着摇杆走 + 慢慢转视角, 抓的帧里相机和角色都在动 (运动矢量才看得出来)
        x0, y0 = int(STICK[0] * sw), int(STICK[1] * sh)
        dev.shell(f"input motionevent DOWN {x0} {y0}; input motionevent MOVE {x0} {y0 - int(0.13 * sh)}")
        cy, cx = int(sum(CAM_Y) / 2 * sh), int(CAM_X[0] * sw)
        turn = subprocess.Popen(["adb", "-s", a.serial, "shell", f"input swipe {cx} {cy} {cx + int(0.25 * sw)} {cy} 4000"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, pass_fds=lock_fds())
        time.sleep(1.5)
        t0 = time.time()
        cap_exc = None
        try:
            r = subprocess.run(
                ["adb", "-s", a.serial, "shell", f"su -c {shlex.quote(f'cd {shlex.quote(rd_dir)} && ./rdtool cap {a.frames} 900 {a.pkg}')}"],
                capture_output=True, text=True, timeout=1200, pass_fds=lock_fds(),
            )
            cap_out, cap_err, cap_rc = r.stdout or "", r.stderr or "", r.returncode
        except subprocess.TimeoutExpired as exc:
            cap_exc = exc
            cap_out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            cap_err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            cap_rc = None
        rec["cap_seconds"] = round(time.time() - t0, 1)
        rec["cap_stdout"], rec["cap_stderr"], rec["cap_exit"] = cap_out[-4000:], cap_err[-2000:], cap_rc
        caps, _ = _parse_rdtool_caps(cap_out)
        # 在下一次设备调用 (如 motionevent UP / cp) 之前，先将已收到的游戏目录原件路径与重拉命令落盘
        for k, c in enumerate(caps):
            local_rdc = os.path.join(out, f"cap{k}.rdc")
            cap_bytes = c.get("bytes")
            cap_bytes = cap_bytes if isinstance(cap_bytes, int) and not isinstance(cap_bytes, bool) and cap_bytes > 0 else None
            c["preserved_game_path"] = c["path"]
            c["preserved_rdc"] = c["path"]
            c["rdc_repull_command"] = _format_cat_repull(c["path"], local_rdc, expected_bytes=cap_bytes)
            rec["captures"].append(c)
        if caps:
            rec["preserved_rdcs"] = [
                {
                    "index": k,
                    "device_path": c["path"],
                    **({"bytes": c["bytes"]} if isinstance(c.get("bytes"), int) and not isinstance(c.get("bytes"), bool) and c["bytes"] > 0 else {}),
                    "repull_command": c["rdc_repull_command"],
                }
                for k, c in enumerate(caps)
            ]
            rec["rdc_repull_command"] = caps[0]["rdc_repull_command"]
            _write_report()
        if cap_exc is not None:
            run_cleanup("motionevent_up", lambda: dev.shell(f"input motionevent UP {x0} {y0 - int(0.13 * sh)}"))
            raise cap_exc
        dev.shell(f"input motionevent UP {x0} {y0 - int(0.13 * sh)}")
        turn.wait(timeout=60)
        shot("shot_after.png")
        step(f"rdtool cap 退出 {cap_rc}, 抓到 {len(caps)} 帧, 用时 {rec['cap_seconds']} 秒")
        for k, c in enumerate(rec["captures"]):
            dst = f"{rd_dir}/cap{k}.rdc"
            src_sz = int(dev.su(f"stat -c %s {shlex.quote(c['path'])}").strip() or 0)
            src_sha_parts = dev.su(f"sha256sum {shlex.quote(c['path'])}", timeout=600).split()
            src_sha = src_sha_parts[0].lower() if src_sha_parts else ""
            if len(src_sha) != 64 or any(ch not in "0123456789abcdef" for ch in src_sha) or src_sz <= 0:
                raise RuntimeError(f"source RDC invalid for cap{k}: src_sha={src_sha!r} src_size={src_sz}")
            c["source_sha256"] = src_sha
            c["rdc_repull_command"] = _format_cat_repull(
                c["path"], os.path.join(out, f"cap{k}.rdc"), expected_sha256=src_sha, expected_bytes=src_sz
            )
            rec["preserved_rdcs"][k] = {
                "index": k, "device_path": c["path"], "bytes": src_sz, "sha256": src_sha,
                "repull_command": c["rdc_repull_command"],
            }
            if k == 0:
                rec["rdc_repull_command"] = c["rdc_repull_command"]
            _write_report()
            dev.su(f"cp {shlex.quote(c['path'])} {shlex.quote(dst)}")
            sha_parts = dev.su(f"sha256sum {shlex.quote(dst)}", timeout=600).split()
            sha = sha_parts[0].lower() if sha_parts else ""
            sz = int(dev.su(f"stat -c %s {shlex.quote(dst)}").strip() or 0)
            if (
                len(sha) != 64
                or any(ch not in "0123456789abcdef" for ch in sha)
                or sz != src_sz
                or sha != src_sha
            ):
                raise RuntimeError(
                    f"staged RDC mismatch for cap{k}: sha={sha!r} src_sha={src_sha!r} size={sz} src_size={src_sz}"
                )
            c["phone_path"] = dst
            c["sha256"] = sha
            c["size"] = sz
            c["preserved_rdc"] = dst
            c["rdc_repull_command"] = _format_cat_repull(
                dst, os.path.join(out, f"cap{k}.rdc"), expected_sha256=sha, expected_bytes=sz
            )
            rec["preserved_rdcs"][k] = {
                "index": k, "device_path": dst, "bytes": sz, "sha256": sha,
                "repull_command": c["rdc_repull_command"],
            }
            if k == 0:
                rec["rdc_repull_command"] = c["rdc_repull_command"]
            _write_report()
        if not caps:
            raise RuntimeError("没抓到帧")
        if cap_rc != 0 or len(caps) != a.frames:
            rec["error"] = f"rdtool cap 未完成: exit={cap_rc}, captured={len(caps)}/{a.frames}"
            step(rec["error"])
    except Exception as e:   # 走不通也要收尾, 写清卡在哪
        rec["error"] = f"{type(e).__name__}: {e}"
        if not rec["captures"]:
            rec.setdefault("preserved_device_dir", rd_dir)
        elif any(c.get("phone_path") for c in rec["captures"]):
            rec.setdefault("preserved_device_dir", rd_dir)
        _write_report()
        print(rec["error"], file=sys.stderr, flush=True)
    finally:
        if turn is not None and turn.poll() is None:
            try:
                turn.wait(timeout=5)
            except subprocess.TimeoutExpired:
                turn.kill()
                try:
                    turn.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        run_cleanup("force_stop", lambda: dev.shell(f"am force-stop {a.pkg}"))
        run_cleanup("remove_layer", lambda: dev.su(f"rm -f {shlex.quote(libdir)}/{LAYER}"))
        run_cleanup("clear_props", lambda: dev.su("setprop debug.vulkan.layers ''; setprop debug.rdoc.IGNORE_LAYERS ''"))
        step("游戏已停, 层已摘")

    # 回放导出: 游戏已停, 手机内存够 (回放一帧约 1.2 GB); 仅对已成功中转到 rd_dir 的帧执行导出与拉回
    for k, c in enumerate(rec["captures"]):
        if not c.get("phone_path"):
            c["pulled"] = False
            if not a.no_pull_rdc:
                c["rdc_pulled"] = {"ok": False, "sha_ok": False, "error": "RDC was not staged to RD; original preserved in game dir"}
            continue
        d = f"{rd_dir}/out/cap{k}"
        local_cap = os.path.join(out, f"cap{k}")
        try:
            dev.su(f"mkdir -p {shlex.quote(d)}/passes")
            t = time.time()
            r = dev.su(f"cd {shlex.quote(rd_dir)} && ./rdtool info cap{k}.rdc {shlex.quote(d)}/info.json 2>&1", timeout=1800)
            c["info"] = {"seconds": round(time.time() - t, 1), "out": "\n".join(r.strip().splitlines()[-5:])[-500:]}
            if k == 0:
                t = time.time()
                r = dev.su(f"cd {shlex.quote(rd_dir)} && ./rdtool passes cap{k}.rdc {shlex.quote(d)}/passes {a.minw} 2>&1", timeout=3600)
                c["passes"] = {"seconds": round(time.time() - t, 1), "out": "\n".join(r.strip().splitlines()[-3:])[-500:]}
            tar_ok = pull_tar(a.serial, d, local_cap)
            if tar_ok:
                try:
                    req_files = ("info.json", "passes/passes.json") if k == 0 else ("info.json",)
                    _verify_pulled_tree(dev, d, local_cap, required_files=req_files)
                except Exception as exc:
                    tar_ok = False
                    c["pull_error"] = str(exc)
            else:
                c["pull_error"] = f"pull_tar failed for {d}"
        except Exception as exc:
            tar_ok = False
            c["pull_error"] = f"{type(exc).__name__}: {exc}"
        c["pulled"] = bool(tar_ok)
        if not c["pulled"]:
            c["preserved_device_dir"] = d
            c["repull_command"] = format_repull_command(d, local_dir=f"{local_cap}_repull")
        if not a.no_pull_rdc:
            t = time.time()
            local_rdc = os.path.join(out, f"cap{k}.rdc")
            try:
                got = pull_file(
                    a.serial,
                    c["phone_path"],
                    local_rdc,
                    expected_sha256=c["sha256"],
                    expected_size=c["size"],
                )
                c["rdc_pulled"] = {
                    "ok": got == c["sha256"],
                    "sha_ok": got == c["sha256"],
                    "seconds": round(time.time() - t, 1),
                }
            except Exception as exc:
                c["rdc_pulled"] = {
                    "ok": False,
                    "sha_ok": False,
                    "error": str(exc),
                    "seconds": round(time.time() - t, 1),
                }
                c["preserved_rdc"] = c["phone_path"]
                c["rdc_repull_command"] = _format_cat_repull(
                    c["phone_path"],
                    local_rdc,
                    expected_sha256=c.get("sha256"),
                    expected_bytes=c.get("size") or c.get("bytes"),
                )
        step(f"cap{k} 导出完成: pulled={c['pulled']} rdc_ok={(c.get('rdc_pulled') or {}).get('ok')} {c.get('info')} {c.get('passes', '')}")
    cap_complete = rec.get("cap_exit") == 0 and len(rec["captures"]) == a.frames and len(rec["captures"]) > 0
    all_staged_ok = bool(rec["captures"]) and all(
        c.get("phone_path") and c.get("source_sha256") and c.get("sha256") == c.get("source_sha256")
        for c in rec["captures"]
    )
    all_tar_ok = bool(rec["captures"]) and all(c.get("pulled") for c in rec["captures"])
    all_rdc_ok = a.no_pull_rdc or (bool(rec["captures"]) and all((c.get("rdc_pulled") or {}).get("ok") for c in rec["captures"]))
    ok = ("error" not in rec) and cap_complete and all_staged_ok and all_tar_ok and all_rdc_ok
    if ok:
        if a.clean:
            run_cleanup("clean_rd", lambda: dev.su(f"rm -rf {shlex.quote(rd_dir)}"))
        else:
            run_cleanup("clean_rd_out", lambda: dev.su(f"rm -rf {shlex.quote(rd_dir)}/out"))
        for c in rec["captures"]:   # 仅在整次作业与本帧全部核验通过后删游戏目录原件
            run_cleanup(f"rm_game_rdc:{c['path']}", lambda p=c["path"]: dev.su(f"rm -f {shlex.quote(p)}"))
        if not cleanup_errors:
            rec.pop("preserved_device_dir", None)
            rec.pop("preserved_rdcs", None)
            rec.pop("rdc_repull_command", None)
            for c in rec["captures"]:
                c.pop("preserved_game_path", None)
                c.pop("preserved_rdc", None)
                c.pop("rdc_repull_command", None)
    else:
        if any(c.get("phone_path") for c in rec["captures"]) or not rec["captures"]:
            rec.setdefault("preserved_device_dir", rd_dir if (a.clean or not all_rdc_ok or "error" in rec or not cap_complete) else f"{rd_dir}/out")
        for c in rec["captures"]:
            c.setdefault("preserved_game_path", c["path"])
    run_cleanup("keyevent_home", lambda: dev.shell("input keyevent KEYCODE_HOME"))   # 清掉游戏空间、弹窗等残留界面
    if rec["before"]["wakefulness"] != "Awake":
        run_cleanup("restore_sleep", lambda: dev.shell("input keyevent KEYCODE_SLEEP"))
    left = (run_cleanup("layer_check", lambda: dev.su(f"ls {shlex.quote(libdir)} | grep -c {LAYER}", ok=(0, 1)), default="") or "").strip()
    focus_out = run_cleanup("focus", lambda: gi_enter.focus(a.serial), default="") or ""
    dv_after = run_cleanup("prop_layers", lambda: dev.prop("debug.vulkan.layers"), default=None)
    pid_after = (run_cleanup("pidof_after", lambda: dev.shell(f"pidof {a.pkg}", ok=(0, 1)), default="") or "").strip()
    rd_left = (run_cleanup("ls_rd_after", lambda: dev.su(f"ls {shlex.quote(rd_dir)} 2>/dev/null", check=False), default="") or "").split()
    rec["restore"] = {"focus": focus_out[-160:], "layer_in_libdir": left, "debug.vulkan.layers": dv_after,
                      "game_running": bool(pid_after), "rd_dir_left": rd_left}
    rec["restore"]["ok"] = bool(not cleanup_errors and left in ("0", "") and dv_after == "" and not rec["restore"]["game_running"])
    if cleanup_errors:
        rec["cleanup_errors"] = cleanup_errors
        rec["restore"]["error"] = "; ".join(cleanup_errors)
    step("收尾完成")
    print(json.dumps({"captures": [{k: c.get(k) for k in ("frame", "size", "sha256")} for c in rec["captures"]],
                      "error": rec.get("error"), "restore": rec["restore"]}, ensure_ascii=False))
    if not rec["restore"]["ok"]:
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
