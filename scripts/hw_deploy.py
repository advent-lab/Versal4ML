#!/usr/bin/env python3
"""Deploy a directory to a board over ssh, reboot, and run its host application.

Workflow:
  1. Copy every file in SD_DIR -> board:<remote dir>   (scp)
  2. Reboot the board and wait for it to come back (a new bitstream needs a reboot)
  3. Run  ./host.exe a.xclbin <n_iter>  on the board, capturing its output
  4. Save all output to  SD_DIR/hwrun_<timestamp>.log

The board IP is read from a report file the board appends to at boot (default
~/VEK280/board_ip.txt, last line = live IP) and is RE-READ after the reboot, since the IP can
change. Override with --ip to pin it.

All board interaction runs inside a tmux session ('board' by default) for visibility -- attach
with `tmux attach -t board` to watch live. The run step is given a timeout (default 60 s); if it
does not finish in that window the board is treated as hung: the command is cancelled (Ctrl-C)
and the script returns. Success is the host's exit code (0 = OK).

Usage:
  run_hw_board.py SD_DIR [N_ITER] [--ip IP] [--ip-file FILE] [--user root]
                  [--timeout 60] [--no-reboot] [--dry-run]
Example:
  run_hw_board.py path/to/sd_card 100
"""

import argparse
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DEFAULT_IP_FILE = "~/VEK280/board_ip.txt"   # board appends its IP here at boot; last line = live IP
DEFAULT_IP = "10.218.101.111"               # fallback when --ip absent and the report file has none
REMOTE_DIR = "/run/media/mmcblk0p1"         # SD-card boot partition mount on the board
DEFAULT_SESSION = "board_run_hw"

RUN_TIMEOUT = 60       # s to wait for host.exe to finish before declaring a hang
COPY_TIMEOUT = 600     # s for the scp of the SD files
REBOOT_SETTLE = 20     # s to let the board actually go down before polling for it
REBOOT_WAIT = 600      # s to wait for the board to come back after reboot (2026-09-23: 240 was too short after a power-cycle; the IP is re-read from the report file while polling)

# ssh/scp options: auto-accept the board host key, never prompt (key-based), fail fast.
SSH_OPTS = "-o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=10"


def read_board_ip(path):
    """Latest board IP = the last IPv4 on the last non-empty line of `path`, or None.

    Matches what the board's reporter writes ("<date> <time> <hostname> <ip>")."""
    file = Path(path).expanduser()
    if not file.is_file():
        return None
    lines = [ln for ln in file.read_text().splitlines() if ln.strip()]
    if not lines:
        return None
    ips = re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", lines[-1])
    return ips[-1] if ips else None


def resolve_ip(args):
    """Resolve the board IP and its source: --ip override, else the report file, else fallback."""
    if args.ip:
        return args.ip, "--ip"
    ip = read_board_ip(args.ip_file)
    if ip:
        return ip, args.ip_file
    return DEFAULT_IP, f"fallback (no --ip; none in {args.ip_file})"


def board_target(user, ip):
    return f"{user}@{ip}"


def copy_command(target, sd_q, remote, log_q):
    return f"scp -r {SSH_OPTS} {sd_q}/* {target}:{remote}/ 2>&1 | tee -a {log_q}"


def reboot_command(target, log_q):
    return f"ssh {SSH_OPTS} {target} 'sync; reboot' 2>&1 | tee -a {log_q}"


def run_command(target, remote, n_iter, log_q):
    # $? is inside the single-quoted remote command, so it reaches the board's shell verbatim
    # and is evaluated there (the host's exit code) -- do NOT backslash-escape it.
    return (f"ssh {SSH_OPTS} {target} "
            f"'cd {remote} && chmod +x host.exe 2>/dev/null; "
            f"./host.exe a.xclbin {shlex.quote(n_iter)}; echo HWRUN_RC=$?' "
            f"2>&1 | tee -a {log_q}")


def tmux(*args, **kwargs):
    return subprocess.run(["tmux", *args], **kwargs)


def kill_session(session):
    """Tear down a tmux session (no error if it doesn't exist)."""
    subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)


def kill_remote_host(target):
    """Force-stop any host.exe on the board and wait until it is really gone.

    A running executable is held open by the kernel, so scp can't overwrite it
    ('dest open ... Failure'). SIGTERM/one-shot isn't enough: the host may ignore it, take
    time to exit, or busybox pkill may differ across builds. So SIGKILL via several methods
    (name, cmdline, pidof) and loop until `pidof` shows none. Returns True once it's gone
    (or was never running); False if it's still alive after the retries.
    """
    remote = (
        "i=0; while [ $i -lt 15 ]; do "
        "pkill -9 host.exe 2>/dev/null; pkill -9 -f host.exe 2>/dev/null; "
        "kill -9 $(pidof host.exe) 2>/dev/null; "
        "pidof host.exe >/dev/null 2>&1 || exit 0; "
        "sleep 1; i=$((i+1)); "
        "done; exit 1"
    )
    return subprocess.run(["ssh", *shlex.split(SSH_OPTS), target, remote],
                          capture_output=True).returncode == 0


def run_in_tmux(session, shell_cmd, timeout, marker):
    """Run shell_cmd in its OWN fresh detached tmux session and wait up to `timeout` s for it.

    Each step gets a dedicated session -- rather than typing into one shared pane that may still
    be busy from a previous step (a hung command there would swallow the next step's keystrokes).
    Completion is signalled by a marker file the command writes when it returns. The session is
    ALWAYS killed before returning (completion, timeout, or error). Returns True if it finished,
    False on timeout. Watch a live run with: tmux attach -t <session>.
    """
    marker = Path(marker)
    marker.unlink(missing_ok=True)
    kill_session(session)                                       # clear any stale session
    full = f"{shell_cmd}; echo done > {shlex.quote(str(marker))}"
    tmux("new-session", "-d", "-s", session, full, check=True)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if marker.exists():
                marker.unlink(missing_ok=True)
                return True
            time.sleep(1)
        return False
    finally:
        kill_session(session)                                   # kill when its use is done


def wait_for_board(user, settle, timeout, fixed_ip=None, ip_file=None):
    """Wait for the board to answer ssh after a reboot. When the IP is not pinned, RE-READ it
    from the report file each poll (it can change on reboot). Returns the live IP, or None."""
    print(f"  {settle}s settle, then polling ssh for up to {timeout}s ...")
    time.sleep(settle)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ip = fixed_ip or read_board_ip(ip_file)
        if ip:
            probe = ["ssh", *shlex.split(SSH_OPTS), board_target(user, ip), "true"]
            if subprocess.run(probe, capture_output=True).returncode == 0:
                return ip
        time.sleep(5)
    return None


def board_reachable(user, ip):
    """True if the board answers a trivial ssh command."""
    return subprocess.run(["ssh", *shlex.split(SSH_OPTS), board_target(user, ip), "true"],
                          capture_output=True).returncode == 0


def prompt_check_board(reason):
    """On ssh trouble, ask the user to check the board and wait for Enter before retrying.
    Ctrl-C or EOF (no terminal) aborts the script."""
    print(f"\n{reason}", file=sys.stderr)
    try:
        input("  >> Check the board (power / console / network), then press Enter to retry "
              "(Ctrl-C to abort)... ")
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.", file=sys.stderr)
        raise SystemExit(130)


def main():
    parser = argparse.ArgumentParser(description="Deploy a directory to a board, reboot, and run host.exe.")
    parser.add_argument("sd_dir", help="local SD-card directory whose files are copied to the board")
    parser.add_argument("n_iter", nargs="?", default="1", help="iterations for ./host.exe (default 1)")
    parser.add_argument("--ip", help="pin the board IP (default: read from --ip-file, then a fallback)")
    parser.add_argument("--ip-file", default=DEFAULT_IP_FILE,
                        help=f"board IP report file (default {DEFAULT_IP_FILE})")
    parser.add_argument("--user", default="root", help="board login user (default root)")
    parser.add_argument("--remote", default=REMOTE_DIR, help=f"board dir (default {REMOTE_DIR})")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="directory for the run log (default: 2 levels above SD_DIR, so it is "
                             "not inside the copied SD dir)")
    parser.add_argument("--session", default=DEFAULT_SESSION, help="tmux session name")
    parser.add_argument("--timeout", type=int, default=RUN_TIMEOUT, help="host.exe hang timeout (s)")
    parser.add_argument("--copy-timeout", type=int, default=COPY_TIMEOUT, help="scp timeout (s)")
    parser.add_argument("--reboot-wait", type=int, default=REBOOT_WAIT, help="reboot comeback wait (s)")
    parser.add_argument("--no-reboot", action="store_true", help="skip the reboot (host-only change)")
    parser.add_argument("--dry-run", action="store_true", help="print the steps without executing")
    args = parser.parse_args()

    if shutil.which("tmux") is None:
        print("ERROR: tmux is not installed (required for board interaction).", file=sys.stderr)
        return 1

    sd = Path(args.sd_dir).resolve()
    if not sd.is_dir():
        print(f"ERROR: SD directory not found: {sd}", file=sys.stderr)
        return 1
    for required in ("a.xclbin", "host.exe"):
        if not (sd / required).exists():
            print(f"WARNING: {required} not found in {sd}", file=sys.stderr)

    ip, ip_src = resolve_ip(args)
    target = board_target(args.user, ip)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Keep the log/marker OUT of sd -- the whole sd dir is scp'd to the board, so anything left
    # there would be copied over (and re-copied next run). Default: 2 levels above sd.
    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
    else:
        out_dir = sd.parents[1] if len(sd.parents) > 1 else sd.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / f"hwrun_{ts}.log"
    marker = out_dir / f".hwrun_{ts}.marker"
    q_log, q_sd = shlex.quote(str(log)), shlex.quote(str(sd))

    print(f"Board run: {target}  (ip from {ip_src})  sd={sd}  n_iter={args.n_iter}")
    print(f"  log:     {log}")
    print(f"  watch:   tmux attach -t {args.session}")

    if args.dry_run:
        print("\n[dry-run] would run, in the tmux pane:")
        print(f"  1. {copy_command(target, q_sd, args.remote, q_log)}")
        if not args.no_reboot:
            print(f"  2. {reboot_command(target, q_log)}   (then re-read IP + wait for ssh)")
        print(f"  3. {run_command(target, args.remote, args.n_iter, q_log)}   (timeout {args.timeout}s)")
        return 0

    # Make sure the board is reachable before doing anything. If ssh fails, pause and let the user
    # check the board, then retry -- its IP may have changed, so re-read the report file each time.
    while not board_reachable(args.user, ip):
        prompt_check_board(f"Cannot reach the board over ssh at {ip} (from {ip_src}).")
        ip, ip_src = resolve_ip(args)
    target = board_target(args.user, ip)

    log.write_text(f"# HW run {ts}  target={target}  sd={sd}  n_iter={args.n_iter}\n")

    # 1. Copy the SD files to the board. First stop any host.exe left running from a previous
    #    (e.g. hung) run -- a running executable is held open, so scp can't overwrite it.
    print("\nStep 1/3: copy SD files -> board")
    if not kill_remote_host(target):
        print("WARNING: host.exe still running on the board (could not stop it) -- "
              "copy will likely fail; try rebooting the board.", file=sys.stderr)
    if not run_in_tmux(args.session, copy_command(target, q_sd, args.remote, q_log),
                       args.copy_timeout, marker):
        print(f"ERROR: copy did not finish within {args.copy_timeout}s.", file=sys.stderr)
        return 1
    if "scp:" in log.read_text():     # scp only prints "scp:" lines on errors
        print("ERROR: scp reported errors -- copy incomplete (see log).", file=sys.stderr)
        return 1

    # 2. Reboot after the copy and wait for the board to return (its IP may change -> re-read).
    if not args.no_reboot:
        print("Step 2/3: reboot board")
        # Fire the reboot in its own session and don't wait for it -- the ssh connection just
        # drops as the board goes down (it would never "complete"). Kill it once the board is back.
        kill_session(args.session)
        tmux("new-session", "-d", "-s", args.session, reboot_command(target, q_log), check=True)
        new_ip = wait_for_board(args.user, REBOOT_SETTLE, args.reboot_wait,
                                fixed_ip=args.ip, ip_file=args.ip_file)
        kill_session(args.session)
        while not new_ip:
            prompt_check_board(f"Board did not come back within {args.reboot_wait}s (last IP {ip}). "
                               f"Check {Path(args.ip_file).expanduser()} for its new IP.")
            new_ip = wait_for_board(args.user, 0, args.reboot_wait,
                                    fixed_ip=args.ip, ip_file=args.ip_file)
        if new_ip != ip:
            print(f"  board came back at {new_ip} (was {ip})")
        ip, target = new_ip, board_target(args.user, new_ip)
    else:
        print("Step 2/3: reboot skipped (--no-reboot)")

    # 3. Run host.exe with a hang timeout; capture output to the log.
    print(f"Step 3/3: run ./host.exe a.xclbin {args.n_iter} on {target}  (timeout {args.timeout}s)")
    if not run_in_tmux(args.session, run_command(target, args.remote, args.n_iter, q_log),
                       args.timeout, marker):
        kill_remote_host(target)   # stop the hung host.exe so it doesn't block the next copy
        print(f"ERROR: no result within {args.timeout}s -- board hung; cancelled.", file=sys.stderr)
        print(f"  partial output: {log}", file=sys.stderr)
        return 2

    # Success = host.exe's own exit code (captured as "HWRUN_RC=<n>" in the log).
    rc_matches = re.findall(r"HWRUN_RC=(-?\d+)", log.read_text())
    print(f"\nDone. output -> {log}")
    if not rc_matches:
        print("RESULT: no exit code captured -- check the log")
        return 3
    rc = int(rc_matches[-1])
    print(f"RESULT: host.exe exit code {rc} ({'OK' if rc == 0 else 'FAILED'})")
    return 0 if rc == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
