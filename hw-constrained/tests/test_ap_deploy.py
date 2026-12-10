"""bench/ap-probe/deploy.sh against a stand-in AP.

The stand-in is an `ssh` on PATH that runs each remote command in a scratch directory laid out
like the AP's filesystem: /lib/modules/5.15.167/morse.ko, /root, /tmp and /sys/module/morse.
`reboot` takes it off the network for a second; when it comes back, the build id it reports is
the one in whatever morse.ko is installed, and a module marked BROKEN does not load at all.
"""

import os
import subprocess

import pytest

DEPLOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "bench", "ap-probe", "deploy.sh")
KVER = "5.15.167"


def module(build, vermagic=f"{KVER} SMP mod_unload aarch64", depends="mac80211,cfg80211,dot11ah",
           extra=b""):
    return (b"\x7fELF\x02\x01\x01\0" + f"buildid:{build}\0{build}\0".encode()
            + f"vermagic={vermagic}\0depends={depends}\0license=GPL\0".encode() + b"\xa5" * 4000 + extra)


OLD = module("9b8ffb8ca4e4")
NEW = module("f4c2883315aa")

FAKE_SSH = r"""#!/bin/bash
R=__ROOT__
echo "$*" >> $R/log
[ -f $R/unreachable ] && exit 255
if [ -f $R/down_until ]; then
    [ "$(date +%s%N)" -lt "$(cat $R/down_until)" ] && exit 255
    rm -f $R/down_until
    ko=$R/lib/modules/__KVER__/morse.ko
    if grep -a -q BROKEN $ko; then rm -f $R/sys/module/morse/parameters/build_id
    else grep -a -o -m1 'buildid:[0-9a-f]*' $ko | cut -d: -f2 > $R/sys/module/morse/parameters/build_id; fi
fi
fns='uname(){ echo __KVER__; }; sync(){ :; }
reboot(){ echo $(( $(date +%s%N) + 1000000000 )) > __ROOT__/down_until
          rm -f __ROOT__/sys/module/morse/parameters/build_id; echo x >> __ROOT__/reboots; }
df(){ local a; for a in "$@"; do case "$a" in -*) ;; *) echo "df: $a: can'"'"'t find mount point" >&2; return 1 ;; esac; done
      a=$(cat __ROOT__/avail 2>/dev/null || echo 90000)
      printf "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/root 40960 40960 0 100%% /rom\n"
      printf "tmpfs 1974128 1200 1972928 0%% /tmp\n/dev/loop0 60000 1000 %s 2%% /overlay\n" "$a"
      printf "overlayfs:/overlay 60000 1000 %s 2%% /\n" "$a"; }'
cmd=$(printf '%s' "${@: -1}" | sed -E 's#(^|[ ;|&(><])/(lib|root|tmp|sys)/#\1__ROOT__/\2/#g')
exec bash -c "$fns
$cmd"
"""


class Bench:
    def __init__(self, tmp_path, ap_module=OLD):
        self.root = tmp_path / "ap"
        for d in (f"lib/modules/{KVER}", "root", "tmp", "sys/module/morse/parameters"):
            (self.root / d).mkdir(parents=True)
        self.ap_module.write_bytes(ap_module)
        build = ap_module.split(b"buildid:")[1][:12].decode()
        (self.root / "sys/module/morse/parameters/build_id").write_text(build + "\n")
        bindir = tmp_path / "bin"
        bindir.mkdir()
        ssh = bindir / "ssh"
        ssh.write_text(FAKE_SSH.replace("__ROOT__", str(self.root)).replace("__KVER__", KVER))
        ssh.chmod(0o755)
        self.keep = tmp_path / "keep"
        self.tmp = tmp_path
        self.env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", KEEP=str(self.keep),
                        HOME=str(tmp_path), STEP="0.05", DOWN_LIMIT="5", UP_LIMIT="10", LOAD_LIMIT="2")

    @property
    def ap_module(self):
        return self.root / f"lib/modules/{KVER}/morse.ko"

    @property
    def build_id(self):
        p = self.root / "sys/module/morse/parameters/build_id"
        return p.read_text().strip() if p.exists() else None

    @property
    def reboots(self):
        p = self.root / "reboots"
        return len(p.read_text().split()) if p.exists() else 0

    def file(self, name, data):
        p = self.tmp / name
        p.write_bytes(data)
        return str(p)

    def run(self, *args):
        return subprocess.run(["bash", DEPLOY, *args], env=self.env, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=120)


def test_install_saves_the_old_driver_twice_then_installs_and_reboots(tmp_path):
    b = Bench(tmp_path)
    r = b.run("install", b.file("morse.ko", NEW))
    assert r.returncode == 0, r.stdout + r.stderr
    assert b.ap_module.read_bytes() == NEW and b.build_id == "f4c2883315aa" and b.reboots == 1
    assert (b.root / "root/morse.ko.9b8ffb8ca4e4").read_bytes() == OLD
    assert (b.keep / "morse.ko.9b8ffb8ca4e4").read_bytes() == OLD
    assert not (b.root / "tmp/morse.ko.new").exists()
    assert "the AP runs driver build f4c2883315aa" in r.stdout and "demo.sh config 1" in r.stdout
    # A second run sees it is done and leaves the AP alone.
    r = b.run("install", b.file("morse.ko", NEW))
    assert r.returncode == 0 and "already installed" in r.stdout and b.reboots == 1


def test_rollback_puts_the_old_driver_back(tmp_path):
    b = Bench(tmp_path)
    assert b.run("install", b.file("morse.ko", NEW)).returncode == 0
    r = b.run("rollback")
    assert r.returncode == 0, r.stdout + r.stderr
    assert b.ap_module.read_bytes() == OLD and b.build_id == "9b8ffb8ca4e4" and b.reboots == 2
    assert "demo.sh config 1" in r.stdout
    r = b.run("rollback")
    assert r.returncode == 0 and "nothing to do" in r.stdout and b.reboots == 2


def test_rollback_uses_this_hosts_copy_when_the_ap_lost_its_own(tmp_path):
    b = Bench(tmp_path)
    assert b.run("install", b.file("morse.ko", NEW)).returncode == 0
    (b.root / "root/morse.ko.9b8ffb8ca4e4").unlink()
    r = b.run("rollback")
    assert r.returncode == 0, r.stdout + r.stderr
    assert b.ap_module.read_bytes() == OLD and b.build_id == "9b8ffb8ca4e4"


def test_a_driver_that_does_not_load_is_reported_and_can_be_rolled_back(tmp_path):
    b = Bench(tmp_path)
    broken = module("f4c2883315aa", extra=b"BROKEN")
    r = b.run("install", b.file("morse.ko", broken))
    assert r.returncode == 1 and "did not load" in r.stderr and "rollback" in r.stderr
    assert b.build_id is None
    r = b.run("rollback")
    assert r.returncode == 0, r.stdout + r.stderr
    assert b.ap_module.read_bytes() == OLD and b.build_id == "9b8ffb8ca4e4"


@pytest.mark.parametrize("new, why", [
    (OLD, "not from the probe build"),
    (module("f4c2883315aa", vermagic="5.15.150 SMP mod_unload aarch64"), "built for '5.15.150"),
    (module("f4c2883315aa", vermagic=f"{KVER} SMP preempt mod_unload aarch64"), "AP's own driver says"),
    (module("f4c2883315aa", depends="mac80211,cfg80211"), "needs 'depends=mac80211,cfg80211'"),
    (b"just some bytes f4c2883315aa", "not a kernel module"),
])
def test_install_refuses_a_driver_not_built_for_this_ap(tmp_path, new, why):
    b = Bench(tmp_path)
    r = b.run("install", b.file("morse.ko", new))
    assert r.returncode == 1 and why in r.stderr, r.stderr
    assert b.ap_module.read_bytes() == OLD and b.build_id == "9b8ffb8ca4e4" and b.reboots == 0


def test_install_leaves_a_driver_it_does_not_know_alone(tmp_path):
    b = Bench(tmp_path, ap_module=module("0123456789ab"))
    r = b.run("install", b.file("morse.ko", NEW))
    assert r.returncode == 1 and "Check with Ahmed" in r.stderr
    assert b.ap_module.read_bytes() == module("0123456789ab") and b.reboots == 0


def test_install_stops_when_the_ap_is_full(tmp_path):
    b = Bench(tmp_path)
    (b.root / "avail").write_text("100")
    r = b.run("install", b.file("morse.ko", NEW))
    assert r.returncode == 1 and "KB free" in r.stderr
    assert b.ap_module.read_bytes() == OLD and not (b.root / "root/morse.ko.9b8ffb8ca4e4").exists()


def test_install_refuses_a_stale_copy_on_this_host(tmp_path):
    b = Bench(tmp_path)
    b.keep.mkdir()
    (b.keep / "morse.ko.9b8ffb8ca4e4").write_bytes(module("9b8ffb8ca4e4", extra=b"other"))
    r = b.run("install", b.file("morse.ko", NEW))
    assert r.returncode == 1 and "is not the driver the AP runs" in r.stderr
    assert b.ap_module.read_bytes() == OLD and b.reboots == 0


def test_an_unreachable_ap_is_called_unreachable_not_broken(tmp_path):
    b = Bench(tmp_path)
    (b.root / "unreachable").touch()
    for args in (("install", b.file("morse.ko", NEW)), ("rollback",), ("status",)):
        r = b.run(*args)
        assert r.returncode == 1 and "cannot reach the AP" in r.stderr and "cable and power" in r.stderr
    assert b.ap_module.read_bytes() == OLD and b.reboots == 0


def test_status_says_what_the_ap_runs(tmp_path):
    b = Bench(tmp_path)
    r = b.run("status")
    assert r.returncode == 0 and "driver build 9b8ffb8ca4e4" in r.stdout and "without the probe" in r.stdout
    assert b.run("install", b.file("morse.ko", NEW)).returncode == 0
    r = b.run("status")
    assert "driver build f4c2883315aa" in r.stdout and "saved on the AP" in r.stdout and "saved here" in r.stdout


def test_ssh_never_reuses_a_control_socket(tmp_path):
    b = Bench(tmp_path)
    assert b.run("install", b.file("morse.ko", NEW)).returncode == 0
    calls = (b.root / "log").read_text().splitlines()
    assert calls and all("ControlPath=none" in c and "BatchMode=yes" in c for c in calls)
