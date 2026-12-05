#!/bin/bash
# Put the probe driver (901-sta-probe.patch, build f4c2883315aa) on the AP, or put the AP's own
# driver (build 9b8ffb8ca4e4) back.
#
# Run it on the bench host (cnc-rpi), where `ssh mmap` reaches the AP:
#   deploy.sh install <morse.ko>   save the AP's driver (on the AP and on this host), install the
#                                  new one, reboot the AP, and check it runs the new build
#   deploy.sh rollback             put the saved driver back, reboot, and check
#   deploy.sh status               what the AP runs now, and where the saved copies are
#
# Only morse.ko changes. The patch touches nothing that goes into dot11ah.ko, so the AP keeps its
# own. Nothing on the AP changes until every check has passed: the file carries the probe's build
# id, it was built for the AP's kernel (the same vermagic and dependencies as the AP's own driver),
# there is room for it, and it arrived intact.
#
# The probe starts switched off, and a reboot switches it off again. Until `ap_probe.py --enable`
# turns it on, the new driver does what the old one did, plus one branch per received frame.
#
# The reboot drops every station until it rejoins, and a rejoining station takes whatever TWT
# slot is free. So afterwards, push the schedule (./scripts/demo.sh config 1), as after any reboot.
set -euo pipefail

AP=${AP:-mmap}
NEW_ID=f4c2883315aa
OLD_ID=9b8ffb8ca4e4
KEEP=${KEEP:-$HOME/probe/ap-driver-backup}   # this host's copy of the AP's own driver
AP_KEEP=/root/morse.ko.$OLD_ID               # the AP's copy, on its writable overlay
# shellcheck disable=SC2016  # expanded on the AP, not here
MOD='/lib/modules/$(uname -r)/morse.ko'
STEP=${STEP:-3}                              # seconds between polls while the AP reboots
DOWN_LIMIT=${DOWN_LIMIT:-90}
UP_LIMIT=${UP_LIMIT:-300}
LOAD_LIMIT=${LOAD_LIMIT:-90}

die() { echo "STOP  $*" >&2; exit 1; }
say() { echo "== $*"; }
ok()  { echo "   ok  $*"; }

# A fresh connection every time. A shared control socket outlives an AP reboot with a dead
# master behind it, and ssh then waits on it forever (scripts/roster.sh, in the hardware repo).
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ControlMaster=no -o ControlPath=none)
ssh_ap() { timeout 60 "${SSH[@]}" -n "$AP" "$@"; }    # no stdin
ssh_in() { timeout 120 "${SSH[@]}" "$AP" "$@"; }      # stdin goes to the AP, to send a file

reachable() { timeout 20 "${SSH[@]}" -n "$AP" true >/dev/null 2>&1; }
down()      { ! reachable; }
build_id()  { ssh_ap 'cat /sys/module/morse/parameters/build_id 2>/dev/null' 2>/dev/null | tr -d '\r\n' || true; }
loaded()    { [ -n "$(build_id)" ]; }
ap_sha()    { ssh_ap "sha256sum $1" 2>/dev/null | cut -d' ' -f1 || true; }
sha()       { sha256sum "$1" | cut -d' ' -f1; }
# One field of a module's .modinfo: vermagic (the kernel it was built for) or depends.
modinfo_field() { grep -a -o "$1=[[:print:]]*" "$2" | sed -n 1p || true; }

# wait_until <seconds> <command...>: poll until the command succeeds, or give up.
wait_until() {
    local limit=$1 start=$SECONDS
    shift
    until "$@"; do
        (( SECONDS - start < limit )) || return 1
        sleep "$STEP"
    done
}

reboot_and_check() {
    local want=$1 t0=$SECONDS id
    say "reboot the AP: every station drops, and rejoins within a minute or two"
    ssh_ap 'sync; reboot' >/dev/null 2>&1 || true
    # First see it go down, so the system that is still shutting down isn't read as the new one.
    wait_until "$DOWN_LIMIT" down \
        || die "the AP still answers $DOWN_LIMIT s after 'reboot', so it did not reboot. Look: ssh $AP uptime"
    ok "down"
    wait_until "$UP_LIMIT" reachable \
        || die "the AP has not come back after $UP_LIMIT s. Power-cycle it once, then: $0 status"
    ok "back after $((SECONDS - t0)) s"
    wait_until "$LOAD_LIMIT" loaded \
        || die "the AP is up, but the morse driver did not load. Look: ssh $AP 'dmesg | grep -i morse | tail -20'. To put the old driver back: $0 rollback"
    id=$(build_id)
    [ "$id" = "$want" ] || die "the AP runs driver build '$id', expected $want"
    ok "the AP runs driver build $id"
}

cmd_install() {
    local ko=${1:-}
    [ -n "$ko" ] || die "usage: $0 install <path to the new morse.ko>"
    [ -f "$ko" ] || die "no file $ko"

    say "1. the new driver: $ko"
    grep -a -q "$NEW_ID" "$ko" || die "$ko does not carry build id $NEW_ID, so it is not from the probe build"
    local new_vm new_dep
    new_vm=$(modinfo_field vermagic "$ko")
    new_dep=$(modinfo_field depends "$ko")
    [ -n "$new_vm" ] || die "$ko has no vermagic, so it is not a kernel module"
    ok "build id $NEW_ID, $new_vm"

    say "2. the AP ($AP)"
    reachable || die "cannot reach the AP over ssh. That alone says nothing about the AP: check its cable and power, then run this again"
    local cur kver
    cur=$(build_id)
    kver=$(ssh_ap 'uname -r' | tr -d '\r\n' || true)
    [ -n "$kver" ] || die "cannot read the AP's kernel version"
    ok "kernel $kver, driver build ${cur:-none loaded}"
    if [ "$cur" = "$NEW_ID" ]; then ok "the probe driver is already installed: nothing to do"; return 0; fi
    [ "$cur" = "$OLD_ID" ] || die "the AP runs driver build '${cur:-none}', not $OLD_ID, so something else changed it. Check with Ahmed before replacing it"

    say "3. built for this AP?"
    case "${new_vm#vermagic=}" in
        "$kver "*) ;;
        *) die "the new driver was built for '${new_vm#vermagic=}', and the AP runs kernel $kver" ;;
    esac
    local saved=$KEEP/morse.ko.$OLD_ID mod_sha
    mod_sha=$(ap_sha "$MOD")
    [ -n "$mod_sha" ] || die "cannot read the AP's driver file"
    mkdir -p "$KEEP"
    if [ ! -s "$saved" ]; then
        ssh_ap "cat $MOD" > "$saved.part" || die "could not copy the AP's driver to $saved"
        mv "$saved.part" "$saved"
    fi
    [ "$(sha "$saved")" = "$mod_sha" ] || die "$saved is not the driver the AP runs. Move it aside and run this again"
    [ "$(modinfo_field vermagic "$saved")" = "$new_vm" ] \
        || die "the new driver says '$new_vm', the AP's own driver says '$(modinfo_field vermagic "$saved")'"
    [ "$(modinfo_field depends "$saved")" = "$new_dep" ] \
        || die "the new driver needs '$new_dep', the AP's own driver needs '$(modinfo_field depends "$saved")'"
    ok "same kernel and same dependencies as the AP's own driver"

    say "4. room on the AP, and its own driver saved there too"
    local need avail
    need=$(( 2 * $(stat -c %s "$ko") / 1024 + 1024 ))
    # The free space of the AP's writable layer. BusyBox df refuses a file path ("can't find
    # mount point") on the overlay root, so read the mount table and pick /overlay, or / if the
    # image has no overlay. -P keeps each filesystem on one line.
    avail=$(ssh_ap 'df -kP' | awk '$NF=="/overlay"{o=$4} $NF=="/"{r=$4} END{print (o!="" ? o : r)}' || true)
    [[ "$avail" =~ ^[0-9]+$ ]] || die "cannot read the free space on the AP"
    (( avail > need )) || die "the AP has $avail KB free, and this needs about $need KB"
    ssh_ap "[ -s $AP_KEEP ] || cp $MOD $AP_KEEP; sync" || die "could not save the AP's driver on the AP"
    [ "$(ap_sha "$AP_KEEP")" = "$mod_sha" ] \
        || die "$AP_KEEP on the AP is not the driver it runs. Move it aside on the AP and run this again"
    ok "$avail KB free"
    ok "saved here as $saved"
    ok "saved on the AP as $AP_KEEP"

    say "5. send the new driver and install it"
    local new_sha
    new_sha=$(sha "$ko")
    ssh_in "cat > /tmp/morse.ko.new" < "$ko" || die "could not send $ko to the AP"
    [ "$(ap_sha /tmp/morse.ko.new)" = "$new_sha" ] || die "the copy on the AP is damaged. Nothing is installed; run this again"
    ssh_ap "cp /tmp/morse.ko.new $MOD && sync && rm -f /tmp/morse.ko.new" || die "could not install it on the AP"
    [ "$(ap_sha "$MOD")" = "$new_sha" ] || die "the AP's driver file is not the new driver after the copy. Put the old one back: $0 rollback"
    ok "installed"

    reboot_and_check "$NEW_ID"
    say "done. Next, from ~/HaLow-TWT-hardware-implementation:"
    echo "   ./scripts/demo.sh config 1                  # the schedule, as after any reboot"
    echo "   EXPECT_DRIVER=$NEW_ID ./scripts/preflight.sh"
    echo "   python3 ~/probe/ap_probe.py --roster config/stations.conf --enable --epochs 1"
    echo "   To undo all of this: $0 rollback"
}

cmd_rollback() {
    say "put the AP's own driver ($OLD_ID) back"
    reachable || die "cannot reach the AP over ssh. That alone says nothing about the AP: check its cable and power, then run this again"
    local cur saved=$KEEP/morse.ko.$OLD_ID want="" have
    cur=$(build_id)
    if [ "$cur" = "$OLD_ID" ]; then ok "the AP already runs $OLD_ID: nothing to do"; return 0; fi
    [ -z "$cur" ] || [ "$cur" = "$NEW_ID" ] \
        || die "the AP runs driver build '$cur', which this script did not install. Check with Ahmed"
    if [ -s "$saved" ]; then want=$(sha "$saved"); fi
    if ! ssh_ap "[ -s $AP_KEEP ]"; then
        [ -n "$want" ] || die "no saved driver: neither $AP_KEEP on the AP nor $saved here"
        ssh_in "cat > $AP_KEEP" < "$saved" || die "could not send $saved to the AP"
    fi
    have=$(ap_sha "$AP_KEEP")
    [ -z "$want" ] || [ "$have" = "$want" ] || die "$AP_KEEP on the AP differs from $saved here. Check with Ahmed"
    ssh_ap "cp $AP_KEEP $MOD && sync" || die "could not copy $AP_KEEP into place"
    [ "$(ap_sha "$MOD")" = "$have" ] || die "the AP's driver file is not the saved driver after the copy"
    ok "the saved driver is back in place"
    reboot_and_check "$OLD_ID"
    say "done. Push the schedule again: ./scripts/demo.sh config 1"
}

cmd_status() {
    reachable || die "cannot reach the AP ($AP) over ssh: check its cable and power"
    local cur
    cur=$(build_id)
    echo "AP $AP: kernel $(ssh_ap 'uname -r' | tr -d '\r\n'), driver build ${cur:-none loaded}"
    case "$cur" in
        "$NEW_ID") echo "  the probe driver; probe switch: $(ssh_ap 'cat /sys/module/morse/parameters/sta_probe 2>/dev/null' | tr -d '\r\n' || true) (1 = on)" ;;
        "$OLD_ID") echo "  the AP's own driver, without the probe" ;;
        *)         echo "  not a build this script knows" ;;
    esac
    if ssh_ap "[ -s $AP_KEEP ]"; then echo "  saved on the AP: $AP_KEEP"; else echo "  nothing saved on the AP yet"; fi
    if [ -s "$KEEP/morse.ko.$OLD_ID" ]; then echo "  saved here: $KEEP/morse.ko.$OLD_ID"; else echo "  nothing saved here yet"; fi
}

case "${1:-}" in
    install)  shift; cmd_install "$@" ;;
    rollback) cmd_rollback ;;
    status)   cmd_status ;;
    *)        sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
