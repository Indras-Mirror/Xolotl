#!/usr/bin/env bash
# load.sh - checks the machine, then loads the Xolotl Direct modules until the next reboot (run with sudo).  At every boot: install-boot.sh.
#   sudo kernel/xolotl-direct/load.sh          load
#   sudo kernel/xolotl-direct/load.sh unload   unload (stop Xolotl first)
# p2pgate + xolp2p = NVMe direct, p2pgate + xolcard = card to card.  Nothing is installed and the NVIDIA driver is not touched.
set -eu
cd "$(dirname "$(readlink -f "$0")")"
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
MODS="p2pgate xolp2p xolcard"
if [ "${1:-}" = unload ]; then
  for m in xolcard xolp2p p2pgate; do [ ! -d /sys/module/$m ] || rmmod $m || { echo "$m is still in use: stop Xolotl, wait ~15 s, try again"; exit 1; }; done
  echo "unloaded"; exit 0
fi
grep -q '^CONFIG_PCI_P2PDMA=y' "/boot/config-$(uname -r)" 2>/dev/null || echo "warning: CONFIG_PCI_P2PDMA=y not found in /boot/config-$(uname -r)"
bar=$(nvidia-smi -q 2>/dev/null | awk '/BAR1 Memory Usage/{f=1} f&&/Total/{if($3>m)m=$3; f=0} END{print m}')
[ -n "$bar" ] && [ "$bar" -ge 4096 ] || { echo "BAR1 is ${bar:-?} MiB: turn on Above 4G Decoding + Re-Size BAR in the BIOS"; exit 1; }
for m in $MODS; do
  [ -d /sys/module/$m ] && continue
  [ -f $m/$m.ko ] || { echo "build first: make -C $PWD"; exit 1; }
  [ "$(modinfo -F vermagic $m/$m.ko | cut -d' ' -f1)" = "$(uname -r)" ] || { echo "$m.ko is for another kernel: make -C $PWD clean all"; exit 1; }
  insmod $m/$m.ko
done
for i in 1 2 3 4 5; do [ -e /dev/xolcard ] && break; sleep 0.2; done
udevadm settle -t 5 || true      # udev sets a new node to root-only a moment after it appears
for m in $MODS; do chgrp disk /dev/$m; chmod 0660 /dev/$m; ls -l /dev/$m; done
echo "loaded (BAR1 ${bar} MiB). Your user needs group 'disk' (docs/XOLOTL_DIRECT.md)."
