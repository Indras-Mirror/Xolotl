#!/usr/bin/env bash
# install-boot.sh - load the Xolotl Direct modules at every boot.
#   make -C kernel/xolotl-direct && sudo kernel/xolotl-direct/install-boot.sh      install (again after a kernel or NVIDIA driver update)
#   sudo kernel/xolotl-direct/install-boot.sh remove                               undo
# Copies the built modules and the loader root-owned (root never runs a file a user can edit), adds the udev rule and the systemd unit.
# Modules that are loaded stay as they are until the next boot.
set -eu
cd "$(dirname "$(readlink -f "$0")")"
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
if [ "${1:-}" = remove ]; then
  systemctl disable --now xolotl-direct.service 2>/dev/null || true
  rm -f /etc/systemd/system/xolotl-direct.service /usr/local/sbin/xolotl-direct-load /etc/udev/rules.d/99-xolotl-direct.rules
  rm -f /usr/local/lib/xolotl-direct/{p2pgate,xolp2p,xolcard}.ko; rmdir /usr/local/lib/xolotl-direct 2>/dev/null || true
  systemctl daemon-reload; echo "removed"; exit 0
fi
for m in p2pgate xolp2p xolcard; do
  [ -f $m/$m.ko ] || { echo "$m/$m.ko is missing: make -C $PWD"; exit 1; }
  [ "$(modinfo -F vermagic $m/$m.ko | cut -d' ' -f1)" = "$(uname -r)" ] || { echo "$m.ko is for another kernel: make -C $PWD clean all"; exit 1; }
done
install -d -o root -g root -m 755 /usr/local/lib/xolotl-direct
for m in p2pgate xolp2p xolcard; do install -o root -g root -m 644 $m/$m.ko /usr/local/lib/xolotl-direct/; done
install -o root -g root -m 755 boot/xolotl-direct-load /usr/local/sbin/xolotl-direct-load
install -o root -g root -m 644 boot/xolotl-direct.service /etc/systemd/system/xolotl-direct.service
install -o root -g root -m 644 99-xolotl-direct.rules /etc/udev/rules.d/99-xolotl-direct.rules
udevadm control --reload
systemctl daemon-reload
systemctl enable xolotl-direct.service
/usr/local/sbin/xolotl-direct-load      # what is not loaded yet, now
ls -l /dev/p2pgate /dev/xolp2p /dev/xolcard
echo "installed: the modules load at every boot. Undo: sudo $PWD/install-boot.sh remove"
