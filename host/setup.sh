#!/usr/bin/env bash
# Prepares Ubuntu on the KR260 for the chip (make board-setup, as root): the kernel's option mem=1408M, so that Linux uses only
# the memory below 0x5800_0000 (LOWER in host/chip.py) and leaves the rest of both windows to the chip. Linux fills the memory
# from the lowest address up, so the limit keeps it out of the end of the lower window and out of the whole upper window.
# Running it again changes nothing. With --undo (make board-undo), takes the option away. Either way: restart the board after.
#
# Not tried on a real board yet. SETTINGS, BOOT_SCRIPT and FLASH_KERNEL are for the tests.
set -euo pipefail

settings=${SETTINGS:-/etc/default/flash-kernel}
boot_script=${BOOT_SCRIPT:-/boot/firmware/boot.scr.uimg}
flash_kernel=${FLASH_KERNEL:-flash-kernel}
option=mem=1408M

[[ -f $settings ]] || { echo "error: no $settings: is this Ubuntu for the Kria boards?" >&2; exit 1; }
grep -q '^LINUX_KERNEL_CMDLINE="[^"]*"$' "$settings" || { echo "error: no line LINUX_KERNEL_CMDLINE=\"...\" in $settings" >&2; exit 1; }

if [[ ${1:-} == --undo ]]; then
  sed -i "/^LINUX_KERNEL_CMDLINE=/s/ $option//" "$settings"
  "$flash_kernel"
  if grep -qa "$option" "$boot_script"; then echo "error: $option is still in $boot_script" >&2; exit 1; fi
  echo "Linux gets all its memory back after a restart: sudo reboot"
  exit
fi

if grep -q '^LINUX_KERNEL_CMDLINE="[^"]*mem=' "$settings" && ! grep -q "^LINUX_KERNEL_CMDLINE=\"[^\"]* $option[ \"]" "$settings"; then
  echo "error: $settings already has another mem= option; remove it first" >&2
  exit 1
fi
if ! grep -q "^LINUX_KERNEL_CMDLINE=\"[^\"]* $option[ \"]" "$settings"; then
  cp "$settings" "$settings.before-openvlm"
  sed -i "s/^LINUX_KERNEL_CMDLINE=\"\([^\"]*\)\"\$/LINUX_KERNEL_CMDLINE=\"\1 $option\"/" "$settings"
fi
"$flash_kernel"
grep -qa "$option" "$boot_script" || { echo "error: $option did not reach $boot_script" >&2; exit 1; }
echo "Ready. Restart the board now: sudo reboot. Then cat /proc/cmdline shows $option."
