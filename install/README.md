# install — Install EwokOS onto another boot medium

`install` is a user-space installer: it clones the EwokOS system from the
current boot medium onto another medium (on qcom8gen3: SD card -> M.2
NVMe); after installation the target medium is a bootable EwokOS disk.
Two front ends are included:

- **CLI** `/bin/install` — for console / SSH use;
- **GUI** `/apps/xinstall/xinstall` — desktop graphical installer; both
  front ends drive the same clone engine.

The tool **ships its own device drivers**: each machine's backend links
the user-space drivers from that machine's BSP libraries directly
(qcom8gen3: SDCC2 SD card driver + NVMe polling driver), independent of
the running `sdfsd` / storage daemons; all reads and writes are raw
sector IO — the same model as `sdupdate` / `espwrite`.

## Installation model: 1:1 LBA clone

Installation moves the source disk's GPT layout to the target disk as-is:

1. **Protective MBR + primary GPT**: read from the source disk
   (LBA 0/1/2..), written to the same LBAs on the target; only the
   primary GPT header's `alternate_lba` is patched to point at the end
   of the target disk, and the header CRC32 is recomputed.
2. **Partition data**: each in-use partition is copied block by block
   over the same LBA range (SD -> NVMe); by default every block is read
   back from the target and compared right after writing.
3. **Backup GPT**: the entry array stays at `last_usable_lba + 1` (same
   as the source); the backup header is written to the **target disk's**
   last LBA (migrated automatically when source and target capacities
   differ), with `my_lba` / `alternate_lba` / `entry_lba` patched
   accordingly and CRCs recomputed.

After cloning, the target's partition contents are byte-for-byte
identical to the source's; extra tail space on a larger target stays
free (no ext3 resizing).

## qcom8gen3: installing from SD card to NVMe

qcom8gen3 boot chain: on-board EDK2 firmware (SPI NOR) -> `BOOTAA64.EFI`
on the boot medium's ESP -> `KERNEL.BIN` on the same volume (and optional
`ROOTFS.IMG`) -> root filesystem (ext3 partition on SD, or the
ROOTFS.IMG RAM disk inside the ESP). The firmware has already initialized
the PCIe controller and trained the link before ExitBootServices, so the
user-space NVMe driver
(`machines/qcom/8gen3/system/libs/bsp/src/nvme.c`) only needs to walk
ECAM, map BAR0 and run polling queues.

Booting from NVMe after installation: in the firmware boot menu
(F12 / Boot Maintenance Manager -> Boot From File) select
`\EFI\BOOT\BOOTAA64.EFI` on the NVMe.

## GUI usage (xinstall)

Launch `xinstall` on the board's desktop (app directory apps/xinstall);
the window, top to bottom:

- **Device panel**: source / target device names, probed model and
  capacity (shows "not probed" before probing);
- **Partition list**: after Scan, lists all in-use GPT partitions of the
  source disk (type / LBA range / size / name);
- **Progress bar**: current phase label (partition name / GPT),
  done / total MiB, percentage, live speed;
- **Log area**: scrolling per-step results (green success / red failure);
- **Buttons**: Scan (probe) -> Install -> Verify (compare) -> Exit.

Clicking Install pops a confirmation dialog (warns that the target disk
will be fully overwritten, and whether it already has a GPT); writing
starts only after confirmation. A completion dialog appears when done,
suggesting a reboot. All block IO runs in small budgeted steps inside the
window timer callback (`clone_step` <= 20ms per tick) so the event loop
stays responsive; buttons are disabled while running and the window
refuses to close (prevents quitting halfway).

## CLI usage

```sh
install scan                        # enumerate source/target devices, print both GPTs
install plan                        # dry run: show what would be copied + capacity check
install disk [--force] [--no-verify]
                                    # full install: GPT + all partitions (SD -> NVMe)
install part <n> [--no-verify]      # clone only partition n
install boot [--no-verify]          # clone only the EFI system partition (ESP)
install verify                      # post-install full comparison of all partitions
```

If the target disk already has a GPT, `disk` refuses to run and requires
`--force` to explicitly confirm overwriting. The target capacity must fit
the source layout (including the tail after backup-GPT migration);
`plan` pre-checks this.

Typical flow:

```sh
install scan            # confirm both SD and NVMe are present, note the layout
install disk            # clone, with per-block read-back verification by default
install verify          # (optional) second full comparison
reboot                  # important: see below
```

## Caveats

- **Reboot after installation**: SDCC2 probing re-initializes the SD
  bus; the running system should not keep using the card afterwards
  (same constraint as `espwrite` / `sdupdate`). This also applies when
  the GUI runs on the desktop — a brief desktop stutter during SD
  re-probing is expected.
- The target disk is **fully overwritten**; the CLI guards this with
  `--force` + a 3-second warning, the GUI with a confirmation dialog.
- NVMe supports only 512-byte logical blocks (enforced at driver init);
  the whole tool addresses 512-byte sectors.
- The driver has no NVMe FLUSH command; durability is guaranteed by
  "write + read-back compare". A power loss during installation may
  leave a half-written layout — just rerun `install disk --force`
  (or Install again in the GUI).
- The source disk must have a GPT (MBR-only media is not supported yet);
  `scan` reports this explicitly.
- Must run directly on the board (rootfs or PXE / RAM-disk environments
  both work; on a RAM-disk boot `bsp_sd_init_physical()` force-probes
  the physical card).

## Build

The backend depends on the machine BSP and is only built for the
matching HW:

```sh
make -C projects install ARCH=aarch64 HW=8gen3
# products: /bin/install (CLI) and /apps/xinstall/xinstall (GUI)
#           in the machines/qcom/8gen3 SDK rootfs
```

## Adding a new machine

Register a backend in `src/mach/mach.c` and provide two blockdevs
(`include/install/blockdev.h`): `source` (the current boot medium) and
`target` (the installation medium). GPT parsing / cloning / verification
are all machine-independent; the CLI and GUI gain the new machine
automatically. raspi5 already has a user-space NVMe driver
(`machines/raspi5/system/libs/bsp/src/bsp_nvme.c`); adding an SD backend
is enough to hook it up.

## Code layout

```text
projects/install/
├── Makefile                 # builds CLI and GUI, links -lbsp -lsd
├── include/install/
│   ├── blockdev.h           # raw block device interface (6-function vtable + detail)
│   ├── gpt.h                # GPT read/write/clone interface
│   ├── copy.h               # stepped copy job engine + blocking wrapper
│   └── clone.h              # multi-partition runner (write GPT -> partitions -> backup GPT)
├── src/
│   ├── main.c               # CLI: scan/plan/disk/part/boot/verify
│   ├── gpt.c                # GPT parsing, CRC32, header patching, backup-GPT migration
│   ├── copy.c               # 1 MiB chunked jobs (budget), progress, comparison
│   ├── clone.c              # state-machine runner shared by GUI/CLI
│   └── mach/
│       ├── mach.c           # machine backend registry
│       └── qcom8gen3.c      # SD (libsd/SDCC2) + NVMe (bsp/nvme.c) backend
└── gui/
    └── xinstall.cc          # widget++ graphical front end (info/list/progress/log)
```

Engine layering: `copy_step(job, budget_ms)` is the smallest execution
unit (single job, time-bounded); `clone_step(runner, budget_ms)` schedules
the whole "GPT -> partitions -> backup GPT" flow on top of it. The CLI
uses a blocking loop with a large budget, the GUI a window timer with a
small budget — exactly the same code path.