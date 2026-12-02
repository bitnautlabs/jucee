#!/usr/bin/env python3
import ctypes
import os
import plistlib
import shutil
import struct
import subprocess
import sys
import tempfile
import time

MAC_EPOCH_OFFSET = 2082844800


def mac_time(unix_ts):
    val = int(unix_ts) + MAC_EPOCH_OFFSET
    return max(0, min(0xFFFFFFFF, val))


def encode_alias_v2(vol_name, mount_point, rel_parts):
    target_path = os.path.join(mount_point, *rel_parts)
    parent_path = os.path.dirname(target_path)
    st_file = os.stat(target_path)
    st_parent = os.stat(parent_path)
    st_vol = os.stat(mount_point)

    vol_b = vol_name.encode("utf-8")[:27]
    file_name = rel_parts[-1]
    file_b = file_name.encode("utf-8")[:63]
    parent_name = rel_parts[-2] if len(rel_parts) >= 2 else vol_name

    vol_ctime = mac_time(getattr(st_vol, "st_birthtime", st_vol.st_ctime))
    file_ctime = mac_time(getattr(st_file, "st_birthtime", st_file.st_ctime))

    tags = []

    def add_tag(tag_id, payload):
        pad = b"\x00" if (len(payload) & 1) else b""
        tags.append(struct.pack(">hH", tag_id, len(payload)) + payload + pad)

    add_tag(0, parent_name.encode("utf-8"))
    add_tag(1, struct.pack(">I", st_parent.st_ino & 0xFFFFFFFF))
    carbon_path = ":".join([vol_name] + list(rel_parts)).encode("utf-8")
    add_tag(2, carbon_path)

    file_u16 = file_name.encode("utf-16-be")
    add_tag(14, struct.pack(">H", len(file_u16) // 2) + file_u16)
    vol_u16 = vol_name.encode("utf-16-be")
    add_tag(15, struct.pack(">H", len(vol_u16) // 2) + vol_u16)

    posix_rel = ("/" + "/".join(rel_parts)).encode("utf-8")
    add_tag(18, posix_rel)
    add_tag(19, ("/Volumes/" + vol_name).encode("utf-8"))
    tags.append(struct.pack(">hH", -1, 0))

    tail = b"".join(tags)
    total_len = 150 + len(tail)

    header = struct.pack(
        ">4sHHHB27sI2sHIB63sII4s4shhIH10s",
        b"\x00\x00\x00\x00",
        total_len,
        2,
        0,
        len(vol_b),
        vol_b.ljust(27, b"\x00"),
        vol_ctime,
        b"H+",
        5,
        st_parent.st_ino & 0xFFFFFFFF,
        len(file_b),
        file_b.ljust(63, b"\x00"),
        st_file.st_ino & 0xFFFFFFFF,
        file_ctime,
        b"\x00\x00\x00\x00",
        b"\x00\x00\x00\x00",
        -1,
        -1,
        0x00000D02,
        0,
        b"\x00" * 10,
    )
    return header + tail


def encode_ds_record(filename, rec_id, rec_type, value):
    u16 = filename.encode("utf-16-be")
    head = struct.pack(">I", len(u16) // 2) + u16 + rec_id + rec_type
    if rec_type == b"blob":
        return head + struct.pack(">I", len(value)) + value
    if rec_type == b"long":
        return head + struct.pack(">I", value)
    if rec_type == b"type":
        return head + value
    raise ValueError(rec_type)


def write_ds_store(path, records):
    sorted_recs = sorted(records, key=lambda r: (r[0].lower(), r[1]))
    leaf_body = struct.pack(">II", 0, len(sorted_recs)) + b"".join(
        encode_ds_record(*r) for r in sorted_recs
    )
    if len(leaf_body) > 4096:
        raise ValueError("DS_Store leaf exceeds 4096 bytes")
    leaf_block = leaf_body.ljust(4096, b"\x00")

    dsdb_block = struct.pack(">IIIII", 2, 0, len(sorted_recs), 1, 4096).ljust(32, b"\x00")

    root_offset = 0x2000
    root_size = 0x800
    dsdb_offset = 0x40
    leaf_offset = 0x1000

    root_addr = root_offset | 11
    dsdb_addr = dsdb_offset | 5
    leaf_addr = leaf_offset | 12

    offsets_table = [root_addr, dsdb_addr, leaf_addr] + [0] * (256 - 3)
    toc = struct.pack(">IB4sI", 1, 4, b"DSDB", 1)

    free_lists = {k: [] for k in range(32)}
    free_lists[5].append(0x20)
    free_lists[6].append(0x80)
    free_lists[7].append(0x100)
    free_lists[8].append(0x200)
    free_lists[9].append(0x400)
    free_lists[10].append(0x800)
    free_lists[11].append(0x2800)

    free_bytes = bytearray()
    for k in range(32):
        entries = free_lists[k]
        free_bytes += struct.pack(">I", len(entries))
        for off in entries:
            free_bytes += struct.pack(">I", off)

    root_block = (
        struct.pack(">II", 3, 0)
        + struct.pack(">256I", *offsets_table)
        + toc
        + bytes(free_bytes)
    ).ljust(root_size, b"\x00")

    total_buddy_size = 0x3000
    buf = bytearray(4 + total_buddy_size)
    struct.pack_into(">I", buf, 0, 1)
    struct.pack_into(">4sIII16s", buf, 4, b"Bud1", root_offset, root_size, root_offset, b"\x00" * 16)
    buf[4 + dsdb_offset : 4 + dsdb_offset + 32] = dsdb_block
    buf[4 + leaf_offset : 4 + leaf_offset + 4096] = leaf_block
    buf[4 + root_offset : 4 + root_offset + root_size] = root_block

    with open(path, "wb") as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())


def set_finder_flag(path, flag_bit):
    libc = ctypes.CDLL("libc.dylib")
    path_b = os.fsencode(path)
    attr = b"com.apple.FinderInfo"
    buf = ctypes.create_string_buffer(32)
    got = libc.getxattr(path_b, attr, buf, 32, 0, 0)
    data = bytearray(buf.raw if got == 32 else b"\x00" * 32)
    flags = struct.unpack(">H", data[8:10])[0] | flag_bit
    struct.pack_into(">H", data, 8, flags)
    rc = libc.setxattr(path_b, attr, bytes(data), 32, 0, 0)
    if rc != 0:
        raise OSError(f"setxattr FinderInfo failed on {path}")


def run(cmd):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout)
        raise SystemExit(res.returncode)
    return res.stdout


def detach_volume(mount_point):
    for attempt in range(8):
        res = subprocess.run(
            ["hdiutil", "detach", mount_point],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if res.returncode == 0:
            return
        time.sleep(1.5 if attempt < 4 else 2.5)
    run(["hdiutil", "detach", "-force", mount_point])


def build_dmg(app_path, dmg_path, vol_name, icon_path, bg_path):
    app_name = os.path.basename(app_path.rstrip("/"))
    tmp_dir = tempfile.mkdtemp(prefix="jucee-dmg-")
    stage_dir = os.path.join(tmp_dir, "stage")
    mount_point = os.path.join(tmp_dir, "mnt")
    rw_dmg = os.path.join(tmp_dir, "rw.dmg")
    os.makedirs(stage_dir)
    os.makedirs(mount_point)
    mounted = False

    try:
        run(["ditto", app_path, os.path.join(stage_dir, app_name)])
        os.symlink("/Applications", os.path.join(stage_dir, "Applications"))
        if icon_path and os.path.isfile(icon_path):
            shutil.copy2(icon_path, os.path.join(stage_dir, ".VolumeIcon.icns"))
        if bg_path and os.path.isfile(bg_path):
            bg_dir = os.path.join(stage_dir, ".background")
            os.makedirs(bg_dir, exist_ok=True)
            shutil.copy2(bg_path, os.path.join(bg_dir, os.path.basename(bg_path)))

        app_kb = int(run(["du", "-sk", stage_dir]).split()[0])
        size_mb = max(48, (app_kb // 1024) + 64)

        for attempt in range(2):
            res = subprocess.run(
                [
                    "hdiutil",
                    "create",
                    "-volname",
                    vol_name,
                    "-fs",
                    "HFS+",
                    "-srcfolder",
                    stage_dir,
                    "-size",
                    f"{size_mb}m",
                    "-ov",
                    "-format",
                    "UDRW",
                    rw_dmg,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if res.returncode == 0:
                break
            if attempt == 0:
                time.sleep(5)
            else:
                sys.stderr.write(res.stdout)
                raise SystemExit(res.returncode)

        run(
            [
                "hdiutil",
                "attach",
                rw_dmg,
                "-readwrite",
                "-noverify",
                "-noautoopen",
                "-nobrowse",
                "-mountpoint",
                mount_point,
            ]
        )
        mounted = True

        if icon_path and os.path.isfile(os.path.join(mount_point, ".VolumeIcon.icns")):
            set_finder_flag(mount_point, 0x0400)
            set_finder_flag(os.path.join(mount_point, ".VolumeIcon.icns"), 0x4000)

        bwsp = plistlib.dumps(
            {
                "ContainerShowSidebar": False,
                "ShowPathbar": False,
                "ShowSidebar": False,
                "ShowStatusBar": False,
                "ShowTabView": False,
                "ShowToolbar": False,
                "SidebarWidth": 0,
                "WindowBounds": "{{200, 120}, {600, 408}}",
            },
            fmt=plistlib.FMT_BINARY,
        )

        icvp_dict = {
            "arrangeBy": "none",
            "backgroundColorBlue": 0.945,
            "backgroundColorGreen": 0.953,
            "backgroundColorRed": 0.965,
            "backgroundType": 1,
            "gridOffsetX": 0.0,
            "gridOffsetY": 0.0,
            "gridSpacing": 100.0,
            "iconSize": 112.0,
            "labelOnBottom": True,
            "showIconPreview": True,
            "showItemInfo": False,
            "textSize": 13.0,
            "viewOptionsVersion": 1,
        }

        records = [
            (".", b"vSrn", b"long", 1),
            (".", b"vstl", b"type", b"icnv"),
            (".", b"bwsp", b"blob", bwsp),
            (app_name, b"Iloc", b"blob", struct.pack(">II8s", 170, 192, b"\xFF\xFF\xFF\xFF\xFF\xFF\x00\x00")),
            ("Applications", b"Iloc", b"blob", struct.pack(">II8s", 430, 192, b"\xFF\xFF\xFF\xFF\xFF\xFF\x00\x00")),
            (".background", b"Iloc", b"blob", struct.pack(">II8s", 120, 640, b"\xFF\xFF\xFF\xFF\xFF\xFF\x00\x00")),
            (".VolumeIcon.icns", b"Iloc", b"blob", struct.pack(">II8s", 240, 640, b"\xFF\xFF\xFF\xFF\xFF\xFF\x00\x00")),
            (".DS_Store", b"Iloc", b"blob", struct.pack(">II8s", 360, 640, b"\xFF\xFF\xFF\xFF\xFF\xFF\x00\x00")),
            (".fseventsd", b"Iloc", b"blob", struct.pack(">II8s", 480, 640, b"\xFF\xFF\xFF\xFF\xFF\xFF\x00\x00")),
        ]

        if bg_path and os.path.isfile(bg_path):
            bg_name = os.path.basename(bg_path)
            set_finder_flag(os.path.join(mount_point, ".background"), 0x4000)
            alias = encode_alias_v2(vol_name, mount_point, [".background", bg_name])
            icvp_dict["backgroundType"] = 2
            icvp_dict["backgroundImageAlias"] = alias
            records.append((".", b"BKGD", b"blob", b"PctB" + struct.pack(">I", len(alias)) + b"\x00\x00\x00\x00"))
            records.append((".", b"pict", b"blob", alias))

        records.append((".", b"icvp", b"blob", plistlib.dumps(icvp_dict, fmt=plistlib.FMT_BINARY)))
        write_ds_store(os.path.join(mount_point, ".DS_Store"), records)
        detach_volume(mount_point)
        mounted = False

        if os.path.exists(dmg_path):
            os.remove(dmg_path)
        run(
            [
                "hdiutil",
                "convert",
                rw_dmg,
                "-format",
                "UDZO",
                "-imagekey",
                "zlib-level=9",
                "-o",
                dmg_path,
            ]
        )
    finally:
        if mounted:
            try:
                detach_volume(mount_point)
            except BaseException:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.stderr.write("usage: build-dmg.py APP DMG VOLNAME ICON [BG]\n")
        raise SystemExit(2)
    build_dmg(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
        sys.argv[5] if len(sys.argv) > 5 else "",
    )
