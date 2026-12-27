"""Read official ASCII BSDS annotations and produce row-major block labels."""
import hashlib
from pathlib import Path

import cv2
import numpy as np


def checked_bytes(path, digest):
    path = Path(path)
    if "holdout_locked" in path.parts or "holdout_locked" in path.resolve().parts:
        raise ValueError("locked data forbidden")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"checksum mismatch: {path.name}")
    return data


def parse_seg(data, image=None, user=None):
    header, sep, body = data.decode("ascii").replace("\r\n", "\n").partition("\ndata\n")
    if not sep or not header.startswith("format ascii"):
        raise ValueError("invalid ASCII segmentation")
    fields = dict(line.split(maxsplit=1) for line in header.splitlines())
    if image is not None and fields["image"] != str(image):
        raise ValueError("wrong image")
    if user is not None and fields["user"] != str(user):
        raise ValueError("wrong annotator")
    h, w, k = (int(fields[name]) for name in ("height", "width", "segments"))
    runs = np.loadtxt(body.splitlines(), dtype=np.int64, ndmin=2)
    seg, row, start, end = runs.T
    if (len(runs) == 0 or seg.min() < 0 or seg.max() >= k or row.min() < 0
            or row.max() >= h or start.min() < 0 or end.max() >= w or (start > end).any()):
        raise ValueError("invalid segmentation run")
    order = np.argsort(row*w + start)
    left = (row*w + start)[order]
    right = (row*w + end)[order]
    if left[0] or right[-1] != h*w-1 or not np.array_equal(left[1:], right[:-1]+1):
        raise ValueError("incomplete or overlapping segmentation")
    return np.repeat(seg[order], right-left+1).reshape(h, w)


def blocks(x):
    h, w = x.shape[:2]
    rows, cols = h//8, w//8
    return x[:rows*8, :cols*8].reshape(rows, 8, cols, 8, *x.shape[2:]).swapaxes(1, 2)


def boundary_labels(seg):
    edge = np.zeros(seg.shape, np.uint8)
    edge[:, :-1] |= seg[:, :-1] != seg[:, 1:]
    edge[:-1, :] |= seg[:-1, :] != seg[1:, :]
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    density = blocks(cv2.dilate(edge, disk)).mean(axis=(2, 3))
    return (density > .10).ravel()


def annotation(record, index, shape):
    # Manifest order is lexicographic by path; keep digests paired with files.
    path = Path(record["human_seg_paths"][index])
    data = checked_bytes(path, record["human_seg_sha256s"][index])
    seg = parse_seg(data, record["image_id"], path.parent.name)
    if seg.shape != shape:
        raise ValueError("image and label geometries differ")
    return boundary_labels(seg)
