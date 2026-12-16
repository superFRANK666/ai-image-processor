"""Self-contained glTF 2.0 for the editor's coloured triangle surfaces."""

import base64
import json
import math
import struct

import numpy as np


def _linear_rgb(colors):
    # Mesh3D stores normalized sRGB. glTF vertex colors multiply in linear space.
    rgb = np.clip(colors, 0, 1)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _unit_normals(normals):
    size = np.linalg.norm(normals, axis=1)
    valid = size > 1e-10
    values = np.zeros_like(normals, dtype=np.float32)
    values[valid] = normals[valid] / size[valid, None]
    values[~valid, 2] = 1.0
    return values


def _turntable(axis, duration, add):
    """Four quarter turns avoid the zero-length arc between equivalent endpoints."""
    if axis not in ("x", "y", "z") or not math.isfinite(duration) or duration <= 0:
        raise ValueError("请指定旋转轴和有效时长")
    times = np.linspace(0, duration, 5, dtype=np.float32)
    if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("动画时长超出支持的范围")
    half_angles = np.linspace(0, np.pi, len(times))
    rotations = np.zeros((len(times), 4), np.float32)
    rotations[:, "xyz".index(axis)] = np.sin(half_angles)
    rotations[:, 3] = np.cos(half_angles)
    return {
        "name": "Turntable",
        "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}],
        "samplers": [
            {
                "input": add(times, "SCALAR", bounds=True),
                "output": add(rotations, "VEC4"),
                "interpolation": "LINEAR",
            }
        ],
    }


def write_gltf(mesh, path, *, binary, rotation=None):
    """Write a single scene, one mesh and an optional (axis, seconds) animation."""
    vertices, faces = mesh.vertices, mesh.faces
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or mesh.normals.shape != vertices.shape
        or mesh.colors.shape != vertices.shape
        or not all(np.isfinite(a).all() for a in (vertices, mesh.normals, mesh.colors))
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or not np.issubdtype(faces.dtype, np.integer)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("网格包含无效的顶点、法线、颜色或面索引")

    views, accessors = [], []
    buffer = bytearray()

    def add(values, kind, *, target=None, bounds=False):
        # Every accessor has its own 4-byte-aligned, tightly packed buffer view.
        indices = target == 34963
        values = np.ascontiguousarray(values, dtype="<u4" if indices else "<f4")
        view = {"buffer": 0, "byteOffset": len(buffer), "byteLength": values.nbytes}
        if target:
            view["target"] = target
        data = {
            "bufferView": len(views),
            "count": len(values),
            "componentType": 5125 if indices else 5126,
            "type": kind,
        }
        if bounds:
            data["min"] = np.atleast_1d(values.min(axis=0)).tolist()
            data["max"] = np.atleast_1d(values.max(axis=0)).tolist()
        buffer.extend(memoryview(values).cast("B"))
        views.append(view)
        accessors.append(data)
        return len(accessors) - 1

    primitive = {
        "attributes": {
            "POSITION": add(vertices, "VEC3", target=34962, bounds=True),
            "NORMAL": add(_unit_normals(mesh.normals), "VEC3", target=34962),
            "COLOR_0": add(_linear_rgb(mesh.colors), "VEC3", target=34962),
        },
        "indices": add(faces.ravel(), "SCALAR", target=34963),
        "material": 0,
    }
    document = {
        "asset": {"version": "2.0", "generator": "AI Image Processor"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "materials": [
            {
                "doubleSided": True,
                "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
            }
        ],
        "accessors": accessors,
        "bufferViews": views,
    }
    if rotation is not None:
        document["animations"] = [_turntable(*rotation, add)]
    document["buffers"] = [{"byteLength": len(buffer)}]
    if not binary:
        document["buffers"][0]["uri"] = (
            "data:application/octet-stream;base64,"
            + base64.b64encode(buffer).decode("ascii")
        )
    header = json.dumps(document, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    with open(path, "wb") as stream:
        if not binary:
            stream.write(header)
            return
        header += b" " * (-len(header) % 4)
        # All binary elements are float32 or uint32, so no trailing BIN pad is needed.
        total = 12 + 8 + len(header) + 8 + len(buffer)
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, total, len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(buffer), b"BIN\x00"))
        stream.write(buffer)
