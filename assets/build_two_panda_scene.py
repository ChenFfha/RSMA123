"""Assemble a two-arm Franka Panda scene XML from the mujoco_menagerie
panda.xml, adding task objects + per-plant cameras.

- U1 (left arm):  precision insertion task (peg -> hole, ~1 mm tol)
- U2 (right arm): coarse pick-and-place (box on table -> target pad, ~10 mm tol)

Run once to (re)generate `two_panda_scene.xml` alongside the panda assets.
"""
import copy
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
PANDA_XML = os.path.join(HERE, "franka_emika_panda", "panda.xml")
OUT_XML = os.path.join(HERE, "two_panda_scene.xml")

# Element-tag -> attributes that hold NAMES or REFS we must prefix.
# For references-from-attribute-position, we use parent context below.
NAME_ATTRS_BY_TAG = {
    "body":    ["name"],
    "geom":    ["name"],
    "site":    ["name"],
    "camera":  ["name"],
    "light":   ["name"],
    "general": ["name", "joint", "tendon"],
    "motor":   ["name", "joint", "tendon"],
    "fixed":   ["name"],            # tendon definition
    "exclude": ["body1", "body2"],
    "weld":    ["body1", "body2"],
}


def prefix_names(node, prefix, parent_tag=None):
    """In-place recursive rename of name/ref attributes under `node`.

    parent_tag is used to resolve the ambiguous <joint> element whose
    role depends on where it appears:
      inside <body>      -> definition:      name="..."
      inside <fixed>     -> tendon reference: joint="..."
      inside <equality>  -> equality:         joint1=... joint2=...
    """
    tag = node.tag
    if tag == "joint":
        if parent_tag in ("fixed",):
            if "joint" in node.attrib:
                node.set("joint", prefix + node.get("joint"))
        elif parent_tag == "equality":
            for k in ("joint1", "joint2"):
                if k in node.attrib:
                    node.set(k, prefix + node.get(k))
        else:  # definition inside <body>
            if "name" in node.attrib:
                node.set("name", prefix + node.get("name"))
    elif tag in NAME_ATTRS_BY_TAG:
        for attr in NAME_ATTRS_BY_TAG[tag]:
            if attr in node.attrib:
                node.set(attr, prefix + node.get(attr))

    for child in list(node):
        prefix_names(child, prefix, parent_tag=tag)


def extract(panda, section):
    """Return a list of copies of each <section> child under <mujoco>."""
    out = []
    for elem in panda.findall(section):
        out.append(copy.deepcopy(elem))
    return out


def wrap_arm(link0_body, prefix, pos):
    """Put the `<body name='link0'>` subtree inside an outer body so the
    whole arm can be positioned / oriented without touching link0's own
    transform (panda.xml ships link0 at the origin).
    """
    wrapper = ET.Element(
        "body",
        {"name": f"{prefix}base", "pos": f"{pos[0]} {pos[1]} {pos[2]}"},
    )
    wrapper.append(link0_body)
    return wrapper


def build():
    panda = ET.parse(PANDA_XML).getroot()

    # Shared blocks (meshes, materials, classes). Panda.xml wraps the
    # defaults tree in one <default> at the top level -- reuse verbatim.
    shared_defaults = panda.find("default")
    shared_asset    = panda.find("asset")
    shared_compiler = panda.find("compiler")

    # Per-arm blocks that will be cloned + prefixed.
    arm_wbody_links = []   # <body name="link0"> subtrees
    arm_tendons     = []
    arm_equalities  = []
    arm_contacts    = []
    arm_actuators   = []
    for elem in panda.find("worldbody"):
        if elem.tag == "body" and elem.get("name") == "link0":
            arm_wbody_links.append(elem)
    arm_tendons    = extract(panda, "tendon")
    arm_equalities = extract(panda, "equality")
    arm_contacts   = extract(panda, "contact")
    arm_actuators  = extract(panda, "actuator")

    ARMS = [
        ("u1_", (-0.5, 0.0, 0.0)),
        ("u2_", ( 0.5, 0.0, 0.0)),
    ]

    # ---- Build merged root ----
    root = ET.Element("mujoco", {"model": "rsma_two_panda"})

    # Compiler: point meshdir at the panda assets folder (relative).
    comp = copy.deepcopy(shared_compiler)
    comp.set("meshdir", "franka_emika_panda/assets")
    comp.set("autolimits", "true")
    root.append(comp)

    ET.SubElement(root, "option", {"integrator": "implicitfast", "timestep": "0.005"})

    # Statistic + visual (copied from scene.xml for usable default camera).
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "headlight", {
        "diffuse": "0.6 0.6 0.6", "ambient": "0.3 0.3 0.3", "specular": "0 0 0",
    })
    ET.SubElement(vis, "rgba", {"haze": "0.15 0.25 0.35 1"})
    ET.SubElement(vis, "global", {"azimuth": "120", "elevation": "-20"})
    ET.SubElement(root, "statistic", {"center": "0 0 0.3", "extent": "1.5"})

    # Shared defaults + assets
    root.append(copy.deepcopy(shared_defaults))
    merged_asset = copy.deepcopy(shared_asset)
    # Add ground texture
    ET.SubElement(merged_asset, "texture", {
        "type": "skybox", "builtin": "gradient",
        "rgb1": "0.3 0.5 0.7", "rgb2": "0 0 0",
        "width": "512", "height": "3072",
    })
    ET.SubElement(merged_asset, "texture", {
        "type": "2d", "name": "groundplane", "builtin": "checker",
        "mark": "edge", "rgb1": "0.2 0.3 0.4", "rgb2": "0.1 0.2 0.3",
        "markrgb": "0.8 0.8 0.8", "width": "300", "height": "300",
    })
    ET.SubElement(merged_asset, "material", {
        "name": "groundplane", "texture": "groundplane",
        "texuniform": "true", "texrepeat": "5 5", "reflectance": "0.2",
    })
    # Task-object colour materials (un-namespaced -> shared)
    ET.SubElement(merged_asset, "material", {"name": "peg_mat",    "rgba": "0.9 0.2 0.2 1"})
    ET.SubElement(merged_asset, "material", {"name": "hole_mat",   "rgba": "0.1 0.3 0.9 0.35"})
    ET.SubElement(merged_asset, "material", {"name": "box_mat",    "rgba": "0.2 0.7 0.3 1"})
    ET.SubElement(merged_asset, "material", {"name": "target_mat", "rgba": "0.9 0.9 0.1 0.35"})
    root.append(merged_asset)

    # ---- Worldbody ----
    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", {"pos": "0 0 2", "dir": "0 0 -1", "directional": "true"})
    ET.SubElement(wb, "geom", {
        "name": "floor", "size": "0 0 0.05",
        "type": "plane", "material": "groundplane",
    })
    # Simple mounting table for each arm
    ET.SubElement(wb, "geom", {
        "name": "u1_mount", "type": "box", "size": "0.15 0.15 0.05",
        "pos": "-0.5 0 -0.05", "rgba": "0.4 0.4 0.4 1",
    })
    ET.SubElement(wb, "geom", {
        "name": "u2_mount", "type": "box", "size": "0.15 0.15 0.05",
        "pos":  "0.5 0 -0.05", "rgba": "0.4 0.4 0.4 1",
    })

    # Two prefixed arms
    for prefix, pos in ARMS:
        link0 = copy.deepcopy(arm_wbody_links[0])
        prefix_names(link0, prefix)
        wb.append(wrap_arm(link0, prefix, pos))

    # ---- Task: U1 precision insertion ----
    # Peg (red cylinder, ~4 mm radius, 30 mm long) fixed to U1 end-effector
    # via a weld constraint targeting link7 after IK is driven; here we
    # simulate it as a floating body and use an <equality weld> to pin it
    # to u1_link7. For a first pass, we mount the peg as a child geom of
    # u1_link7 (tight, low DOF).  --> simpler: attach as geom to u1_link7.
    # Done by finding u1_link7 body in the tree and appending a child site.
    def _find_body(node, name):
        if node.tag == "body" and node.get("name") == name:
            return node
        for c in list(node):
            r = _find_body(c, name)
            if r is not None:
                return r
        return None

    u1_link7 = _find_body(wb, "u1_link7")
    if u1_link7 is not None:
        ET.SubElement(u1_link7, "geom", {
            "name": "u1_peg", "type": "cylinder",
            "size": "0.004 0.015", "pos": "0 0 0.12",
            "material": "peg_mat",
            "contype": "0", "conaffinity": "0",
        })
        ET.SubElement(u1_link7, "site", {
            "name": "u1_peg_tip", "pos": "0 0 0.135",
            "size": "0.002", "rgba": "1 0 0 1",
        })

    # Hole marker (blue ghost, stationary target in world frame)
    ET.SubElement(wb, "site", {
        "name": "u1_hole", "pos": "-0.4 0.35 0.15",
        "type": "cylinder", "size": "0.005 0.015",
        "material": "hole_mat",
    })

    # ---- Task: U2 pick-and-place ----
    # Free-floating box at a known start pose; ghost target pad.
    u2_box = ET.SubElement(wb, "body", {
        "name": "u2_box", "pos": "0.5 0.35 0.05",
    })
    ET.SubElement(u2_box, "freejoint", {"name": "u2_box_free"})
    ET.SubElement(u2_box, "geom", {
        "name": "u2_box_g", "type": "box",
        "size": "0.025 0.025 0.025", "material": "box_mat",
        "mass": "0.1",
    })
    ET.SubElement(wb, "site", {
        "name": "u2_target", "pos": "0.5 -0.15 0.025",
        "type": "box", "size": "0.03 0.03 0.02", "material": "target_mat",
    })

    # ---- Cameras: one per plant (fixed in world, 128x128 in runtime) ----
    ET.SubElement(wb, "camera", {
        "name": "cam_u1", "pos": "-0.5 -0.6 0.5",
        "xyaxes": "1 0 0 0 0.707 0.707", "fovy": "55",
    })
    ET.SubElement(wb, "camera", {
        "name": "cam_u2", "pos":  "0.5 -0.6 0.5",
        "xyaxes": "1 0 0 0 0.707 0.707", "fovy": "55",
    })

    # ---- Tendons (prefixed) ----
    for prefix, _ in ARMS:
        for t in arm_tendons:
            t_copy = copy.deepcopy(t)
            prefix_names(t_copy, prefix)
            root.append(t_copy)

    # ---- Equality constraints (prefixed) ----
    eq_root = ET.SubElement(root, "equality")
    for prefix, _ in ARMS:
        for eq in arm_equalities:
            for child in list(eq):
                child_copy = copy.deepcopy(child)
                prefix_names(child_copy, prefix, parent_tag="equality")
                eq_root.append(child_copy)

    # ---- Contact excludes (prefixed) ----
    for prefix, _ in ARMS:
        for ct in arm_contacts:
            ct_copy = copy.deepcopy(ct)
            prefix_names(ct_copy, prefix)
            root.append(ct_copy)

    # ---- Actuators (prefixed) ----
    act_root = ET.SubElement(root, "actuator")
    for prefix, _ in ARMS:
        for a in arm_actuators:
            for child in list(a):
                child_copy = copy.deepcopy(child)
                prefix_names(child_copy, prefix)
                act_root.append(child_copy)

    # ---- Write ----
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(OUT_XML, xml_declaration=True, encoding="utf-8")
    print(f"wrote: {OUT_XML}")
    return OUT_XML


if __name__ == "__main__":
    build()
