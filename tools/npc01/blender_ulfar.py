# NPC-01 Ulfar in Blender: scene from the Forge bundle, PBR and engine-approximation renders, rig and GLB export.
#
#   blender -b --factory-startup --python tools/npc01/blender_ulfar.py -- <bundle_dir> render <out_dir> [views]
#   blender -b --factory-startup --python tools/npc01/blender_ulfar.py -- <bundle_dir> export <out.glb> <ual.glb> [preview_dir]
#
# The bundle (bundle.json + parts/*.npz + textures/*.png) is written by tools/npc01/build_ulfar.py (stage
# `assemble`). Everything here is data-driven: geometry, UVs, weights and textures come from the bundle; this
# script adds lights and cameras (render) or the armature, retargeted UAL clips and the glTF exporter (export).
import bpy, bmesh, json, math, os, sys, time
import numpy as np
from mathutils import Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index('--') + 1:]
BUNDLE = os.path.abspath(argv[0])
MODE = argv[1]
B = json.load(open(os.path.join(BUNDLE, 'bundle_export.json' if MODE == 'export' else 'bundle.json'), encoding='utf-8'))
C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # glTF (x, y, z) -> Blender (x, -z, y)


def to_bl(p):
    return np.asarray(p, float) @ C.T


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.lights, bpy.data.cameras):
        for x in list(coll):
            coll.remove(x)


def image(path, colorspace='sRGB'):
    full = os.path.join(BUNDLE, path)
    img = bpy.data.images.load(full, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def make_material(name, spec, engine=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes['Principled BSDF']
    uvn = nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'UVMap'
    col_key = 'engine_albedo' if engine and spec.get('engine_albedo') else 'albedo'
    if spec.get(col_key):
        t = nodes.new('ShaderNodeTexImage'); t.image = image(spec[col_key]); links.new(uvn.outputs[0], t.inputs[0])
        t.interpolation = 'Linear'
        if spec.get('tint'):
            mix = nodes.new('ShaderNodeMixRGB'); mix.blend_type = 'MULTIPLY'; mix.inputs[0].default_value = 1.0
            mix.inputs[2].default_value = (*spec['tint'], 1)
            links.new(t.outputs['Color'], mix.inputs[1]); links.new(mix.outputs[0], bsdf.inputs['Base Color'])
        else:
            links.new(t.outputs['Color'], bsdf.inputs['Base Color'])
        if spec.get('alpha_from_albedo'):
            links.new(t.outputs['Alpha'], bsdf.inputs['Alpha'])
    elif spec.get('color'):
        bsdf.inputs['Base Color'].default_value = (*spec['color'], 1)
    if spec.get('alpha'):
        t = nodes.new('ShaderNodeTexImage'); t.image = image(spec['alpha'], 'Non-Color'); links.new(uvn.outputs[0], t.inputs[0])
        if spec.get('alpha_clip') and engine:
            g = nodes.new('ShaderNodeMath'); g.operation = 'GREATER_THAN'; g.inputs[1].default_value = spec['alpha_clip']
            links.new(t.outputs['Color'], g.inputs[0]); links.new(g.outputs[0], bsdf.inputs['Alpha'])
        else:
            links.new(t.outputs['Color'], bsdf.inputs['Alpha'])
    if engine:
        bsdf.inputs['Roughness'].default_value = 0.9
        bsdf.inputs['Specular IOR Level'].default_value = 0.15
        return m
    if spec.get('roughness_map'):
        t = nodes.new('ShaderNodeTexImage'); t.image = image(spec['roughness_map'], 'Non-Color'); links.new(uvn.outputs[0], t.inputs[0])
        links.new(t.outputs['Color'], bsdf.inputs['Roughness'])
    else:
        bsdf.inputs['Roughness'].default_value = spec.get('roughness', 0.5)
    if spec.get('normal'):
        t = nodes.new('ShaderNodeTexImage'); t.image = image(spec['normal'], 'Non-Color'); links.new(uvn.outputs[0], t.inputs[0])
        nm = nodes.new('ShaderNodeNormalMap'); nm.uv_map = 'UVMap'; nm.inputs['Strength'].default_value = spec.get('normal_strength', 1.0)
        links.new(t.outputs['Color'], nm.inputs['Color']); links.new(nm.outputs[0], bsdf.inputs['Normal'])
    if spec.get('sss'):
        bsdf.inputs['Subsurface Weight'].default_value = spec['sss']
        bsdf.inputs['Subsurface Radius'].default_value = spec.get('sss_radius', (1.0, 0.35, 0.2))
        bsdf.inputs['Subsurface Scale'].default_value = spec.get('sss_scale', 0.004)
    if spec.get('sheen'):
        bsdf.inputs['Sheen Weight'].default_value = spec['sheen']
    if spec.get('metallic') is not None:
        bsdf.inputs['Metallic'].default_value = spec['metallic']
    if spec.get('specular') is not None:
        bsdf.inputs['Specular IOR Level'].default_value = spec['specular']
    if spec.get('coat'):
        bsdf.inputs['Coat Weight'].default_value = spec['coat']
        bsdf.inputs['Coat Roughness'].default_value = spec.get('coat_roughness', 0.05)
    if spec.get('transmission'):
        bsdf.inputs['Transmission Weight'].default_value = spec['transmission']
        bsdf.inputs['IOR'].default_value = spec.get('ior', 1.376)
    return m


def build(engine=False, only=None):
    clear()
    scene = bpy.context.scene
    objs = {}
    mats = {k: make_material(k, v, engine) for k, v in B['materials'].items()}
    for part in B['parts']:
        if only and part['name'] not in only:
            continue
        if engine and part.get('render_only'):
            continue
        d = np.load(os.path.join(BUNDLE, part['file']))
        pos = to_bl(d['pos'])
        faces = d['faces'].astype(np.int64)
        me = bpy.data.meshes.new(part['name'])
        me.vertices.add(len(pos)); me.vertices.foreach_set('co', pos.astype(np.float32).ravel())
        me.loops.add(faces.size); me.loops.foreach_set('vertex_index', faces.astype(np.int32).ravel())
        me.polygons.add(len(faces)); me.polygons.foreach_set('loop_start', (np.arange(len(faces)) * 3).astype(np.int32))
        me.polygons.foreach_set('loop_total', np.full(len(faces), 3, np.int32))
        me.update(); me.validate(clean_customdata=False)
        uvl = me.uv_layers.new(name='UVMap')
        if 'uvi' in d:
            uv = d['uv'][d['uvi'].astype(np.int64)].reshape(-1, 2)
        else:
            uv = d['uv'][faces].reshape(-1, 2)
        uv = np.c_[uv[:, 0], 1.0 - uv[:, 1]]
        uvl.data.foreach_set('uv', uv.astype(np.float32).ravel())
        me.polygons.foreach_set('use_smooth', np.ones(len(faces), bool))
        if 'nrm' in d:
            n = to_bl(d['nrm'])
            me.normals_split_custom_set_from_vertices([tuple(x) for x in n])
        me.materials.append(mats[part['material']])
        ob = bpy.data.objects.new(part['name'], me)
        scene.collection.objects.link(ob)
        if part.get('subdivide') and not engine:
            mod = ob.modifiers.new('subd', 'SUBSURF'); mod.levels = 0; mod.render_levels = part['subdivide']
            mod.uv_smooth = 'PRESERVE_BOUNDARIES'
        objs[part['name']] = ob
    return objs


# ----------------------------------------------------------------------------------- render
LIGHTS = {
    # name: list of (type, location (Blender, m), energy, size, colour)
    'studio': [('AREA', (-1.2, -1.6, 2.2), 95, 1.0, (1.0, 0.97, 0.93)), ('AREA', (1.6, -1.2, 1.6), 22, 1.5, (0.9, 0.95, 1.0)),
               ('AREA', (0.6, 1.8, 2.3), 90, 0.8, (1.0, 1.0, 1.0))],
    'forge': [('AREA', (1.0, -0.9, 1.0), 90, 0.4, (1.0, 0.55, 0.25)), ('AREA', (-1.8, -0.5, 2.4), 12, 2.0, (0.55, 0.65, 0.9)),
              ('AREA', (-0.4, 1.6, 2.0), 40, 0.6, (1.0, 0.75, 0.5))],
    'overcast': [('SKY', None, 1.0, 0, None)],
    'backlit': [('AREA', (0.3, 1.5, 2.1), 160, 0.6, (1.0, 0.96, 0.9)), ('AREA', (-1.3, -1.6, 1.6), 10, 2.0, (0.8, 0.85, 1.0))],
}


def set_lights(name, target=Vector((0, 0, 1.6)), scale=1.0):
    scene = bpy.context.scene
    for o in [o for o in bpy.data.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o, do_unlink=True)
    world = scene.world or bpy.data.worlds.new('world'); scene.world = world; world.use_nodes = True
    nt = world.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground')
    nt.links.new(bg.outputs[0], out.inputs[0])
    if name == 'overcast':
        sky = nt.nodes.new('ShaderNodeTexSky')
        try:
            sky.sky_type = 'NISHITA'
        except Exception:
            pass
        sky.sun_elevation = math.radians(28); sky.sun_rotation = math.radians(200)
        if hasattr(sky, 'air_density'): sky.air_density = 1.0
        nt.links.new(sky.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 0.35
        return
    bg.inputs[0].default_value = (0.03, 0.03, 0.035, 1) if name != 'forge' else (0.02, 0.015, 0.012, 1)
    bg.inputs[1].default_value = 1.0
    for i, (t, loc, e, size, col) in enumerate(LIGHTS[name]):
        L = bpy.data.lights.new(f'{name}{i}', t)
        L.energy = e * scale; L.color = col
        if t == 'AREA': L.size = size
        ob = bpy.data.objects.new(L.name, L); ob.location = Vector(loc) + Vector((0, 0, target.z - 1.6)) * 0 + Vector((target.x, target.y, target.z - 1.6))
        d = target - ob.location; ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        bpy.context.scene.collection.objects.link(ob)


def camera(loc, target, lens=85, ortho=None):
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); scene.collection.objects.link(cam); scene.camera = cam
    cam.data.type = 'ORTHO' if ortho else 'PERSP'
    if ortho: cam.data.ortho_scale = ortho
    cam.data.lens = lens
    cam.data.clip_start = 0.01
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return cam


def render_views(out_dir, views, engine=False, samples=96):
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    # hair and beard stack many alpha cards at grazing angles: the default 8 transparent bounces turn them opaque
    scene.cycles.transparent_max_bounces = 128
    scene.cycles.max_bounces = max(scene.cycles.max_bounces, 12)
    scene.render.film_transparent = False
    scene.view_settings.view_transform = 'AgX' if not engine else 'Standard'
    scene.view_settings.exposure = -0.35 if not engine else 0.0
    try:
        scene.view_settings.look = 'AgX - Medium High Contrast' if not engine else 'None'
    except Exception:
        pass
    lm = B['landmarks']
    eye = Vector(to_bl(np.array(lm['origin'])))
    head = eye + Vector((0, -0.01, 0.01))
    for v in views:
        name, kind, light, az, el, dist, lens, res = v[:8]
        if engine:
            light = 'engine'
        tgt = head if kind == 'face' else (Vector((0, 0, 0.95)) if kind == 'body' else Vector(v[8]) if len(v) > 8 else head)
        if light == 'engine':
            set_engine_lights()
        else:
            set_lights(light, target=tgt if kind != 'body' else Vector((0, 0, 1.2)), scale=1.5 if kind == 'body' else 1.0)
        a, e = math.radians(az), math.radians(el)
        loc = tgt + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
        camera(loc, tgt, lens)
        scene.render.resolution_x, scene.render.resolution_y = res
        scene.render.filepath = os.path.join(out_dir, name + '.png')
        t0 = time.time(); bpy.ops.render.render(write_still=True)
        print('RENDERED', name, round(time.time() - t0, 1), 's', flush=True)


def set_engine_lights():
    """Approximation of the AGI Engine village lighting (sun + flat ambient, base colour only)."""
    scene = bpy.context.scene
    for o in [o for o in bpy.data.objects if o.type == 'LIGHT']:
        bpy.data.objects.remove(o, do_unlink=True)
    world = scene.world or bpy.data.worlds.new('world'); scene.world = world; world.use_nodes = True
    nt = world.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground')
    nt.links.new(bg.outputs[0], out.inputs[0]); bg.inputs[0].default_value = (0.42, 0.47, 0.55, 1); bg.inputs[1].default_value = 0.9
    L = bpy.data.lights.new('sun', 'SUN'); L.energy = 3.2; L.angle = math.radians(2); L.color = (1.0, 0.95, 0.88)
    ob = bpy.data.objects.new('sun', L); ob.rotation_euler = (math.radians(50), 0, math.radians(35)); scene.collection.objects.link(ob)


DETAIL_VIEWS = [
    ('detail_skin_cheek', 'detail', 'studio', 30, 2, 0.26, 100, (1400, 1000), (0.045, -0.13, 1.6)),
    ('detail_beard', 'detail', 'studio', -25, 0, 0.36, 100, (1200, 1200), (0.0, -0.12, 1.53)),
    ('detail_hair_back', 'detail', 'studio', 160, 15, 0.62, 85, (1200, 1300), (0.0, 0.06, 1.67)),
    ('detail_hair_top', 'detail', 'studio', 120, 38, 0.66, 85, (1200, 1200), (0.0, 0.0, 1.70)),
    ('detail_apron_belt', 'detail', 'forge', 15, 5, 0.95, 85, (1200, 1400), (0.0, -0.16, 1.0)),
    ('detail_forearm_hand', 'detail', 'studio', 45, 10, 0.62, 85, (1300, 1100), (0.45, -0.12, 1.17)),
    ('detail_boots', 'detail', 'studio', 30, 18, 0.95, 85, (1300, 1000), (0.0, -0.03, 0.15)),
    ('detail_sleeve_back', 'detail', 'studio', 140, 10, 0.9, 85, (1200, 1200), (0.3, 0.05, 1.35)),
]
FACE_VIEWS = [
    ('face_front_studio', 'face', 'studio', 0, 3, 0.62, 85, (1200, 1500)),
    ('face_34_left_studio', 'face', 'studio', 35, 3, 0.62, 85, (1200, 1500)),
    ('face_34_right_studio', 'face', 'studio', -35, 3, 0.62, 85, (1200, 1500)),
    ('face_profile_left_studio', 'face', 'studio', 90, 2, 0.62, 85, (1200, 1500)),
    ('face_34_left_forge', 'face', 'forge', 30, 0, 0.62, 85, (1200, 1500)),
    ('face_front_overcast', 'face', 'overcast', 10, 5, 0.62, 85, (1200, 1500)),
    ('face_34_back_backlit', 'face', 'backlit', 140, 5, 0.7, 85, (1200, 1500)),
    ('face_closeup_eye', 'face', 'studio', 20, 2, 0.22, 85, (1600, 1000)),
]
BODY_VIEWS = [
    ('body_front_studio', 'body', 'studio', 0, 4, 4.4, 70, (1100, 1800)),
    ('body_34_left_studio', 'body', 'studio', 35, 6, 4.4, 70, (1100, 1800)),
    ('body_profile_left_studio', 'body', 'studio', 90, 4, 4.4, 70, (1100, 1800)),
    ('body_back_studio', 'body', 'studio', 180, 6, 4.4, 70, (1100, 1800)),
    ('body_34_right_forge', 'body', 'forge', -40, 4, 4.4, 70, (1100, 1800)),
    ('body_front_overcast', 'body', 'overcast', 15, 6, 4.4, 70, (1100, 1800)),
]

if MODE == 'render':
    OUT = os.path.abspath(argv[2])
    which = argv[3] if len(argv) > 3 else 'face'
    samples = int(argv[4]) if len(argv) > 4 else 96
    engine = which.startswith('engine')
    only = os.environ.get('ULFAR_ONLY')
    build(engine=engine, only=set(only.split(',')) if only else None)
    views = {'face': FACE_VIEWS, 'body': BODY_VIEWS, 'all': FACE_VIEWS + BODY_VIEWS,
             'engine': [v for v in FACE_VIEWS[:3]] + BODY_VIEWS[:3],
             'quick': [FACE_VIEWS[0], FACE_VIEWS[1], FACE_VIEWS[3]],
             'detail': DETAIL_VIEWS, 'profile': [FACE_VIEWS[3]], 'final': FACE_VIEWS + BODY_VIEWS + DETAIL_VIEWS,
             'bodyquick': [v[:7] + ((550, 900),) for v in BODY_VIEWS[:4]],
             # NPC-01C preview profile: identity, proportions, face, skin, hair, beard, clothes, material mix
             'preview': [v[:7] + ((600, 750),) for v in (FACE_VIEWS[0], FACE_VIEWS[1], FACE_VIEWS[3])]
                        + [v[:7] + ((550, 900),) for v in BODY_VIEWS[:2]]}[which]
    if which == 'engine':
        views = [(v[0].replace('_studio', '') + '_engine_approx',) + v[1:] for v in views]
    render_views(OUT, views, engine=engine, samples=samples)


# ----------------------------------------------------------------------------------- rig, retarget, export
CLIPS = ['Idle_Loop', 'Walk_Loop', 'Jog_Fwd_Loop', 'Sprint_Loop', 'Roll', 'Sword_Attack', 'Spell_Simple_Shoot']
GROUND_FIX_EXEMPT = {'Roll'}  # the body, not the toes, is the lowest point of a roll (as in AGI Motion M5)
LOCOMOTION = ['Walk_Loop', 'Jog_Fwd_Loop', 'Sprint_Loop']
FPS = 30


def build_armature():
    R = B['rig']
    names, parents = R['names'], R['parents']
    scene = bpy.context.scene
    ad = bpy.data.armatures.new('Ulfar')
    arm = bpy.data.objects.new('Ulfar', ad)
    scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    for i, n in enumerate(names):
        eb = ad.edit_bones.new(n)
        eb.head = Vector(to_bl(R['heads'][i]).tolist())
        eb.tail = Vector(to_bl(R['tails'][i]).tolist())
        eb.roll = float(R['rolls'][i])
    for i, n in enumerate(names):
        if parents[i] >= 0:
            ad.edit_bones[n].parent = ad.edit_bones[names[parents[i]]]
            ad.edit_bones[n].use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    return arm


def skin_objects(arm, objs):
    names = B['rig']['names']
    total = 0
    for part in B['parts']:
        ob = objs.get(part['name'])
        if ob is None:
            continue
        z = np.load(os.path.join(BUNDLE, part['file']))
        W = z['skin_weights'].astype(np.float64)
        assert W.shape == (len(ob.data.vertices), len(names)), (part['name'], W.shape, len(ob.data.vertices))
        top = np.argsort(-W, axis=1, kind='stable')[:, :4]
        groups = [ob.vertex_groups.new(name=n) for n in names]
        for v in range(W.shape[0]):
            idx = top[v]
            w = W[v, idx]
            w = np.where(w > 1e-4, w, 0.0)
            w = w / w.sum()
            for k in range(4):
                if w[k] > 0:
                    groups[idx[k]].add([v], float(w[k]), 'REPLACE')
                    total += 1
        ob.parent = arm
        mod = ob.modifiers.new('Armature', 'ARMATURE')
        mod.object = arm
    print('SKIN', len(objs), 'parts', total, 'influences', flush=True)


def retarget(arm, ual_path):
    scene = bpy.context.scene
    scene.render.fps = FPS
    R = B['rig']
    names, parents = R['names'], R['parents']
    parent_of = {n: (names[p] if p >= 0 else None) for n, p in zip(names, parents)}
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=ual_path)
    imported = [o for o in bpy.data.objects if o not in before]
    src = [o for o in imported if o.type == 'ARMATURE'][0]
    for o in imported:
        if o.type == 'MESH':
            bpy.data.objects.remove(o, do_unlink=True)
    src_ad = src.animation_data
    for t in src_ad.nla_tracks:
        t.mute = True
    MAP = {'DEF-hips': 'pelvis', 'DEF-spine.001': 'spine_01', 'DEF-spine.002': 'spine_02', 'DEF-spine.003': 'spine_03',
           'DEF-neck': 'neck_01', 'DEF-head': 'head'}
    for s, t in (('L', 'l'), ('R', 'r')):
        MAP.update({f'DEF-shoulder.{s}': f'clavicle_{t}', f'DEF-upper_arm.{s}': f'upperarm_{t}',
                    f'DEF-forearm.{s}': f'lowerarm_{t}', f'DEF-hand.{s}': f'hand_{t}', f'DEF-thigh.{s}': f'thigh_{t}',
                    f'DEF-shin.{s}': f'calf_{t}', f'DEF-foot.{s}': f'foot_{t}', f'DEF-toe.{s}': f'ball_{t}'})
        for f in ('index', 'middle', 'ring', 'pinky'):
            for k in (1, 2, 3):
                MAP[f'DEF-f_{f}.0{k}.{s}'] = f'{f}_0{k}_{t}'
        for k in (1, 2, 3):
            MAP[f'DEF-thumb.0{k}.{s}'] = f'thumb_0{k}_{t}'
    T2S = {t: s for s, t in MAP.items()}
    CHILD = {'pelvis': 'spine_01', 'spine_01': 'spine_02', 'spine_02': 'spine_03', 'spine_03': 'neck_01', 'neck_01': 'head'}
    for t in 'lr':
        CHILD.update({f'clavicle_{t}': f'upperarm_{t}', f'upperarm_{t}': f'lowerarm_{t}', f'lowerarm_{t}': f'hand_{t}',
                      f'hand_{t}': f'middle_01_{t}', f'thigh_{t}': f'calf_{t}', f'calf_{t}': f'foot_{t}', f'foot_{t}': f'ball_{t}'})
        for f in ('index', 'middle', 'ring', 'pinky', 'thumb'):
            CHILD[f'{f}_01_{t}'] = f'{f}_02_{t}'
            CHILD[f'{f}_02_{t}'] = f'{f}_03_{t}'
    src_rest = {s: (src.matrix_world @ src.data.bones[s].matrix_local) for s in MAP}
    tgt_rest = {b: arm.data.bones[b].matrix_local.copy() for b in names}
    align = {}

    def alignment(b):
        if b in align:
            return align[b]
        if b in CHILD and b in T2S and CHILD[b] in T2S:
            d_t = (tgt_rest[CHILD[b]].translation - tgt_rest[b].translation).normalized()
            d_s = (src_rest[T2S[CHILD[b]]].translation - src_rest[T2S[b]].translation).normalized()
            q = d_t.rotation_difference(d_s)
        else:
            par = parent_of[b]
            q = alignment(par) if par and par in T2S else Quaternion()
        align[b] = q
        return q

    tgt_ref = {b: alignment(b).to_matrix() @ tgt_rest[b].to_3x3() for b in T2S}
    src_ref_inv = {s: src_rest[s].to_3x3().normalized().inverted() for s in MAP}
    ratio = tgt_rest['pelvis'].translation.z / src_rest['DEF-hips'].translation.z
    order = []

    def visit(b):
        if b in order:
            return
        if parent_of[b]:
            visit(parent_of[b])
        order.append(b)
    for b in names:
        visit(b)
    local_rest = {b: (tgt_rest[parent_of[b]].inverted() @ tgt_rest[b]) if parent_of[b] else tgt_rest[b] for b in names}
    for pb in arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    arm.animation_data_create()

    def solve(lift):
        P = {}
        for b in order:
            par = parent_of[b]
            pp = P[par] if par else Matrix.Identity(4)
            if b in T2S:
                s = T2S[b]
                sw = src.matrix_world @ src.pose.bones[s].matrix
                rot = sw.to_3x3().normalized() @ src_ref_inv[s] @ tgt_ref[b]
                if b == 'pelvis':
                    pos = tgt_rest['pelvis'].translation + (sw.translation - src_rest['DEF-hips'].translation) * ratio \
                        + Vector((0, 0, lift))
                else:
                    pos = (pp @ local_rest[b]).translation
                P[b] = Matrix.Translation(pos) @ rot.to_4x4()
            else:
                P[b] = pp @ local_rest[b]
        return P

    report, actions = {'_rest': {'hip_height_ratio': ratio}}, {}
    rest_toe = tgt_rest['ball_l'].translation.z
    for clip in CLIPS:
        if clip not in bpy.data.actions:
            print('MISSING clip', clip)
            continue
        act = bpy.data.actions[clip]
        src_ad.action = act
        if hasattr(src_ad, 'action_slot') and len(act.slots):
            src_ad.action_slot = act.slots[0]
        f0, f1 = (int(round(v)) for v in act.frame_range)
        lowest = 1e9
        for f in range(f0, f1 + 1):
            scene.frame_set(f)
            P = solve(0.0)
            lowest = min(lowest, P['ball_l'].translation.z, P['ball_r'].translation.z)
        lift = 0.0 if clip in GROUND_FIX_EXEMPT else rest_toe - lowest
        tact = bpy.data.actions.new('AGI_' + clip)
        actions[clip] = tact
        arm.animation_data.action = tact
        prev = {}
        for f in range(f0, f1 + 1):
            scene.frame_set(f)
            P = solve(lift)
            for b in order:
                par = parent_of[b]
                basis = local_rest[b].inverted() @ P[par].inverted() @ P[b] if par else tgt_rest[b].inverted() @ P[b]
                pb = arm.pose.bones[b]
                q = basis.to_quaternion().normalized()
                if b in prev and prev[b].dot(q) < 0:
                    q = -q
                prev[b] = q
                pb.rotation_quaternion = q
                pb.keyframe_insert('rotation_quaternion', frame=f)
                if b == 'pelvis':
                    pb.location = basis.translation
                    pb.keyframe_insert('location', frame=f)
        arm.animation_data.action = None
        report[clip] = {'frames': f1 - f0, 'duration_s': (f1 - f0) / FPS, 'pelvis_lift_m': lift}
        print('CLIP', clip, f1 - f0, 'frames, lift %.4f' % lift, flush=True)
    bpy.data.objects.remove(src, do_unlink=True)
    return actions, report


def export_glb(out, arm, actions, animated=True):
    for a in list(bpy.data.actions):
        if a not in actions.values():
            bpy.data.actions.remove(a)
    if animated:
        for clip, act in actions.items():
            act.name = clip
            tr = arm.animation_data.nla_tracks.new()
            tr.name = clip
            st = tr.strips.new(clip, int(round(act.frame_range[0])), act)
            if hasattr(st, 'action_slot') and st.action_slot is None and len(act.slots):
                st.action_slot = act.slots[0]
        arm.animation_data.action = None
    for o in list(bpy.data.objects):
        if o.type not in ('ARMATURE', 'MESH'):
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in bpy.data.objects:
        o.select_set(True)
    bpy.context.scene.frame_set(0)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_yup=True, export_apply=False,
                              export_texcoords=True, export_normals=True, export_materials='EXPORT',
                              export_skins=arm is not None, export_all_influences=False, export_morph=False,
                              export_animations=animated, export_animation_mode='NLA_TRACKS',
                              export_force_sampling=True, export_frame_step=1, export_optimize_animation_size=False,
                              export_image_format='AUTO', export_jpeg_quality=88)
    print('EXPORTED', out, os.path.getsize(out), flush=True)


def pose_renders(arm, actions, out_dir):
    """Contact frames of the retargeted clips (front and side), Cycles, low samples."""
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 12
    scene.cycles.transparent_max_bounces = 128
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 300, 480
    set_lights('studio', target=Vector((0, 0, 1.2)), scale=1.5)
    for clip, act in actions.items():
        arm.animation_data.action = act
        if hasattr(arm.animation_data, 'action_slot') and len(act.slots):
            arm.animation_data.action_slot = act.slots[0]
        f0, f1 = (int(round(v)) for v in act.frame_range)
        frames = [f0 + round(i * (f1 - f0) / 6) for i in range(6)]
        for vname, az in (('front', 0), ('side', 90)):
            for f in frames:
                scene.frame_set(f)
                a = math.radians(az)
                camera(Vector((math.sin(a) * 4.6, -math.cos(a) * 4.6, 1.0)), Vector((0, 0, 0.95)), 60)
                scene.render.filepath = os.path.join(out_dir, f'{clip}_{vname}_{f:03d}.png')
                bpy.ops.render.render(write_still=True)
        arm.animation_data.action = None
        print('POSED', clip, flush=True)


if MODE == 'export':
    OUT = os.path.abspath(argv[2])
    UAL = os.path.abspath(argv[3])
    PREVIEW = os.path.abspath(argv[4]) if len(argv) > 4 and argv[4] != '-' else None
    variant = argv[5] if len(argv) > 5 else 'engine'
    objs = build(engine=(variant == 'engine'))
    if variant == 'static':
        export_glb(OUT, None, {}, animated=False)
    else:
        arm = build_armature()
        skin_objects(arm, objs)
        actions, report = retarget(arm, UAL)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(report, open(os.path.splitext(OUT)[0] + '.retarget.json', 'w'), indent=1)
        if PREVIEW:
            pose_renders(arm, actions, PREVIEW)
        export_glb(OUT, arm, actions)
