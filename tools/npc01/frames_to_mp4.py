# Encode an image sequence to H.264 MP4 with Blender's bundled FFmpeg (no external ffmpeg needed).
#   blender -b --factory-startup --python tools/npc01/frames_to_mp4.py -- <first_frame_file> <count> <fps> <out.mp4>
import bpy, os, sys

argv = sys.argv[sys.argv.index('--') + 1:]
first, count, fps, out = os.path.abspath(argv[0]), int(argv[1]), int(argv[2]), os.path.abspath(argv[3])
scene = bpy.context.scene
scene.sequence_editor_create()
d = os.path.dirname(first)
stem = os.path.basename(first)
prefix, ext = stem.rsplit('_', 1)[0], os.path.splitext(stem)[1]
files = [f'{prefix}_{i:05d}{ext}' for i in range(1, count + 1) if os.path.exists(os.path.join(d, f'{prefix}_{i:05d}{ext}'))]
seq = scene.sequence_editor.strips if hasattr(scene.sequence_editor, 'strips') else scene.sequence_editor.sequences
strip = seq.new_image('cap', os.path.join(d, files[0]), 1, 1)
for f in files[1:]:
    strip.elements.append(f)
img = bpy.data.images.load(os.path.join(d, files[0]))
scene.render.resolution_x, scene.render.resolution_y = img.size
scene.render.resolution_percentage = 100
scene.frame_start, scene.frame_end = 1, len(files)
scene.render.fps = fps
if hasattr(scene.render.image_settings, 'media_type'):
    scene.render.image_settings.media_type = 'VIDEO'
scene.render.image_settings.file_format = 'FFMPEG'
scene.render.ffmpeg.format = 'MPEG4'
scene.render.ffmpeg.codec = 'H264'
scene.render.ffmpeg.constant_rate_factor = 'HIGH'
scene.render.filepath = out
bpy.ops.render.render(animation=True)
print('MP4', out, len(files), 'frames')
