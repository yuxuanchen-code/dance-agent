from pathlib import Path
import json,subprocess,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,FFMpegWriter

def metrics(joints,parents,fps=30):
 v=np.diff(joints,axis=0)*fps
 edges=[(i,int(p)) for i,p in enumerate(parents) if p>=0]
 lengths=np.stack([np.linalg.norm(joints[:,i]-joints[:,p],axis=-1) for i,p in edges],axis=-1)
 return {'finite':bool(np.isfinite(joints).all()),'frames':len(joints),'joints':joints.shape[1], 'mean_joint_speed_m_s':float(np.linalg.norm(v,axis=-1).mean()),'max_joint_speed_m_s':float(np.linalg.norm(v,axis=-1).max()),'max_bone_length_std_m':float(lengths.std(axis=0).max()),'max_abs_coordinate_m':float(np.abs(joints).max())}

def render_skeleton_video(joints,parents,video,title,fps=30,up_axis=2,known_mask=None,*,motion_label=None,frame_styles=None,camera_zoom=1):
 """Render skeleton frames, optionally overriding color, line width and caption per frame."""
 video=Path(video);video.parent.mkdir(parents=True,exist_ok=True)
 xyz=joints if up_axis==2 else joints[:,:,[0,2,1]]
 lo=xyz.min(axis=(0,1));hi=xyz.max(axis=(0,1));center=(lo+hi)/2
 radius=max(1.0,float((hi-lo).max())*.58)
 fig=plt.figure(figsize=(6,6),dpi=100);ax=fig.add_subplot(projection='3d')
 ax.view_init(elev=18,azim=40)
 ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_zlim(center[2]-radius,center[2]+radius)
 ax.set_box_aspect([1,1,1],zoom=camera_zoom);ax.set_axis_off();ax.set_title(title,fontsize=9)
 edges=[(i,int(p)) for i,p in enumerate(parents) if p>=0]
 lines=[ax.plot([],[],[],lw=2 if i<25 else 1,color='#1876b8')[0] for i,p in edges]
 caption=ax.text2D(.02,.03,'',transform=ax.transAxes,fontsize=10)
 def update(frame):
  known=known_mask is not None and bool(known_mask[frame])
  color='#e17b24' if known else '#1876b8'
  label='fixed reference' if known else motion_label
  style=frame_styles.get(frame) if frame_styles is not None else None
  if style is not None:
   color,width,label=style
  for line,(i,p) in zip(lines,edges):
   points=xyz[frame,[i,p]];line.set_data(points[:,0],points[:,1]);line.set_3d_properties(points[:,2]);line.set_color(color)
   if frame_styles is not None:
    line.set_linewidth(width if style is not None else (2 if i<25 else 1))
  caption.set_text(f'{frame/fps:.2f}s'+(f' | {label}' if label else ''))
  return lines+[caption]
 anim=FuncAnimation(fig,update,frames=len(xyz),interval=1000/fps,blit=False)
 writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=1400,extra_args=['-pix_fmt','yuv420p','-threads','2','-movflags','+faststart'])
 try:
  anim.save(video,writer=writer)
 finally:
  plt.close(fig)
 return video

def render(joints,parents,audio,out,title,fps=30,up_axis=2,known_mask=None,*,camera_zoom=1):
 out=Path(out)
 silent=render_skeleton_video(joints,parents,out/'silent.mp4',title,fps,up_axis,known_mask,motion_label='generated',camera_zoom=camera_zoom)
 video=out/'video.mp4'
 subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(silent),'-i',str(audio),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-t',str(len(joints)/fps),'-movflags','+faststart',str(video)],check=True)
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)],text=True))
 assert any(s['codec_type']=='video' for s in probe['streams'])
 assert any(s['codec_type']=='audio' for s in probe['streams'])
 assert abs(float(probe['format']['duration'])-len(joints)/fps)<.1
 (out/'ffprobe.json').write_text(json.dumps(probe,indent=2))
 subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(video),'-vf',f'fps={6/(len(joints)/fps)},scale=300:300,tile=3x2','-frames:v','1',str(out/'contact_sheet.png')],check=True)
 return video
