"""CPU ffmpeg mosaic of closed simulation tracks; no wall-time padding."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from mobilerua.perception.b1k.observation_grid import GRID_ROLES

TRACKS=GRID_ROLES
DUAL_TRACKS=TRACKS+('navigation_map',)


def probe(path):
    result=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(path)],
        check=True,capture_output=True,text=True)
    streams=json.loads(result.stdout).get('streams',[])
    if len(streams)!=1:raise ValueError('Expected one video stream: '+str(path))
    stream=streams[0]
    try:frames=int(stream['nb_read_frames']);fps=Fraction(stream['avg_frame_rate'])
    except (KeyError,ValueError,ZeroDivisionError) as error:raise ValueError('Unreadable video metadata: '+str(path)) from error
    if frames<=0 or fps!=30:raise ValueError('Tracks must contain positive frame counts at 30 FPS: '+str(path))
    return dict(width=int(stream['width']),height=int(stream['height']),frames=frames,fps=30)


def render(episode):
    episode=Path(episode).resolve();output=episode/'rollout.mp4'
    metadata=episode/'rollout_video.json';temporary=episode/'rollout.pending.mp4'
    try:
        manifest=episode/'video_manifest.json'
        source_record=json.loads(manifest.read_text()) if manifest.exists() else {}
        dual=bool(source_record.get('dual_bev_enabled') or 'navigation_map' in source_record.get('frames',{}) or (episode/'navigation_map.mp4').exists())
        tracks=DUAL_TRACKS if dual else TRACKS
        annotated=bool(source_record.get('head_affordance',{}).get('enabled') or (episode/'head_affordance.mp4').exists())
        if annotated:tracks+=('head_affordance',)
        inputs={name:probe(episode/(name+'.mp4')) for name in tracks}
        counts={item['frames'] for item in inputs.values()}
        if len(counts)!=1:raise ValueError('Source tracks have mismatched frame counts')
        frames=counts.pop()
        manifest=episode/'video_manifest.json'
        if manifest.exists():
            record=json.loads(manifest.read_text())
            if record.get('complete') is False:raise ValueError('Source video manifest reports incomplete recording')
            if any(record.get('frames',{}).get(name)!=frames for name in tracks):
                raise ValueError('Source video manifest frame counts disagree')
        command=['ffmpeg','-v','error','-nostdin','-y','-filter_complex_threads','1']
        visible=('head_affordance' if annotated else 'head',*GRID_ROLES[1:])
        for name in visible:command += ['-i',str(episode/(name+'.mp4'))]
        filters=';'.join(f'[{i}:v]scale=360:360:force_original_aspect_ratio=decrease,pad=360:360:(ow-iw)/2:(oh-ih)/2,setsar=1,setpts=N/(30*TB)[v{i}]' for i in range(4))
        filters+=';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|360_0|0_360|360_360:shortest=1[out]'
        command += ['-filter_complex',filters,'-map','[out]','-an','-c:v','libx264','-threads','1',
            '-pix_fmt','yuv420p','-r','30','-frames:v',str(frames),'-movflags','+faststart',str(temporary)]
        subprocess.run(command,check=True,capture_output=True,text=True)
        actual=probe(temporary)
        if actual!=dict(width=720,height=720,frames=frames,fps=30):
            raise ValueError('Mosaic output geometry/frame count mismatch: '+str(actual))
        temporary.replace(output)
        record=dict(status='completed',output=str(output),tracks=inputs,**actual,
                    layout=[[visible[0],visible[1]],[visible[2],visible[3]]],
                    dual_bev_enabled=dual,
                    duration_seconds=frames/30,wall_time_padding=False)
        metadata.write_text(json.dumps(record,indent=2)+'\n')
        return record
    except Exception as error:
        temporary.unlink(missing_ok=True)
        detail=getattr(error,'stderr',None)
        metadata.write_text(json.dumps(dict(status='failed',error=f'{type(error).__name__}: {error}',
            stderr=detail),indent=2)+'\n')
        raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--episode',required=True,type=Path)
    args=parser.parse_args();print(json.dumps(render(args.episode)))


if __name__=='__main__':main()
