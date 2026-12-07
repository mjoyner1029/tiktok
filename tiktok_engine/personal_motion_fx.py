"""Moving transition pixels, adapted from FilmCraft's MIT-licensed Lights & Blurs.

The cubic scale envelope, mid-mix and directional/radial sampling follow
crates/render/src/transitions{.rs,/lights.rs} at 8a88f5472f02d365dba664c569a45f097b02187f.
The NumPy/OpenCV adapter uses the two moving streams available in the cut window
and caps sampling work for software export. No reference frames are composited.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from . import personal_filmcraft as film


def _smooth(a, b, p):
    t = float(np.clip((p-a)/(b-a), 0, 1))
    return t*t*(3-2*t)


def _bell(p):
    t = 4*p*(1-p)
    return t*t*(3-2*t)


def _ease_in(t):
    return float(np.clip(t, 0, 1))**3


def _ease_out(t):
    return 1-(1-float(np.clip(t, 0, 1)))**3


def moving_sample(frames, progress):
    """Sample the actual time-varying frames, interpolating fractional frames."""
    pos = float(np.clip(progress, 0, 1)) * (len(frames)-1)
    lo = int(pos)
    if lo + 1 == len(frames) or pos - lo < .001:
        return frames[lo]
    return film.linear_mix(frames[lo], frames[lo+1], pos-lo)


def _sample(image, scale, shift, blur, *, radial=False):
    h, w = image.shape[:2]
    cx, cy = (w-1)/2, (h-1)/2
    lx, ly = blur if not radial else (0.0, 0.0)
    length = abs(lx)+abs(ly) if not radial else abs(blur[0])*max(h,w)*.5
    taps = max(1, min(9, int(np.ceil(length*.5))))
    if taps > 1 and taps % 2 == 0:
        taps += 1
    phases = np.linspace(0,1,taps)
    accum = None
    for t in phases:
        shrink = 1 - blur[0]*t if radial else 1
        inverse = shrink/scale
        # OpenCV receives the output-to-input transform, matching FilmCraft's
        # bilinear-clamped sampling rather than exposing empty black borders.
        tx = cx*(1-inverse) + shift[0] + (2*t-1)*lx
        ty = cy*(1-inverse) + shift[1] + (2*t-1)*ly
        matrix = np.array([[inverse,0,tx],[0,inverse,ty]], np.float32)
        warped = cv2.warpAffine(image,matrix,(w,h),
            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        if taps == 1:
            return warped
        linear = film._LINEAR[warped]
        if accum is None:
            accum = linear
        else:
            accum += linear
    return film._SRGB_BYTES[np.rint(accum*(65535/taps)).astype(np.uint16)]


def transform_transition(a, b, progress, kind, strength, direction="right"):
    """Render the FilmCraft scale or directional sampling on two moving clips."""
    if progress <= 0.0:
        return a
    if progress >= 1.0:
        return b
    env = _bell(progress)
    k = _smooth(.3,.7,progress)
    strength = float(np.clip(strength, .06, .26))
    if kind == "cross_zoom":
        za = 1+3*strength*_ease_in(progress/.5)
        zb = 1+3*strength*(1-_ease_out((progress-.5)/.5))
        blur = (strength*env*.60, 0.0)
        out = _sample(a,za,(0,0),blur,radial=True) if k < 1 else None
        incoming = _sample(b,zb,(0,0),blur,radial=True) if k > 0 else None
    else:
        h,w = a.shape[:2]
        length = strength*env*(w if direction in ("left","right") else h)
        v = {"left":(-length,0),"right":(length,0),
             "up":(0,-length),"down":(0,length)}.get(direction,(length,0))
        out = _sample(a,1,tuple(-u*progress*.5 for u in v),v) if k < 1 else None
        incoming = _sample(b,1,tuple(u*(1-progress)*.5 for u in v),v) if k > 0 else None
    return incoming if out is None else out if incoming is None else film.linear_mix(out,incoming,k)


@dataclass(frozen=True)
class CameraKey:
    frame: int
    zoom: float
    x: float
    y: float


def observe_path(images, flow):
    """Track short, coherent camera moves with intermediate motion samples."""
    if len(images) < 9:
        return None
    ticks = np.linspace(0, len(images)-1, min(8,len(images)//2), dtype=int)
    measurements = [flow(images[a],images[b]) for a,b in zip(ticks,ticks[1:])]
    good = [i for i,row in enumerate(measurements) if row is not None and row[3] >= .68]
    if len(good) < max(3, int(np.ceil(.62*len(measurements)))) or good[0] > 1 or good[-1] < len(measurements)-2:
        return None
    increments = np.array([[np.log(measurements[i][0]), measurements[i][1],
                             measurements[i][2]] for i in good])
    # Uncertain intervals are filled by neighboring coherent observations,
    # but the path's total travel is limited to a plausible camera move.
    estimates = np.column_stack([
        np.interp(np.arange(len(measurements)),good,increments[:,c]) for c in range(3)
    ])
    if np.any(np.abs(estimates).sum(axis=0) > [.43,.44,.44]):
        return None
    return ticks/(len(images)-1), np.vstack([np.zeros(3),np.cumsum(estimates,axis=0)])


def keyframes_from_paths(reference, source, frames):
    """Compensate for existing source motion while applying the measured path."""
    if reference is None or frames < 8:
        return []
    pos, ref = reference
    keep = np.ptp(ref,axis=0) >= [.038,.048,.042]
    if not keep.any():
        return []
    if source is None:
        return []
    ts, src = source
    sampled = np.column_stack([np.interp(pos,ts,src[:,i]) for i in range(3)])
    delta = (ref-sampled)*keep
    # Never introduce a motion component that was not present in the reference.
    delta = np.clip(delta,-np.ptp(ref,axis=0),np.ptp(ref,axis=0))
    reverse = ref[-1]*sampled[-1] < 0
    if np.any(reverse):
        delta[:,reverse] *= .83
    if not (np.ptp(delta,axis=0) >= [.027,.032,.028]).any():
        return []
    raw_z = np.exp(delta[:,0]-min(0.,float(delta[:,0].min())))
    base = 1 + 2.05 * np.max(np.abs(delta[:,1:]))
    zoom = np.minimum(np.maximum(raw_z,base),1.42)
    # Negate image-center travel for crop travel; preserve each observed anchor.
    slack = np.maximum(zoom-1,1e-6)
    x = np.clip(.5-delta[:,1]/slack,.01,.99)
    y = np.clip(.5-delta[:,2]/slack,.01,.99)
    return [CameraKey(round(float(t)*(frames-1)),float(z),float(u),float(v))
            for t,z,u,v in zip(pos,zoom,x,y)]


def _curve(keys, name):
    tail = f"{getattr(keys[-1],name):.6f}"
    for a,b in reversed(list(zip(keys,keys[1:]))):
        if b.frame <= a.frame:
            continue
        y0,y1 = getattr(a,name),getattr(b,name)
        tail = f"if(lt(on,{b.frame}),{y0:.6f}+({y1-y0:.6f})*clip((on-{a.frame})/{b.frame-a.frame},0,1),{tail})"
    return tail


def keyframed_filter(keys,width,height,fps):
    if not keys:
        return ""
    return (f"zoompan=z='{_curve(keys,'zoom')}':x='(iw-iw/zoom)*({_curve(keys,'x')})':"
            f"y='(ih-ih/zoom)*({_curve(keys,'y')})':d=1:s={width}x{height}:fps={fps}")

@dataclass(frozen=True)
class TimeKey:
    frame: int
    output_frame: float


def time_remap(reference, source, frames):
    """Match a coherent acceleration or pause without changing shot length."""
    if reference is None or source is None or frames < 15:
        return []
    rt, rp = reference
    st, sp = source
    r, s = rp[-1]-rp[0], sp[-1]-sp[0]
    rl, sl = np.linalg.norm(r), np.linalg.norm(s)
    if min(rl,sl) < .045 or np.dot(r,s) < .60*rl*sl:
        return []

    def distance(points,time):
        d = np.linalg.norm(np.diff(points,axis=0),axis=1)
        if d.sum() < .04 or np.max(d) >= d.sum()*.56:
            return None
        d += .10*d.sum()*np.diff(time)
        return np.r_[0.,np.cumsum(d)/d.sum()]

    a,b = distance(rp,rt),distance(sp,st)
    if a is None or b is None:
        return []
    target = np.interp(b,a,rt)
    old = np.round(st*(frames-1)).astype(int)
    if len(set(old)) != len(old) or np.max(np.abs(target-st)) < .115:
        return []
    target[0],target[-1] = 0.,1.
    for strength in (1,.83,.67,.5,.34,.23):
        out = old+strength*(target*(frames-1)-old)
        rates = np.diff(out)/np.diff(old)
        if np.all((rates >= .63) & (rates <= 1.57)) and np.max(np.abs(out-old)) >= 1.4:
            return [TimeKey(int(x),float(y)) for x,y in zip(old,out)]
    return []


def time_filter(keys, fps):
    if not keys:
        return ""
    rate = 90000/fps
    tail = f"{keys[-1].output_frame*rate:.4f}+(N-{keys[-1].frame})*{rate:.6f}"
    for a,b in reversed(list(zip(keys,keys[1:]))):
        t = a.output_frame*rate
        step = (b.output_frame-a.output_frame)*rate/(b.frame-a.frame)
        tail = f"if(lt(N,{b.frame}),{t:.6f}+(N-{a.frame})*{step:.6f},{tail})"
    return f"settb=expr=1/90000,setpts='{tail}',fps={fps}:start_time=0:round=near"


def warped_path(source, keys, frames):
    if source is None or not keys:
        return source
    t,p = source
    return np.interp(t,[k.frame/(frames-1) for k in keys],
                     [k.output_frame/(frames-1) for k in keys]),p
