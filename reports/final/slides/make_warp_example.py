# -*- coding: utf-8 -*-
"""Make the before/after pictures for the slide on the size of the warp.

The person is DRAWN here with a few polygons; it is not a study participant and not from any data set.
The warp is the project's own code: project_e13_gait() is read from research/e14_hybrid_v2.py and run
unchanged (gain 1.65). The curve is an ideal C-shaped sine curve in frontal view without rotation,
because the X-ray curves may not be shared.

Usage:  python make_warp_example.py     (needs numpy and opencv-python; writes assets/drawn_person_*.png)
"""
import ast, json, os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', '..', 'research', 'e14_hybrid_v2.py')


def project_function():
    """Take only this function from the module, so that torch and OpenGait are not needed."""
    scope = {'np': np, 'cv2': cv2}
    for f in ast.parse(open(SRC, encoding='utf-8').read()).body:
        if isinstance(f, ast.FunctionDef) and f.name == 'project_e13_gait':
            exec(compile(ast.Module([f], []), SRC, 'exec'), scope)
    return scope['project_e13_gait']


def person(h=62, cx=32, y0=1, k=16):
    """A frontal silhouette, 64 x 64 px, drawn 16 times larger and averaged down."""
    im = np.zeros((64 * k, 64 * k), np.uint8)
    half = [(.15, .03), (.18, .10), (.22, .125), (.33, .105), (.43, .085), (.50, .10), (.56, .105)]
    right, left = ([(cx + s * w * h, y0 + t * h) for t, w in half] for s in (1, -1))
    leg_r = [(.09, .78), (.10, 1), (.03, 1), (.012, .62)]
    leg_l = [(-.012, .62), (-.04, .95), (-.11, .95), (-.095, .75)]
    legs = [(cx + a * h, y0 + b * h) for a, b in leg_r + leg_l]
    cv2.fillPoly(im, [np.int32(np.array(right + legs + left[::-1]) * k)], 255)
    cv2.ellipse(im, (int(cx * k), int((y0 + .075 * h) * k)), (int(.055 * h * k), int(.078 * h * k)), 0, 0, 360, 255, -1)
    return cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)


def spine(cobb):
    """17 vertebrae, T1 to L5: a half sine wave whose end tilts differ by the Cobb angle."""
    t = np.linspace(1, 0, 17)
    a = np.tan(np.radians(cobb / 2)) / np.pi
    p = np.zeros((17, 6))
    p[:, 0], p[:, 1], p[:, 5] = a * np.sin(np.pi * t), t, a * np.pi * np.cos(np.pi * t)
    return p


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'assets'), exist_ok=True)
    before, warp = person(), project_function()
    track = [(32, 32, 1 + .20 * 62, 1 + .52 * 62, 1.0, 8.0)]        # shoulder x, hip x, shoulder y, hip y, view, width
    cv2.imwrite(os.path.join(HERE, 'assets', 'drawn_person_before.png'), before)
    info = {'note': 'Drawn figure, not a participant. Largest shift in pixels for an ideal sine curve.'}
    for cobb in (10, 30):
        out, peak = warp(before[None], track, spine(cobb))
        cv2.imwrite(os.path.join(HERE, 'assets', f'drawn_person_{cobb}deg.png'), out[0])
        info[str(cobb)] = round(float(peak[0]), 1)
    json.dump(info, open(os.path.join(HERE, 'assets', 'drawn_person.json'), 'w', encoding='utf-8'), indent=1)
    print(info)
