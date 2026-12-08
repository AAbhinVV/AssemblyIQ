"""Generated fixture only: no claims about real industrial photographs."""
import cv2
import numpy as np


def fixture():
    cad = np.full((480, 720, 3), 235, np.uint8)
    cv2.rectangle(cad, (35, 35), (685, 445), (80, 90, 100), -1)
    mask = np.zeros_like(cad)
    mapping = {}
    for i, (x, y, name) in enumerate([(75, 85, 'Controller'), (395, 85, 'Heat sink'), (75, 275, 'Power module'), (395, 275, 'Terminal block')], 1):
        mapping[name] = i*40
        cv2.rectangle(mask, (x, y), (x+240, y+125), (i*40,)*3, -1)
        cv2.rectangle(cad, (x, y), (x+240, y+125), (170, 185, 193), -1)
        for xx in range(x+20, x+230, 20):
            cv2.line(cad, (xx, y+15), (xx, y+110), (35, 45, 50), 4)
    real = cad.copy()
    cv2.rectangle(real, (395, 85), (635, 210), (80, 90, 100), -1)
    truth = {name: ('Missing' if name == 'Heat sink' else 'Present') for name in mapping}
    return cad, real, mask, mapping, truth
