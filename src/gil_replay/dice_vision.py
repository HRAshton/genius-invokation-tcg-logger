"""RGB color readers for the calibrated desktop reroll layout."""
import numpy as np
from PIL import Image


def read_faces(rgb):
    if rgb.shape != (444,960,3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 960x444 RGB uint8 input")
    hsv=np.asarray(Image.fromarray(rgb).convert("HSV"))
    faces=[]
    for y in (168,268):
        for x in (342,434,526,618):
            h,s,v=np.median(hsv[y-10:y+10,x-10:x+10],axis=(0,1))
            h=h*180/255
            face="?"
            if v>=125:
                if 5<=h<=15 and s>=135:
                    face="pyro"
                elif 18<=h<=27 and s>=145:
                    face="geo"
                elif 38<=h<=53 and s>=145:
                    face="dendro"
                elif 63<=h<=79 and s>=105:
                    face="anemo"
                elif 84<=h<=96 and s>=80:
                    face="cryo"
                elif 112<=h<=121 and s>=105:
                    face="hydro"
                elif 137<=h<=147 and s>=155:
                    face="electro"
                elif s<=65 and v>=180 or ((123<=h<=155 and 65<=s<=133) or (18<=h<=35 and 35<=s<=95)
                      or (99<=h<=120 and 35<=s<=95)):
                    face="omni"
            faces.append(face)
    return faces
