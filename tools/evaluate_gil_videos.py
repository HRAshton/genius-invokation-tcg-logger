"""Sample saved videos without device access. Results are unlabelled detector outputs."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cv2
import numpy as np

from gil_replay.vision import PhaseTemplateDetector, detect_language_neutral_phase


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--samples",type=int,default=8)
    args=parser.parse_args()
    detector=PhaseTemplateDetector()
    report={}
    for path in sorted(args.directory.iterdir()):
        if path.suffix.lower() not in (".mkv",".mp4",".avi",".mov"):
            continue
        cap=cv2.VideoCapture(str(path))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        rows=[]
        for index in sorted(set(int(i) for i in np.linspace(0,max(0,count-1),args.samples))):
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,bgr=cap.read()
            if not ok:
                rows.append(dict(frame=index,error="decode_failed"))
                continue
            rgb=cv2.cvtColor(cv2.resize(bgr,(960,444),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            label,score,_=detector.detect(rgb)
            neutral,confidence=detect_language_neutral_phase(rgb)
            rows.append(dict(frame=index,phase=label,score=round(score,3),
                             neutral=neutral,neutral_score=round(confidence,3)))
        cap.release()
        report[path.name]=dict(frame_count=count,samples=rows,
            phases=dict(Counter(r.get("phase") or "unknown" for r in rows)))
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:v["phases"] for k,v in report.items()},ensure_ascii=True))
if __name__=="__main__":
    main()
